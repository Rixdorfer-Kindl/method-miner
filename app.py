"""Method-Mining Agent — identify sales leads from the Methods sections of research papers.

A salesperson enters a technique (e.g. "sgRNA CRISPR Cas9"). The agent then:
  1. Plans its own searches (the LLM generates varied queries across multiple rounds)
  2. Uses Tavily to find open-access papers and retrieve their full text
  3. Extracts the Methods section in code instead of sending the entire paper to the model
  4. Asks the LLM whether the lab actually used the technique, how it was used, and for source evidence
  5. Verifies in code that each quoted sentence really appears in the Methods section
  6. Scans for vendor names near technique-related terms and classifies leads as competitor users, unspecified vendors, or existing customers
  7. Enforces stop conditions in code: maximum rounds, enough leads, consecutive rounds without new papers, or timeout

Division of responsibilities: the model makes judgments (what to search for and whether the technique was used); code enforces boundaries and verification (stopping, deduplication, quote checks, and vendor matching).

Environment variables (compatible with the previous version; changing LLM providers does not require code changes):
  TAVILY_API_KEY   required
  LLM_API_KEY      optional (NEBIUS_API_KEY is also accepted); without it, the agent falls back to keyword-only mode
  LLM_BASE_URL / LLM_MODEL  default to Nebius Token Factory
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import threading
import time
import unicodedata
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- Configuration
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
LLM_API_KEY = (os.getenv("LLM_API_KEY") or os.getenv("NEBIUS_API_KEY", "")).strip()
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TAVILY_DEPTH = os.getenv("TAVILY_DEPTH", "basic")  # basic uses fewer credits; advanced may improve relevance

MAX_SECONDS = int(os.getenv("MAX_SECONDS", "240"))  # Maximum runtime per task; finalize with available results when reached
MIN_TEXT = 1500       # Skip very short full text, which is usually a paywall page or abstract only
MAX_DOC_CHARS = 200_000
MAX_METHODS = 80_000
HEADER_CHARS = 2500   # Number of opening paper characters (title/authors/affiliations) sent to the model
EXCERPT_CHARS = 7000  # Maximum Methods excerpt sent to the model
NEAR_WINDOW = 250     # Maximum character distance between a vendor mention and a technique term

# Search only these open-access sources to maximize the chance of retrieving full text and Methods sections
OA_DOMAINS = [
    "pmc.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "europepmc.org", "biorxiv.org", "medrxiv.org",
    "frontiersin.org", "mdpi.com", "plos.org", "elifesciences.org", "biomedcentral.com",
    "nature.com", "oup.com", "pnas.org",
]

app = FastAPI(title="Method-Mining Agent")


# --------------------------------------------------------------------------- Vendor table
# Keys are display names; values are aliases that may appear in papers. Short uppercase abbreviations (IDT/NEB) are case-sensitive to avoid false matches.
DEFAULT_VENDORS: dict[str, list[str]] = {
    "IDT": ["Integrated DNA Technologies", "IDT", "Alt-R"],
    "Synthego": ["Synthego"],
    "Twist Bioscience": ["Twist Bioscience"],
    "GenScript": ["GenScript", "Genscript"],
    "Sigma-Aldrich / Merck": ["Sigma-Aldrich", "Sigma Aldrich", "MilliporeSigma", "Merck"],
    "Thermo Fisher": ["Thermo Fisher", "Thermo Scientific", "Invitrogen", "Life Technologies",
                      "Applied Biosystems"],
    "Horizon / Dharmacon / Revvity": ["Horizon Discovery", "Dharmacon", "Revvity"],
    "Eurofins Genomics": ["Eurofins"],
    "Azenta / GENEWIZ": ["GENEWIZ", "Genewiz", "Azenta"],
    "VectorBuilder": ["VectorBuilder"],
    "GeneCopoeia": ["GeneCopoeia"],
    "Macrogen": ["Macrogen"],
    "Eurogentec": ["Eurogentec"],
    "Microsynth": ["Microsynth"],
    "Metabion": ["Metabion"],
    "Sangon Biotech": ["Sangon"],
    "Tsingke": ["Tsingke"],
    "Agilent": ["Agilent"],
    "Takara / Clontech": ["Takara", "Clontech"],
    "OriGene": ["OriGene"],
    "Promega": ["Promega"],
    "New England Biolabs": ["New England Biolabs", "NEB"],
    "QIAGEN": ["QIAGEN", "Qiagen"],
    "Sino Biological": ["Sino Biological"],
    "ACROBiosystems": ["ACROBiosystems", "ACRO Biosystems"],
    "Addgene": ["Addgene"],  # Plasmid repository, not a competitor
}
REPOSITORIES = {"Addgene"}


def _compile(alias: str) -> re.Pattern:
    # Short uppercase abbreviations are case-sensitive; other aliases are case-insensitive. Require non-alphanumeric boundaries.
    flags = 0 if (alias.isupper() and len(alias) <= 4) else re.I
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", flags)


def split_list(s: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,，;；\n]", s or "") if x.strip()]


def build_vendor_table(own: list[str], competitors: list[str]) -> dict[str, dict]:
    """Combine the default vendor list with user-provided own-company and competitor names; label each as own / competitor / repository."""
    table: dict[str, dict] = {}
    for name, aliases in DEFAULT_VENDORS.items():
        kind = "repository" if name in REPOSITORIES else "competitor"
        table[name] = {"aliases": list(aliases), "kind": kind}
    own_norm = {_flat(x) for x in own}
    matched: set[str] = set()
    for name, v in table.items():
        names = {_flat(name)} | {_flat(a) for a in v["aliases"]}
        hit = names & own_norm
        if hit:
            v["kind"] = "own"
            matched |= hit
    for x in own:  # Add user vendors that are not already in the default table
        if _flat(x) not in matched:
            table[x] = {"aliases": [x], "kind": "own"}
    for x in competitors:
        if x not in table and not any(_flat(x) == _flat(a) for v in table.values() for a in v["aliases"]):
            table[x] = {"aliases": [x], "kind": "competitor"}
    for v in table.values():
        v["patterns"] = [_compile(a) for a in v["aliases"]]
    return table


# --------------------------------------------------------------------------- Text utilities
def _flat(t: str) -> str:
    """Remove quotation marks, normalize whitespace, and lowercase text for exact-quote comparisons."""
    return re.sub(r"\s+", " ", re.sub(r"[\"'“”‘’`]", "", t or "")).strip().lower()


def evidence_verified(quote: str, source: str) -> bool:
    """Verify that an LLM quote appears in the source text (minimum length 8 characters to reject vague fragments)."""
    q = _flat(quote)
    return len(q) >= 8 and q in _flat(source)


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def doc_key(url: str, title: str) -> str:
    """Create a deduplication key for a paper; merge multiple PMC URLs using the PMC ID or DOI when available."""
    m = re.search(r"PMC\d+", url or "", re.I)
    if m:
        return m.group(0).upper()
    m = re.search(r"10\.\d{4,9}/[^\s?#]+", url or "")
    if m:
        return m.group(0).lower().rstrip("/.")
    return norm_title(title) or (url or "")


STOP = set("the and for with using use used from into method methods protocol protocols assay assays study "
           "based via of in on to a an by or".split())


def topic_terms(topic: str, extra: list[str]) -> list[str]:
    """Split the user-provided technique description into lowercase terms for pre-filtering, Methods selection, and vendor proximity checks."""
    out: list[str] = []
    for tok in re.findall(r"[a-z0-9][a-z0-9\-]*", topic.lower()):
        if tok in STOP:
            continue
        if len(tok) >= 4 or any(ch.isdigit() for ch in tok):  # Keep terms such as cas9 and sgrna; discard very short tokens
            out.append(tok)
    out += [e.lower().strip() for e in extra if len(e.strip()) >= 3]
    return list(dict.fromkeys(out))


# Paper section headings (the entire line must be a heading). Methods may appear before Results or near the end (Nature-style layout).
_HEAD = r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?[ \t]*(?:\d+\.?[ \t]*)?"
_TAIL = r"(?:\*\*)?[ \t]*:?[ \t]*$"
START_RE = re.compile(
    _HEAD + r"(?:materials?[ \t]+and[ \t]+methods?|methods?[ \t]+and[ \t]+materials?|online[ \t]+methods?|"
    r"star[ \t]*methods?|experimental[ \t]+(?:procedures?|section)|methodology|methods?)" + _TAIL,
    re.I | re.M)
END_RE = re.compile(
    _HEAD + r"(?:results?(?:[ \t]+and[ \t]+discussion)?|discussion|conclusions?|references?|bibliography|"
    r"acknowledg(?:e)?ments?|data[ \t]+availability|code[ \t]+availability|author[ \t]+contributions?|"
    r"competing[ \t]+interests?|funding|supplementary[ \t]+(?:information|materials?)|abbreviations)" + _TAIL,
    re.I | re.M)


def find_methods(text: str) -> tuple[str, bool]:
    """Extract the Methods section. Since "Methods" may also appear in the abstract, choose the longest matching candidate.
    If no sufficiently long section is found, fall back to the full paper and return False to indicate that Methods was not isolated precisely."""
    best = ""
    for m in START_RE.finditer(text):
        end = END_RE.search(text, m.end())
        stop = end.start() if end else min(len(text), m.end() + MAX_METHODS)
        seg = text[m.end():stop]
        if len(seg) > len(best):
            best = seg
    best = best[:MAX_METHODS]
    if len(best.strip()) >= 500:
        return best, True
    return text, False


def select_paragraphs(scope: str, terms: list[str], table: dict[str, dict], limit: int = EXCERPT_CHARS) -> str:
    """Methods sections can be long. Select paragraphs containing technique terms or vendor names, preserving order to reduce tokens and improve relevance."""
    keys = list(terms)
    for v in table.values():
        keys += [a.lower() for a in v["aliases"] if len(a) >= 6]
    paras = [p.strip() for p in re.split(r"\n+", scope) if len(p.strip()) >= 40]
    chosen, total = [], 0
    for p in paras:
        pl = p.lower()
        if any(k in pl for k in keys):
            p = p[:1200]
            if total + len(p) > limit:
                break
            chosen.append(p)
            total += len(p)
    return "\n".join(chosen) if chosen else scope[:3000]


# Sentence boundaries are line breaks or punctuation followed by whitespace and an uppercase letter/digit.
# The previous version treated every ". " as a sentence ending, splitting names such as "Jane Q. Researcher" at "Q.".
# Initials (Q.), "Dr. Smith", and abbreviations such as "e.g. the" are now handled more safely.
_BOUND = re.compile(
    r"(?:(?<=[a-z0-9\)\]]{2})|(?<=[A-Z]{3}))[.!?](?=\s+[A-Z0-9“\"(\[])|\n")


def sentence_at(text: str, start: int, end: int, cap: int = 320) -> str:
    """Return the sentence containing [start, end) as verbatim evidence."""
    lo = max(0, start - 700)
    left = lo
    for m in _BOUND.finditer(text, lo, start):
        left = m.end()
    hi = min(len(text), end + 700)
    m = _BOUND.search(text, end, hi)
    right = m.end() if m else hi
    s = text[left:right].strip()
    if len(s) > cap:
        a = max(0, (start - left) - cap // 2)
        s = s[a:a + cap]
    return s


def find_vendors(scope: str, table: dict[str, dict], terms: list[str]) -> list[dict]:
    """Scan for vendors. Keep one mention per vendor, preferring a mention near a technique term; otherwise keep the first mention.
    Only near=True mentions affect lead classification, preventing unrelated mentions (e.g. DMEM purchased from Thermo) from being misclassified."""
    low = scope.lower()
    out = []
    for name, v in table.items():
        best = None
        for pat in v["patterns"]:
            for m in pat.finditer(scope):
                near = any(t in low[max(0, m.start() - NEAR_WINDOW): m.end() + NEAR_WINDOW] for t in terms)
                cand = {"vendor": name, "kind": v["kind"], "near": near,
                        "sentence": sentence_at(scope, m.start(), m.end())}
                if near:
                    best = cand
                    break
                if best is None:
                    best = cand
            if best and best["near"]:
                break
        if best:
            out.append(best)
    return out


def classify(near_vendors: list[dict]) -> str:
    kinds = {v["kind"] for v in near_vendors}
    if "own" in kinds:
        return "own"
    if "competitor" in kinds:
        return "competitor"
    return "no_vendor"


LEAD_LABEL = {"competitor": "Uses a competitor", "no_vendor": "Uses the technique; vendor not specified", "own": "Mentions our product"}


# --------------------------------------------------------------------------- Region filtering
# Countries and cities are matched in the author-affiliation section near the beginning of the paper. The matching line serves as evidence; the LLM does not infer location.
COUNTRIES: dict[str, list[str]] = {
    "Germany": ["Germany", "Deutschland"],
    "United States": ["United States", "USA", "U.S.A."],
    "United Kingdom": ["United Kingdom", "UK", "England", "Scotland", "Wales"],
    "China": ["China", "P.R. China", "PR China"],
    "Japan": ["Japan"], "South Korea": ["South Korea", "Republic of Korea", "Korea"],
    "France": ["France"], "Italy": ["Italy"], "Spain": ["Spain"],
    "Netherlands": ["Netherlands", "The Netherlands"], "Switzerland": ["Switzerland"],
    "Sweden": ["Sweden"], "Denmark": ["Denmark"], "Norway": ["Norway"], "Finland": ["Finland"],
    "Belgium": ["Belgium"], "Austria": ["Austria"], "Canada": ["Canada"], "Australia": ["Australia"],
    "Singapore": ["Singapore"], "India": ["India"], "Israel": ["Israel"], "Brazil": ["Brazil"],
    "Taiwan": ["Taiwan"], "Hong Kong": ["Hong Kong"], "Poland": ["Poland"], "Ireland": ["Ireland"],
}
ALL_COUNTRY_PATTERNS = [(name, [_compile(a) for a in al]) for name, al in COUNTRIES.items()]
REGION_SCAN = 6000  # Search only the first 6,000 characters for affiliation information, avoiding country names in the body or references


def region_patterns(region: str) -> list[re.Pattern]:
    """For input such as "Germany, Berlin", expand country names to common variants (e.g. Deutschland); match other terms as entered."""
    pats: list[re.Pattern] = []
    for item in split_list(region):
        aliases = next((al for al in COUNTRIES.values() if _flat(item) in {_flat(a) for a in al}), None)
        pats += [_compile(a) for a in (aliases or [item])]
    return pats


def region_status(text: str, rpat: list[re.Pattern]) -> tuple[str, str]:
    """Return (status, note): match = target region found in affiliations; other = another country found; unknown = no country information found."""
    if not rpat:
        return "off", ""
    head = text[:REGION_SCAN]
    for p in rpat:
        m = p.search(head)
        if m:
            return "match", sentence_at(head, m.start(), m.end(), cap=200)
    found = [name for name, pats in ALL_COUNTRY_PATTERNS if any(p.search(head) for p in pats)]
    return ("other", "、".join(found)) if found else ("unknown", "")


REGION_LABEL = {"match": "Region match", "other": "Different region", "unknown": "Region unknown", "off": ""}


# --------------------------------------------------------------------------- Corresponding author / department-level affiliation / research group
def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c))


def author_key(name: str) -> str:
    """"Convert "Jane Q. Researcher" / "J. Q. Researcher" to "researcher j" (surname + first initial).
    Handles only "given name surname" formats; returns an empty string when uncertain. Empty keys are never used for merging."""
    s = re.sub(r"\b(?:prof|professor|dr|mr|ms|mrs|md|phd)\b\.?", " ", strip_accents(name).lower())
    toks = re.findall(r"[a-z]+", s)
    return f"{toks[-1]} {toks[0][0]}" if len(toks) >= 2 and len(toks[-1]) >= 2 else ""


# These terms are too generic to identify an institution reliably
GENERIC_INST = set(
    "department university universitat universite universidad universita institute institut school faculty college "
    "center centre laboratory laboratories division medicine medical biology biological sciences science research "
    "hospital technology national state academy health clinic graduate biomedical".split())
GENERIC_INST |= {t for al in COUNTRIES.values() for a in al for t in re.findall(r"[a-z]{5,}", a.lower())}


def inst_tokens(institution: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]{5,}", strip_accents(institution).lower()) if t not in GENERIC_INST}


def same_lab(a: dict, b: dict) -> bool:
    """Treat two papers as the same research group only when the corresponding-author key (surname + first initial) matches and the institution names share a distinctive token.
    If either author or institution is missing, do not merge: false duplicates are preferable to combining different people with common names such as "Wang L"."""
    ka, kb = author_key(a.get("corresponding_author", "")), author_key(b.get("corresponding_author", ""))
    if not ka or ka != kb:
        return False
    ta, tb = inst_tokens(a.get("institution", "")), inst_tokens(b.get("institution", ""))
    return bool(ta and tb and ta & tb)


EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_CORR_RE = re.compile(r"correspond(?:ing|ence)(?:\s+authors?)?\s*[:：]?\s*(?:to\s*[:：]?)?\s*([^\n]{3,200})", re.I)
_NAME_RE = re.compile(r"[A-Z][\w'’\-]*\.?(?:\s+[A-Z][\w'’\-]*\.?){1,3}")
_NOT_NAME = {"department", "university", "institute", "school", "center", "centre", "laboratory", "faculty",
             "college", "email", "e-mail", "address", "author", "authors"}


def find_correspondence(header: str) -> str:
    """Keyword-based fallback: extract a name from a "Correspondence: Name (email)" line. Email addresses are discarded and never stored or displayed."""
    hflat = _flat(header)
    for m in _CORR_RE.finditer(header):
        line = EMAIL_RE.sub(" ", m.group(1))
        for n in _NAME_RE.finditer(line):
            name = n.group(0).strip(" .")
            if not any(w.lower().strip(".") in _NOT_NAME for w in name.split()) and _flat(name) in hflat:
                return name
    return ""


_DEPT_RE = re.compile(
    r"\b(?:department|dept\.?|division|faculty|school of|chair of|institute of|laboratory of|center for|centre for)",
    re.I)
_UNI_RE = re.compile(r"universit|institut|college|hospital|max planck|helmholtz|charit|academy|research cent|laborator", re.I)


def split_affiliation(line: str) -> dict:
    """Split an affiliation such as "Department of X, University of Y, City, Country" into department, institution, and full affiliation.
    All returned values are substrings of the source line and are therefore directly verifiable."""
    segs = [s.strip() for s in line.split(",") if s.strip()]
    dept = next((s for s in segs if _DEPT_RE.search(s)), "")
    inst = next((s for s in segs if s != dept and _UNI_RE.search(s)), "")
    if dept and not inst and _UNI_RE.search(dept):  # "Max Planck Institute of X" is an institution, not a department
        dept, inst = "", dept
    first = next((s for s in segs if s in (dept, inst)), "")
    return {"department": dept, "institution": inst,
            "affiliation": line[line.find(first):].strip() if first else line.strip()}


def guess_affiliation(header: str) -> dict:
    """Keyword-based fallback: find a line near the beginning of the paper that looks like an author affiliation.
    This cannot establish whether the affiliation belongs to the corresponding author, so callers must set affiliation_clear=False and flag the relationship as unconfirmed."""
    for line in header[:1800].splitlines():
        line = line.strip()
        if not (15 <= len(line) <= 250) or line.count(",") < 2:
            continue
        has_dept, has_uni = bool(_DEPT_RE.search(line)), bool(_UNI_RE.search(line))
        has_country = any(p.search(line) for _, pats in ALL_COUNTRY_PATTERNS for p in pats)
        if (has_dept or has_uni) and (has_country or (has_dept and has_uni)):
            return split_affiliation(line)
    return {"department": "", "institution": "", "affiliation": ""}


# --------------------------------------------------------------------------- Lead scoring
# Rule-based scoring (not LLM scoring): scores remain consistent across runs and are explainable in the UI.
# These weights reflect the assumption that sales teams are looking for new customers; adjust them to match your company priorities.
TYPE_PTS = {"competitor": 35, "no_vendor": 25, "own": 10}   # Competitor user = potential replacement; unspecified vendor = potential introduction; own product = existing customer
REGION_PTS = {"match": 25, "unknown": 8, "other": 0}
RECENCY_PTS = [(1, 15), (3, 10), (5, 5)]                     # Award points based on publication age in years
UNVERIFIED_CAP = 20                                          # Cap the score for leads whose evidence did not pass verification


def score_lead(l: dict, region: str) -> tuple[int, list[dict]]:
    parts: list[dict] = []

    def add(label: str, pts: int, mx: int) -> None:
        parts.append({"label": label, "points": pts, "max": mx})

    add(f"Lead type: {l['lead_label']}", TYPE_PTS[l["lead_type"]], 35)
    if region != "off":
        add(f"{REGION_LABEL[region]}", REGION_PTS[region], 25)
    age = time.localtime().tm_year - int(l["year"]) if str(l["year"]).isdigit() else None
    add("Publication year" + ("" if age is not None else " (year unknown)"),
        next((p for yrs, p in RECENCY_PTS if age is not None and age <= yrs), 0), 15)
    add("Explicit reagent-source quote", 10 if l["reagent_source"] else 0, 10)
    add("Contact information (corresponding author 4 / institution 3 / department 3; verified)",
        (4 if l["corresponding_author"] else 0) + (3 if l["institution"] else 0) + (3 if l["department"] else 0), 10)
    n = len(l.get("papers") or [None])
    add(f"Repeated use by the same research group ({n} papers)", min(10, 5 * (n - 1)), 10)
    add("Methods section located", 5 if l["methods_found"] else 0, 5)
    score = round(100 * sum(p["points"] for p in parts) / sum(p["max"] for p in parts))
    if not l["evidence_verified"]:
        score = min(score, UNVERIFIED_CAP)
    return score, parts


# --------------------------------------------------------------------------- Tavily
def _tavily():
    from tavily import TavilyClient
    return TavilyClient(api_key=TAVILY_API_KEY)


def tavily_search(query: str, oa_only: bool, k: int) -> list[dict]:
    """Search and retrieve full text where possible (include_raw_content). Fall back to the simplest call if parameters are rejected."""
    kw: dict[str, Any] = {"max_results": k, "search_depth": TAVILY_DEPTH}
    if oa_only:
        kw["include_domains"] = OA_DOMAINS
    c = _tavily()
    try:
        r = c.search(query, include_raw_content=True, **kw)
    except Exception:  # noqa: BLE001
        r = c.search(query, **kw)
    return [{"title": x.get("title") or x.get("url") or "", "url": x.get("url") or "",
             "snippet": x.get("content") or "", "raw": (x.get("raw_content") or "")[:MAX_DOC_CHARS]}
            for x in r.get("results", []) if x.get("url")]


def tavily_extract(urls: list[str]) -> dict[str, str]:
    """Use extract to retrieve full text when search results do not include it. Return an empty result on failure without interrupting the main workflow."""
    try:
        r = _tavily().extract(urls=urls)
        return {x["url"]: (x.get("raw_content") or "")[:MAX_DOC_CHARS] for x in r.get("results", [])}
    except Exception:  # noqa: BLE001
        return {}


# --------------------------------------------------------------------------- LLM
SYSTEM = (
    "You are a careful analyst helping a biotech sales team find research labs that use a given technique. "
    "Use ONLY the text provided. Never invent names, companies or quotes. "
    "Answer with a single JSON object and nothing else."
)


def parse_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def llm_json(prompt: str, job: dict | None = None, purpose: str = "Agent decision") -> dict | None:
    """Call Nebius Token Factory and record auditable, non-sensitive call metadata."""
    from openai import OpenAI

    started = time.perf_counter()
    record = {
        "call_number": len(job.get("llm_calls", [])) + 1 if job is not None else None,
        "provider": "Nebius Token Factory",
        "model": LLM_MODEL,
        "purpose": purpose,
        "status": "running",
        "latency_ms": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "request_id": None,
        "response_parsed": None,
        "error": None,
    }
    try:
        client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=90)
        r = client.chat.completions.create(
            model=LLM_MODEL, max_tokens=800, temperature=0.1,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        parsed = parse_json(r.choices[0].message.content or "")
        usage = getattr(r, "usage", None)
        record.update({
            "status": "success",
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "request_id": getattr(r, "id", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
            "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
            "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
            "response_parsed": parsed is not None,
        })
        return parsed
    except Exception as exc:
        record.update({
            "status": "failed",
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        })
        raise
    finally:
     if job is not None:
        with JOBS_LOCK:
            calls = job.setdefault("llm_calls", [])
            record["call_number"] = len(calls) + 1
            calls.append(record)
            print(
                f"[LLM LOG] Job={job.get('id')} "
                f"Call={record['call_number']} "
                f"Status={record['status']} "
                f"Purpose={record['purpose']}"
            )
     else:
        print("[LLM LOG] WARNING: llm_json called without job")


def as_bool(x: Any) -> bool:
    return x if isinstance(x, bool) else str(x).strip().lower() in ("true", "yes", "1")


# --------------------------------------------------------------------------- Search planning: what to search next
FALLBACK_QUERIES = [
    "{t} materials and methods",
    "{t} protocol cells reagents purchased from",
    "{t} experimental procedures supplier",
    "{t} preprint methods",
    "{t} knockout validation methods",
    "{t} in vitro experiments methods section",
]


def seed_hint(req: "RunRequest") -> str:
    """Tell the planning model which existing lead is the seed and how the search should expand."""
    s = req.seed
    if not s:
        return ""
    if s.mode == "institution":
        dept = f" ({s.department})" if s.department else ""
        return (f"Seed lead: a lab at {s.institution}{dept} already uses this technique. Find OTHER labs at the same "
                f"institution: put the institution name in every query, and sometimes name other departments or core "
                f"facilities there.\n")
    return (f"Seed lead: a lab already uses the technique like this: {s.how_used or s.title}. Find OTHER labs doing "
            f"similar experiments (same kind of cells, organism, delivery method or assay) at other institutions. "
            f"Do not put the seed's institution in the query.\n")


def plan_next(req: "RunRequest", history: list[dict], step: int, n_read: int, n_leads: int, llm_on: bool, job: dict | None = None) -> dict:
    """Choose whether to continue searching with a new query or finish. Fall back to predefined queries if the LLM fails."""
    seed = req.seed
    t = req.topic + (f" {seed.institution}" if seed and seed.mode == "institution" and seed.institution else "")
    used = {_flat(h["query"]) for h in history}
    cands = [q.format(t=t) for q in FALLBACK_QUERIES]
    fb = next((q for q in cands if _flat(q) not in used), cands[(step - 1) % len(cands)])  # Skip queries already used in previous rounds
    if not llm_on:
        return {"action": "search", "query": fb, "reason": "No LLM available; using a fallback query"}
    done = "\n".join(f"- {h['query']}  ->  read {h['read']} papers, {h['new_leads']} new leads" for h in history) or "(none yet)"
    region = (f"Preferred region: {req.region}. Labs there are more valuable; you may add the region or its main "
              f"cities/institutes to a query when that helps.\n") if req.region.strip() else ""
    prompt = f"""You are an agent that finds open-access papers whose METHODS sections show labs using a technique.
Topic: {req.topic}
{region}{seed_hint(req)}Step {step} of {req.max_steps}. Papers read so far: {n_read}. Confirmed leads: {n_leads} (target {req.target_leads}).
Searches already run:
{done}

Write the next web search query (max 12 words). It must be worded differently from earlier ones: try synonyms,
a different delivery method / cell type / organism / assay context, or Methods-style phrases such as
"were purchased from" or "materials and methods". If leads already reach the target, or earlier searches
returned nothing new, return finish.
Return JSON: {{"action": "search" or "finish", "query": "...", "reason": "one short sentence in {req.lang}"}}"""
    try:
        print(f"[DEBUG] Entering plan_next, llm_on={llm_on}, job_id={job.get('id')}", flush=True)
        d = llm_json(prompt, job=job, purpose="Search planning")
        print(f"[DEBUG] llm_json returned: {d is not None}", flush=True)
    except Exception as e:
        print(f"[DEBUG] llm_json exception: {type(e).__name__}: {e}", flush=True)
        d = None
    if not d:
        return {"action": "search", "query": fb, "reason": "The model returned no valid output; using a fallback query"}
    action = "finish" if str(d.get("action", "")).lower() == "finish" else "search"
    query = str(d.get("query") or "").strip() or fb
    return {"action": action, "query": query, "reason": str(d.get("reason") or "").strip()}


# --------------------------------------------------------------------------- Single-paper analysis
def build_prompt(req: "RunRequest", header: str, excerpt: str) -> str:
    own = f"Our company sells: {req.own_company}.\n" if req.own_company.strip() else ""
    return f"""Topic the sales team cares about: {req.topic}
{own}You get the HEADER of a paper (title, authors, affiliations) and an excerpt of its METHODS section.

HEADER:
{header}

METHODS EXCERPT:
{excerpt}

Return JSON with exactly these keys:
"uses_topic": true only if the METHODS show the authors actually performed work with this topic themselves (not just citing it or discussing it),
"how_used": one sentence in {req.lang} describing how they used it,
"evidence": ONE verbatim quote (max 40 words) copied exactly from the METHODS EXCERPT showing the use, or "",
"reagent_source": ONE verbatim quote (max 40 words) from the METHODS EXCERPT saying where the reagents for this technique came from (a company, in-house, a repository), or "" if the text does not say,
"corresponding_author": the corresponding author's name copied exactly from the HEADER, or "",
"department": the corresponding author's department / division / institute-within-a-university, copied exactly from the HEADER (for example "Department of Genetics"), or "" if the HEADER does not state one,
"institution": the university or research institute, copied exactly from the HEADER, or "",
"affiliation": the full affiliation text for the corresponding author (department, institution, city, country), copied exactly from the HEADER, or "",
"affiliation_clear": true only if the HEADER makes clear that this affiliation belongs to the corresponding author (for example matching numbers or symbols); false if you had to guess,
"year": 4-digit publication year if it appears in the HEADER, else "" """


def analyze_paper(doc: dict, req: "RunRequest", terms: list[str], table: dict[str, dict], llm_on: bool,
                  rpat: list[re.Pattern] | None = None, job: dict | None = None) -> dict:
    """Analyze one paper and return either {"skip": reason} or a lead."""
    text = doc["text"]
    if not any(t in text.lower() for t in terms):
        return {"skip": "The technique term was not found in the full text", "why": "no_term"}
    # Check region before calling the LLM; strict mode can skip out-of-region papers and save tokens.
    reg, reg_note = region_status(text, rpat or [])
    if req.region_strict and reg == "other":
        return {"skip": f"Affiliation is outside the target region (paper lists: {reg_note})", "why": "region"}
    # Same-institution seed expansion: the seed institution must appear verbatim near the start of the paper. Variants may be missed intentionally.
    if req.seed and req.seed.mode == "institution" and req.seed.institution \
            and _flat(req.seed.institution) not in _flat(text[:REGION_SCAN]):
        return {"skip": f"Paper is not from the seed institution ({req.seed.institution})", "why": "institution"}
    sec, found = find_methods(text)
    scope = sec if found else text
    header = f"Title: {doc['title']}\n" + text[:HEADER_CHARS]
    vendors = find_vendors(scope, table, terms)
    excerpt = select_paragraphs(scope, terms, table)

    d, mode = None, "keywords"
    if llm_on:
        try:
            d = llm_json(build_prompt(req, header, excerpt), job=job, purpose="Paper analysis")
        except Exception:  # noqa: BLE001
            d = None
        if d:
            mode = "llm"

    if mode == "llm":
        uses = as_bool(d.get("uses_topic"))
        evidence = str(d.get("evidence") or "").strip()
        ev_ok = bool(evidence) and evidence_verified(evidence, scope)  # Verify that the quote appears in the Methods source text.
        how = str(d.get("how_used") or "").strip()
        reagent = str(d.get("reagent_source") or "").strip()
        rs_ok = bool(reagent) and evidence_verified(reagent, scope)
        hflat = _flat(header)

        def from_header(v: Any) -> str:  # Author and affiliation fields must also be found in the paper header.
            v = str(v or "").strip()
            return v if v and _flat(v) in hflat else ""

        author = from_header(d.get("corresponding_author")) or find_correspondence(header)
        dept, inst, aff = from_header(d.get("department")), from_header(d.get("institution")), from_header(d.get("affiliation"))
        if aff and not (dept and inst):  # If the model returns only the full affiliation, split it by commas into department and institution.
            sp = split_affiliation(aff)
            dept, inst = dept or sp["department"], inst or sp["institution"]
        aff_clear = as_bool(d.get("affiliation_clear")) and bool(aff or inst)
        year = str(d.get("year") or "").strip()
        year = year if re.fullmatch(r"(19|20)\d\d", year) and year in header else ""
    else:
        # Without an LLM, any technique term in Methods counts as use; evidence is taken directly from the source sentence.
        sl = scope.lower()
        pos = [(sl.find(t), t) for t in terms if sl.find(t) >= 0]
        uses = bool(pos)
        evidence, ev_ok, how, reagent, rs_ok = "", True, "", "", False
        if pos:
            i, t = min(pos)
            evidence = sentence_at(scope, i, i + len(t))
        author = find_correspondence(header)
        g = guess_affiliation(header)
        dept, inst, aff, aff_clear = g["department"], g["institution"], g["affiliation"], False
        year = ""

    if not uses:
        return {"skip": "The technique was not actually used in the Methods section", "why": "not_used"}

    if rs_ok:  # A vendor mentioned in the LLM-identified reagent-source quote is also considered relevant to the technique.
        for name, v in table.items():
            if any(p.search(reagent) for p in v["patterns"]):
                for x in vendors:
                    if x["vendor"] == name:
                        x["near"] = True
                        break
                else:
                    vendors.append({"vendor": name, "kind": v["kind"], "near": True, "sentence": reagent})
    near = [v for v in vendors if v["near"]]
    lead_type = classify(near)
    lead = {
        "key": doc_key(doc["url"], doc["title"]), "title": doc["title"], "url": doc["url"], "year": year,
        "corresponding_author": author, "department": dept, "institution": inst, "affiliation": aff,
        "affiliation_clear": aff_clear, "methods_found": found, "mode": mode,
        "papers": [{"title": doc["title"], "url": doc["url"], "year": year}],
        "how_used": how, "evidence": evidence, "evidence_verified": ev_ok,
        "reagent_source": reagent if rs_ok else "",
        "lead_type": lead_type, "lead_label": LEAD_LABEL[lead_type],
        "vendors_near": [{"vendor": v["vendor"], "kind": v["kind"], "sentence": v["sentence"]} for v in near],
        "vendors_elsewhere": [v["vendor"] for v in vendors if not v["near"]],
        "region": {"status": reg, "label": REGION_LABEL[reg], "note": reg_note},
    }
    lead["score"], lead["score_parts"] = score_lead(lead, reg)
    return lead


def lead_sort_key(l: dict) -> tuple:
    """Sort verified evidence first, then by score descending, and by newest publication year when scores tie."""
    y = int(l["year"]) if str(l.get("year", "")).isdigit() else 0
    return (0 if l["evidence_verified"] else 1, -l["score"], -y)


def merge_lead(m: dict, a: dict) -> dict:
    """Merge a second or subsequent paper from the same research group into one lead.
    Use the strongest paper for evidence, year, and usage description (verified > higher score > newer); combine vendor mentions and reclassify.
    Merge the paper list and rescore; repeated publications increase the "continued use by the same group" score component."""
    primary, other = (a, m) if lead_sort_key(a) < lead_sort_key(m) else (m, a)
    primary = dict(primary)
    papers = {p["url"]: p for p in m["papers"] + a["papers"]}
    primary["papers"] = sorted(papers.values(), key=lambda p: p.get("year") or "", reverse=True)
    for k in ("corresponding_author", "department", "institution", "affiliation"):  # Fill missing fields from the other paper.
        if not primary[k] and other[k]:
            primary[k] = other[k]
    vend = {v["vendor"]: v for v in other["vendors_near"] + primary["vendors_near"]}  # Prefer the primary paper for duplicate vendor names.
    primary["vendors_near"] = list(vend.values())
    primary["vendors_elsewhere"] = [x for x in dict.fromkeys(primary["vendors_elsewhere"] + other["vendors_elsewhere"])
                                    if x not in vend]
    primary["lead_type"] = classify(primary["vendors_near"])
    primary["lead_label"] = LEAD_LABEL[primary["lead_type"]]
    primary["score"], primary["score_parts"] = score_lead(primary, primary["region"]["status"])
    return primary


# --------------------------------------------------------------------------- Recommended next steps
def _google(q: str) -> str:
    return "https://www.google.com/search?q=" + quote_plus(q)


def _linkedin(q: str) -> str:
    return "https://www.linkedin.com/search/results/people/?keywords=" + quote_plus(q)


def lead_next_steps(l: dict, req: "RunRequest") -> list[dict]:
    """Generate rule-based next steps for sales; this does not call the model.
    Contact research provides search links by role and institution for a person to open manually. It does not scrape profiles or build personal dossiers:
    LinkedIn scraping is not permitted, and personal data in the EU must be handled in accordance with GDPR."""
    paper = {"text": "Open the original paper", "url": l["url"]}
    if not l["evidence_verified"]:
        return [{"title": "Manually verify the evidence first",
                 "detail": "The quoted sentence supplied by the model could not be found in the paper. Open the source and confirm that the technique was actually used before proceeding.",
                 "links": [paper]}]
    steps: list[dict] = []
    dept, inst, who = l["department"], l["institution"], l["corresponding_author"]
    if not (dept or inst):
        steps.append({"title": "Confirm the affiliation first",
                      "detail": "The institution could not be extracted reliably. Check the author-affiliation section in the original paper and confirm the corresponding author’s department and institution before proceeding.",
                      "links": [paper]})
    else:
        where = " ".join(f'"{x}"' for x in (dept, inst) if x)
        links = [{"text": "Search the lab / department team page", "url": _google(f"{where} people OR team OR members")},
                 {"text": "Search department administration / procurement contacts",
                  "url": _google(f'{where} "lab manager" OR technician OR procurement OR purchasing')}]
        if who:
            links.insert(0, {"text": f"Search {who}’s lab page", "url": _google(f'"{who}" {where} lab')})
        steps.append({"title": "Find the department page: who handles purchasing and day-to-day lab work?",
                      "detail": "The corresponding author is often the PI, while reagent purchasing may be handled by a lab manager, technician, postdoc, or institutional procurement team."
                                "Start with the lab team page and department administration page to identify these roles.",
                      "links": links})
        unit = inst or dept
        steps.append({"title": "LinkedIn: search manually by role and institution",
                      "detail": "These links search for roles and institutions. Open public profiles manually; bulk scraping is not recommended."
                                "When reaching out, refer to the experimental method or reagent comparison described in the paper.",
                      "links": [{"text": role, "url": _linkedin(f"{role} {unit}")}
                                for role in ("lab manager", "research technician", "purchasing")]})
    vend = "、".join(v["vendor"] for v in l["vendors_near"])
    if l["lead_type"] == "competitor":
        angle = f"They use {vend}. Prepare comparison points (price, lead time, validation data) and open with the relevant sentence from the paper’s Methods section."
    elif l["lead_type"] == "own":
        angle = "The paper mentions your company’s product, suggesting an existing customer. Route this lead to customer success or the account manager rather than treating it as a new prospect."
    else:
        angle = f"They use {req.topic}, but the supplier is not specified. They may produce reagents in-house or purchase them; clarify the source before discussing a potential partnership."
    steps.append({"title": "Suggested sales angle", "detail": angle, "links": []})
    n = len(l["papers"])
    if n >= 2:
        steps.append({"title": f"The same research group has {n} papers using this technique",
                      "detail": "This suggests ongoing demand and makes the group a higher-priority contact.",
                      "links": [{"text": f"{p['year'] + ' ' if p.get('year') else ''}{p['title'][:50]}", "url": p["url"]}
                                for p in l["papers"][:4]]})
    return steps


SKIP_ADVICE = {
    "paywall": "Full text was unavailable for many papers (paywalled or abstract-only). Set TAVILY_DEPTH=advanced or disable the open-access-only filter.",
    "no_term": "The retrieved full text did not contain the technique terms. Add English synonyms (e.g. guide RNA or gRNA) or use a more specific search query.",
    "not_used": "Many papers only cited or discussed the technique rather than using it. Increase the search rounds and try Methods-style phrases such as “were purchased from”.",
    "region": "Many papers were outside the target region. Broaden the region or add local city and university names.",
    "known": "Most newly found papers belonged to research groups already in your saved lead list and were excluded. Try different queries or broaden the search.",
    "institution": "Many papers were not from the seed institution. The institution may be written differently (abbreviation or language variant); consider expanding to similar experiments at other institutions.",
    "error": "Some papers could not be analyzed. See the task log for details.",
}


def build_next_actions(leads: list[dict], skips: Counter, req: "RunRequest") -> list[dict]:
    acts: list[dict] = []
    ver = [l for l in leads if l["evidence_verified"]]
    if ver:
        acts.append({"title": f"Research contacts for the top {min(3, len(ver))} leads",
                     "detail": "Starting with the highest-scoring leads, open each lead’s Next Steps: find the department page and lab manager / procurement roles"
                               "then review public profiles manually using the LinkedIn role-search links."})
    if len(leads) - len(ver):
        acts.append({"title": f"{len(leads) - len(ver)} leads did not pass evidence verification",
                     "detail": "Open the original papers and verify the evidence manually before contacting these leads; they are listed last."})
    multi = [l for l in leads if len(l["papers"]) >= 2]
    if multi:
        acts.append({"title": f"{len(multi)} research groups have multiple papers using this technique",
                     "detail": "Their papers have been merged into one lead to avoid duplicates. Repeated use suggests stable demand and higher priority."})
    if len(ver) < req.target_leads:
        top = [(k, n) for k, n in skips.most_common() if k in SKIP_ADVICE][:2]
        why = "; ".join(SKIP_ADVICE[k] for k, _ in top) if top else "Try adding search rounds or using a different set of queries."
        scope = "New this round: " if (req.exclude_labs or req.exclude_papers or req.seed) else ""  # Later rounds count only newly discovered research groups.
        acts.append({"title": f"{scope}Only {len(ver)} leads passed verification; target is {req.target_leads}",
                     "detail": why})
    acts.append({"title": "Find more leads",
                 "detail": "Research groups in your saved lead list and all previously read papers (including papers from skipped rounds) are automatically excluded. Only new research groups are returned.",
                 "action": "continue"})
    return acts


# --------------------------------------------------------------------------- Jobs (background threads + polling)
class LabRef(BaseModel):
    """A saved research group in the lead database; exclude it from the next search (same corresponding author + institution)."""
    corresponding_author: str = Field("", max_length=200)
    institution: str = Field("", max_length=300)


class SeedLead(BaseModel):
    """Use an existing lead as a seed to find new leads.
    institution = find other research groups at the same institution (potentially sharing procurement channels and core facilities);
    similar = find groups at other institutions doing similar experiments (same cell types, organisms, delivery methods, or assays)."""
    mode: str = Field("similar", pattern="^(similar|institution)$")
    title: str = Field("", max_length=300)
    corresponding_author: str = Field("", max_length=200)
    department: str = Field("", max_length=300)
    institution: str = Field("", max_length=300)
    how_used: str = Field("", max_length=600)
    evidence: str = Field("", max_length=800)


class RunRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=200)
    own_company: str = ""        # Your company / products, comma-separated
    competitors: str = ""        # Additional competitors, comma-separated (common vendors are already in the default table)
    extra_terms: str = ""        # English synonyms for the technique, comma-separated
    region: str = ""             # Target region, comma-separated country or city names in English, e.g. "Germany, Berlin"
    region_strict: bool = False  # True: discard papers whose affiliations list another country; keep papers with unknown affiliations and label them accordingly
    max_steps: int = Field(4, ge=1, le=6)
    target_leads: int = Field(10, ge=1, le=40)
    results_per_search: int = Field(8, ge=3, le=15)
    open_access_only: bool = True
    lang: str = "English"
    # The browser sends the following fields; the lead database and search history are stored in the browser and survive server restarts.
    exclude_labs: list[LabRef] = Field(default_factory=list, max_length=500)   # Saved research groups to exclude
    exclude_papers: list[str] = Field(default_factory=list, max_length=3000)   # Papers already read, including those from skipped rounds
    exclude_queries: list[str] = Field(default_factory=list, max_length=100)   # Queries already used; the agent will not repeat them
    seed: SeedLead | None = None                                                # Existing lead used as a search seed


JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def new_job() -> dict:
    job = {"id": uuid.uuid4().hex[:12], "status": "running", "created": time.time(), "trace": [], "steps": [],
           "leads": [], "stats": {}, "error": None, "seen": [], "history": [], "next_actions": [], "llm_calls": []}
    with JOBS_LOCK:
        for old in sorted(JOBS.values(), key=lambda j: j["created"])[:-29]:  # Keep only the 30 most recent jobs
            JOBS.pop(old["id"], None)
        JOBS[job["id"]] = job
    return job


def log(job: dict, msg: str) -> None:
    job["trace"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")


def run_agent(req: RunRequest, job: dict) -> None:
    """Main agent loop: plan -> search -> retrieve full text -> analyze -> update leads -> check stop conditions."""
    t0 = time.time()
    llm_on = bool(LLM_API_KEY)
    table = build_vendor_table(split_list(req.own_company), split_list(req.competitors))
    terms = topic_terms(req.topic, split_list(req.extra_terms))
    rpat = region_patterns(req.region)
    log(job, f"Topic: {req.topic} | Search terms: {', '.join(terms)} | Maximum rounds: {req.max_steps} | Lead target: {req.target_leads}")
    if rpat:
        log(job, f"Region: {req.region} ({'strict: discard papers affiliated with other countries' if req.region_strict else 'preferred: rank out-of-region papers lower'})")
    if not llm_on:
        log(job, "Warning: LLM_API_KEY is not set. Falling back to keyword-only mode (no LLM planning or explanations; evidence is taken directly from source sentences).")

    # The browser sends exclusions: saved research groups, previously read papers, and previously used queries. This preserves continuity across server restarts.
    known_labs: list[dict] = [x.model_dump() for x in req.exclude_labs]
    seed = req.seed
    if seed:  # Exclude the seed group itself so it is not returned as a new lead.
        known_labs.append({"corresponding_author": seed.corresponding_author, "institution": seed.institution})
        what = (f"Other research groups at the same institution ({seed.institution})" if seed.mode == "institution"
                else f"Other institutions conducting similar experiments (reference: {seed.title[:50] or seed.how_used[:50]})")
        log(job, f"Expanding from seed lead: {what}")
    seen: set[str] = set(req.exclude_papers)
    history: list[dict] = [{"query": q, "read": "?", "new_leads": "?"} for q in req.exclude_queries]
    done_queries: set[str] = {_flat(q) for q in req.exclude_queries}
    job["history"] = history
    if seen or req.exclude_labs:
        log(job, f"Excluding {len(seen)} previously read papers and {len(req.exclude_labs)} saved research groups")

    leads: dict[str, dict] = {}
    skips: Counter = Counter()  # Count why papers are skipped to generate next-step suggestions.
    n_read = 0
    empty_rounds = 0
    stop = "max_steps"

    def publish() -> None:
        for l in leads.values():
            l["next_steps"] = lead_next_steps(l, req)
        job["leads"] = sorted(leads.values(), key=lead_sort_key)  # Replace the list atomically so polling never sees a partial update.
        job["seen"] = list(seen)

    for step in range(1, req.max_steps + 1):
        if time.time() - t0 > MAX_SECONDS:
            stop = "timeout"
            log(job, f"Timeout after {MAX_SECONDS}s; stopping and finalizing with the results collected so far.")
            break
        n_verified = sum(1 for l in leads.values() if l["evidence_verified"])
        plan = plan_next(req, history, step, n_read, n_verified, llm_on, job=job)
        if plan["action"] == "finish" and step > 1:
            stop = "agent_finish"
            log(job, f"Round {step}: the agent decided to finish ({plan['reason']})")
            break
        query = plan["query"]
        rec = {"n": step, "query": query, "reason": plan["reason"], "results": None, "fresh": None,
               "read": None, "new_leads": None}
        job["steps"].append(rec)
        log(job, f"Round {step}: searching for “{query}” — {plan['reason']}")
        if _flat(query) in done_queries:
            log(job, "Query already used; skipping.")
            rec.update(results=0, fresh=0, read=0, new_leads=0)
            empty_rounds += 1
            if empty_rounds >= 2:
                stop = "no_new_results"
                break
            continue
        done_queries.add(_flat(query))

        results = tavily_search(query, req.open_access_only, req.results_per_search)
        fresh = []
        for r in results:
            k = doc_key(r["url"], r["title"])
            if k not in seen:
                seen.add(k)
                fresh.append(r)
        rec.update(results=len(results), fresh=len(fresh))
        log(job, f"  Retrieved {len(results)} results, including {len(fresh)} unread papers.")
        if not fresh:
            rec.update(read=0, new_leads=0)
            history.append({"query": query, "read": 0, "new_leads": 0})
            empty_rounds += 1
            if empty_rounds >= 2:
                stop = "no_new_results"
                log(job, "No new papers in two consecutive rounds; stopping.")
                break
            continue
        empty_rounds = 0

        # Retrieve full text; use Tavily Extract for results that did not include it.
        need = [r for r in fresh if len(r["raw"]) < MIN_TEXT][:5]
        if need:
            got = tavily_extract([r["url"] for r in need])
            for r in need:
                if len(got.get(r["url"], "")) > len(r["raw"]):
                    r["raw"] = got[r["url"]]
        docs = []
        for r in fresh:
            if len(r["raw"]) >= MIN_TEXT:
                docs.append({"title": r["title"], "url": r["url"], "text": r["raw"]})
            else:
                skips["paywall"] += 1
                log(job, f"  Skipped (full text unavailable, possibly paywalled): {r['title'][:60]}")
        rec["read"] = len(docs)
        n_read += len(docs)

        def safe(doc: dict) -> dict:
            try:
                return analyze_paper(doc, req, terms, table, llm_on, rpat, job=job)
            except Exception as e:  # noqa: BLE001; one paper failing should not stop the entire task.
                return {"skip": f"Analysis failed: {str(e)[:80]}", "why": "error"}

        with ThreadPoolExecutor(4) as ex:
            analyses = list(ex.map(safe, docs))
        new = 0
        for doc, a in zip(docs, analyses):
            if "skip" in a:
                skips[a.get("why", "other")] += 1
                log(job, f"  ✗ {doc['title'][:60]} — {a['skip']}")
                continue
            if a["key"] in leads:
                continue
            who = f"{a['corresponding_author']} · {a['institution']}".strip(" ·")
            if any(same_lab(a, k) for k in known_labs):  # A previously discovered research group.
                skips["known"] += 1
                log(job, f"  ↺ {doc['title'][:60]} — belongs to a previously discovered research group ({who}); excluded.")
                continue
            m = next((l for l in leads.values() if same_lab(l, a)), None)
            if m:  # Another paper from the same research group; merge it into the existing lead without taking a new slot.
                merged = merge_lead(m, a)
                del leads[m["key"]]
                leads[merged["key"]] = merged
                log(job, f"  ⊕ {doc['title'][:60]} — merged into an existing research group ({who}; now {len(merged['papers'])} papers).")
                continue
            if seed:
                a["from_seed"] = {"mode": seed.mode, "label": f"{'Same-institution expansion' if seed.mode == 'institution' else 'Similar-experiment expansion'}: {seed.title[:40]}"}
            leads[a["key"]] = a
            new += 1
            flag = "✓" if a["evidence_verified"] else "⚠ Evidence not verified"
            vend = ", ".join(v["vendor"] for v in a["vendors_near"]) or "None"
            reg = f"｜{a['region']['label']}" if a["region"]["label"] else ""
            log(job, f"  ● {doc['title'][:60]} — {a['score']} points | {a['lead_label']} (nearby vendors: {vend}) {reg} {flag}")
        rec["new_leads"] = new
        history.append({"query": query, "read": len(docs), "new_leads": new})
        publish()
        n_verified = sum(1 for l in leads.values() if l["evidence_verified"])
        if n_verified >= req.target_leads:
            stop = "target_reached"
            log(job, f"Reached the target with {n_verified} verified leads; stopping.")
            break

    publish()
    verified = sum(1 for l in leads.values() if l["evidence_verified"])
    job["next_actions"] = build_next_actions(job["leads"], skips, req)
    job["stats"] = {"papers_read": n_read, "leads": len(leads), "verified_leads": verified,
                    "steps": len(job["steps"]), "seconds": round(time.time() - t0, 1), "stop_reason": stop,
                    "mode": "llm" if llm_on else "keywords", "skips": dict(skips),
                    "known_labs_excluded": skips["known"], "labs_merged": sum(len(l["papers"]) - 1 for l in leads.values())}
    log(job, f"Completed: read {n_read} papers, found {len(leads)} leads ({verified} with verified evidence), elapsed {job['stats']['seconds']}s, stop reason: {stop}")


def _worker(req: RunRequest, job: dict) -> None:
    try:
        run_agent(req, job)
        job["status"] = "done"
    except Exception as e:  # noqa: BLE001
        job["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        job["status"] = "error"
        log(job, f"Error: {job['error']}")


def leads_csv(leads: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Score", "Lead type", "Region", "Papers from group", "Corresponding author", "Department", "Institution", "Affiliation match",
                "Paper title", "Year", "How the technique was used", "Evidence quote", "Evidence verified", "Nearby vendors", "Vendor evidence quote", "URL",
                "Other papers from the same group"])
    for l in leads:
        w.writerow([l["score"], l["lead_label"], l["region"]["label"], len(l["papers"]),
                    l["corresponding_author"], l["department"], l["institution"],
                    "Confirmed" if l["affiliation_clear"] else "Needs confirmation",
                    l["title"], l["year"], l["how_used"], l["evidence"], "Yes" if l["evidence_verified"] else "No",
                    "; ".join(v["vendor"] for v in l["vendors_near"]),
                    " | ".join(v["sentence"] for v in l["vendors_near"]), l["url"],
                    " | ".join(p["url"] for p in l["papers"] if p["url"] != l["url"])])
    return "\ufeff" + buf.getvalue()  # UTF-8 BOM helps spreadsheet applications open the CSV correctly.


def all_leads(job: dict) -> list[dict]:
    """Return leads shown in the UI and CSV: previously found leads (marked carried) plus newly found leads, re-sorted together."""
    carried = [dict(l, carried=True) for l in job.get("known", [])]
    return sorted(carried + list(job["leads"]), key=lead_sort_key)


# --------------------------------------------------------------------------- API routes
@app.post("/api/jobs")
def create_job(req: RunRequest) -> dict:
    if not TAVILY_API_KEY:
        raise HTTPException(400, "TAVILY_API_KEY is not configured on the server.")
    if not topic_terms(req.topic, split_list(req.extra_terms)):
        raise HTTPException(400, "Please enter the technique in English (papers are in English), e.g. sgRNA CRISPR Cas9. You may enter Chinese terms as English translations in the “Synonyms” field.")
    job = new_job()
    threading.Thread(target=_worker, args=(req, job), daemon=True).start()
    return {"job_id": job["id"]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found (the server may have restarted).")
    return {"id": job["id"], "status": job["status"], "error": job["error"], "trace": list(job["trace"]),
            "steps": [dict(s) for s in job["steps"]], "leads": all_leads(job), "stats": job["stats"],
            "next_actions": job["next_actions"], "llm_calls": [dict(c) for c in job.get("llm_calls", [])]}


@app.get("/api/jobs/{job_id}/csv")
def get_csv(job_id: str) -> Response:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return Response(content=leads_csv(all_leads(job)), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="leads-{job_id}.csv"'})


@app.get("/health")
def health() -> dict:
    return {"ok": True, "tavily": bool(TAVILY_API_KEY), "llm": bool(LLM_API_KEY), "llm_model": LLM_MODEL}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")
