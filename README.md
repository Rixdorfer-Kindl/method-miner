# Method Miner

Enter a technology (e.g. `sgRNA CRISPR Cas9`). The agent searches open-access papers, reads their Methods sections, and identifies laboratories that have used the technology (or competing products). Each lead includes evidence quoted from the original paper and verified by code.

## Local Setup

```bash
pip install -r requirements.txt
export TAVILY_API_KEY=...        # Required
export LLM_API_KEY=...           # Nebius Token Factory key (also accepts NEBIUS_API_KEY); if omitted, falls back to keyword-based mode
uvicorn app:app --reload         # Open http://localhost:8000
python test_smoke.py             # Offline logic tests
```

Optional settings: `LLM_MODEL` (default: `Qwen/Qwen3-30B-A3B-Instruct-2507`), `LLM_BASE_URL`, `TAVILY_DEPTH` (basic/advanced), `MAX_SECONDS` (default: 240).

## Deployment (Railway / Render)

Upload `app.py`, `index.html`, `requirements.txt`, and `Procfile` (test files are not required). Set `TAVILY_API_KEY` and `LLM_API_KEY` in the platform's environment variables. Use the start command specified in the Procfile.

After deployment, visit `/health` and confirm that both `tavily` and `llm` are `true`.

## Workflow (Code Reading Order)

| **Step** | **Responsible Component** | **Code Location** |
|---|---|---|
| Decide what to search for next / whether to stop | LLM | `plan_next` |
| Search and retrieve full text | Tavily | `tavily_search` / `tavily_extract` |
| Deduplication (multiple URLs for the same paper) | Code | `doc_key` |
| Extract the Methods section | Code | `find_methods` / `select_paragraphs` |
| Determine whether and how the technology was actually used | LLM | `build_prompt` / `analyze_paper` |
| Verify that quoted sentences actually appear in the original text (hallucination prevention) | Code | `evidence_verified` |
| Check whether a vendor appears near the technology description | Code | `find_vendors` / `classify` |
| Decide when to stop | Code | 5 stopping conditions in `run_agent` |

## Stopping Conditions (`run_agent`)

1. The agent decides that it can finish (only takes effect from round 2 onward).
2. The maximum number of rounds is reached.
3. The number of verified leads reaches the target.
4. No new papers are found for 2 consecutive rounds.
5. Total runtime exceeds `MAX_SECONDS`.

Regardless of which condition triggers the stop, the agent completes normally with the results collected so far, rather than returning an error.

## Geographic Filtering

Enter an English country or city, such as `Germany, Berlin`. The code searches the first 6,000 characters of each paper (where author affiliations are usually listed). The matching line is displayed as the "Geographic Evidence".

- The default is **Priority Mode**: leads from other regions are retained, but receive lower scores and appear further down the list.
- Selecting "Only keep this region" enables **Strict Mode**: papers whose affiliations explicitly mention another country are discarded. Papers with no identifiable country information are retained and labeled "Region Unknown" (to avoid incorrectly excluding papers whose retrieved pages lack author affiliations).
- Limitations: If a paper lists multiple affiliations, a match in any one of them is sufficient. The system cannot distinguish whether the matching affiliation belongs to the corresponding author. When filtering by city, papers that mention only the country are classified as "No Match". Therefore, when filtering by city, it is recommended to enter both the country and city.

## Corresponding Author and Affiliation (Department-Level Precision)

Each lead displays three lines: **Corresponding Author / Department / Institution**. All three are extracted verbatim from the beginning of the paper and verified by code. Each item must be found in the original text. If it cannot be found, the interface displays "Not Extracted" rather than showing model-generated information.

- With an LLM: The model provides `department`, `institution`, `affiliation` (the complete affiliation line), and `affiliation_clear` (whether the paper explicitly identifies this affiliation as belonging to the corresponding author). If the model only provides the complete affiliation line, the code splits it by commas to extract the department and institution.
- Without an LLM: The code extracts the author from a line beginning with "Correspondence: Name" and looks for a line near the beginning of the paper that resembles an author affiliation, then splits it into department and institution. Since it cannot determine whether this affiliation belongs to the corresponding author, it is labeled "Affiliation Match Needs Confirmation".
- Author email addresses: Always discarded by the code. They are neither stored nor displayed.
- Limitations: Full-text web pages often omit superscript affiliation numbers, so the model may sometimes have to guess. When `affiliation_clear = false`, the interface prompts you to check the original paper.

## Grouping Leads by Research Group (`same_lab` / `merge_lead`)

The same research group often publishes multiple papers on similar topics. Therefore, **a lead represents a research group, not an individual paper**.

Leads are merged when the corresponding author (last name + first initial) is the same and the institution names share distinctive common terms. The paper lists are merged, vendor information is combined, and a "Research Group's Continued Use" bonus is added. Repeated papers from the same group do not occupy additional slots in the target lead count.

The matching logic is intentionally conservative: if either side is missing an author or institution, the leads are **not merged**. It is better to have duplicates than to merge different people with the same name (e.g. many researchers named "Wang L").

Known limitation: Two different institutions in the same city (e.g. FU Berlin and HU Berlin) may be incorrectly merged if their corresponding authors have the same name.

## Next Steps (`lead_next_steps` / `build_next_actions`)

Each lead includes a "Next Step: How to Contact" section.

1. Find the department website: Look for laboratory member pages, departmental administration or procurement contact pages (Google search links). The corresponding author is usually the PI, while purchasing is often handled by lab managers, technicians, postdocs, or the university's procurement department.
2. LinkedIn: Generate search links based on **"Job Title + Institution"** (lab manager / research technician / purchasing). **You manually open and review the results.**
3. Sales entry point: Different messaging approaches are suggested depending on whether the lab uses a competitor, has no specified supplier, or is already a customer of your company.
4. Leads without verified evidence receive only one next step: manually check the original paper first.

Intentionally excluded features: The agent does not automatically scrape LinkedIn or create profiles based on individual names. LinkedIn does not allow scraping, and personal data in the EU must be handled in compliance with GDPR.

The overall "Next Steps" section also provides recommendations based on the main reasons papers were skipped in the current run (full text unavailable / no technology keywords in full text / mentioned only as a citation, not actually used / geographic mismatch / belongs to an already identified research group). It also provides a **"Continue Finding New Leads"** button.

## Continue Finding New Leads (`continue_from`)

Clicking the button carries over the previous task ID. Papers already read, search terms already used (the agent will not repeat them), and research groups already identified are excluded. Only new research groups are returned.

The previous leads remain visible on the page and in the CSV export, labeled "Previously Found".

Note: Tasks are stored in server memory. They are lost when the service restarts. In that case, the agent runs as a completely new task.

## Scoring (`score_lead`)

The scoring rules are rule-based. The maximum score is converted to 100. Click "How Is the Score Calculated?" in the interface to see the individual components.

Scoring breakdown:

- Lead type: 35 (competitor customers receive the highest score)
- Geographic match: 25
- Publication date: 15
- Explicit reagent source statement: 10
- Contact information: 10 (corresponding author 4 + institution 3 + department 3)
- Research group's continued use: 10 (+5 for each additional paper)
- Located in Methods: 5

If no geographic filter is entered, the geographic component is excluded and the remaining components are proportionally rescaled to 100.

Leads whose evidence has not passed verification are capped at a maximum score of 20 and ranked below all verified leads.

## Lead Types

- **Used Competitor Products**: A competitor or other supplier is mentioned near the technology description in the Methods section (potential switching opportunity).
- **Used Technology · Supplier Not Specified**: The technology was used, but no reagent source was specified (the reagents may have been self-produced or the source may simply not have been reported).
- **Mentioned Our Product**: A name entered under "Our Company" is mentioned (existing customer / case study).

"Near" means that the supplier name is within 250 characters of a technology keyword (`NEAR_WINDOW`). This is a heuristic. The interface displays the original sentence for manual review before contacting the lead.
