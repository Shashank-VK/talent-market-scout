# Label spot check (2026-12-14)

`scripts/spot_check.py` screened the first 15 live JSearch postings for "Data Analyst in Bangalore" (served from the same-day cache, so no extra quota) with the production `screen_batch` node and `muse-ember-1.1`/`muse-spark-1.3-contributor`. A human (the builder) judged each label against the posting text.

| Label | Agreed | Notes |
|---|---|---|
| Relevance (relevant / adjacent / irrelevant) | **13 / 15** | Disputed: an Excel-course "virtual internship" labelled relevant (arguably adjacent); a Data Analyst role in an internal-audit team labelled adjacent (arguably relevant). A "Data Analytics Trainer" was correctly labelled irrelevant |
| Agency flag | **15 / 15** | 5 staffing/recruitment firms flagged; the 10 direct employers not flagged |
| Seniority | **14 / 15** | One "senior" with no seniority evidence in the text |
| Pay period | **1 / 1** | Only one of the 15 stated pay ("₹80,000 per month" → month) |
| Skills | 12 / 15 had ≥ 1 skill | 3 empty: their first 1,500 characters were the company introduction, so skill counts are lower bounds (stated in every brief) |

## Clarification golden set (`scripts/golden_set.py`, live LLM)

**20 / 20** correct: 0 pauses on 10 clear requests (e.g. "Data Analyst, Bangalore", "Backend Engineer, Remote US", "Product Designer, London"), 1 pause on each of 10 ambiguous ones (e.g. "Engineer, Texas", "Developer, Cambridge", "Software Engineer, Dubai" (unsupported market), "what's the weather tomorrow" (not a job)).
