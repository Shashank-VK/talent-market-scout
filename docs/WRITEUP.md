# Talent Market Scout: write-up

## Architecture

The agent is a LangGraph `StateGraph` with 15 nodes and 8 routing functions. A small gate comes first: the fast model classifies the request, and greetings or off-topic messages get a short reply and end without a job search (it fails open). After that it follows the brief's reference flow with one change: postings are labelled *before* the "Enough postings?" check, because the target counts relevant postings.

Step 4 of the brief (analyse with an LLM in batches) is the `screen_batch` fan-out. The fast model reads every posting, 15 per batch via `Send`, and labels relevance, seniority, skills, agency or direct employer, and pay period. The `merge_by_id` reducer and the `join_batches` node merge the results, and Python then counts the merged labels (shares, quartiles, recency, outlook). Batching is always on, so a market with more than 200 postings is the normal path (tested with 250). The split is deliberate: reading free text is where the model adds value; arithmetic is not, and counting in code makes the numbers repeatable and auditable.

So **Python owns every number**; the LLM parses, calls tools, labels and writes sentences. A typed audit checks every number in the prose against the analytics, with template text as the fallback.

Parallel or repeated state writers use reducers, so batches never clash and nothing is counted twice. Tool calling is real: `search_jobs` is bound with `bind_tools`; the model sees only a compact JSON summary, and the tool enforces a budget of 9 calls per run.

Each run also writes a four-page PDF built only from the brief's numbers. A `Store` remembers each user's currency and country. The same graph runs from the CLI or a local FastAPI page.

## Human-in-the-loop

There are up to three pauses, all `interrupt()` calls resumed with `Command(resume=...)` on the same `thread_id`, with `InMemorySaver` as the checkpointer.

The first is in `clarify`. Rules flag vague titles, regions instead of cities, shared city names and missing countries; an LLM check backs them up. On "Engineer, Texas" the agent asked two questions (whole state or a city; which kind of engineer); "Austin" and "software" gave a brief from 88 relevant postings. Each question has a default, and the payload carries a nonce. On resume only `clarify` re-runs from its first line, so nothing with side effects precedes `interrupt()`. The user can answer, skip or cancel. There are at most two clarification pauses, and a vague answer is not asked again: the default is applied, logged, and confidence is capped at Medium. A golden set scored 20/20.

The second guards the search area. Broadening level 1 stays inside the area. Level 2 would widen it, so `broaden_search` first asks: "I found only N relevant postings in X. Should I also search all of Y?" Yes widens (confidence capped at Medium); no keeps the brief to X with an `AREA_KEPT` warning; cancel ends the run.

The third is opt-in (`--review-plan`, or a checkbox in the web UI). `review_plan` sits between `plan_search` and `fetch_agent` and shows the plan: job titles, area and date window. The user approves it, edits any field, or cancels before a single API call is spent. Edits are validated in Python (titles de-duplicated and capped, windows limited to 30 or 60 days) and logged. It is off by default so the main flow stays one pause.

## Failure modes

- **Pay is thin outside the US.** JSearch has no structured salary, so pay is parsed from text. Bangalore: 8 usable salaries, 12.6% disclosure, Low confidence. Austin: 28 salaries, 36.4%, Medium.
- **Skills are undercounted.** The labeller sees the first 1,500 characters. In a 15-posting spot check, 3 had no skills because they opened with a company introduction.
- **Labels are imperfect.** The spot check agreed on relevance 13/15, agency 15/15 and seniority 14/15.
- **The outlook is a proxy.** It uses employer counts, agency share and posting age, with no candidate-supply data. Its thresholds are my judgement, checked on few markets.
- **One source, exact dedupe only.** Differently worded copies of one job are counted twice.
- **State is in memory.** Paused and in-progress runs are lost on restart (finished web runs reload from disk). Stop acts after the current step. Adzuna and the non-Meta providers are tested offline only.

## What's next

1. A persistent checkpointer (SQLite or Postgres) so paused and in-progress web runs survive a restart.
2. Adzuna as a second live source, with cross-source dedupe.
3. Skill extraction from the full description.
4. A larger evaluation set: more hand-checked labels across markets, plus golden briefs as regression tests.
5. Back-testing the outlook thresholds against real time-to-fill data.
