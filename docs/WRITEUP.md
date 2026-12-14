# Talent Market Scout: write-up

## Architecture

The agent is a LangGraph `StateGraph` with 13 nodes and 5 routing functions. It follows the brief's reference flow with one change: postings are labelled *before* the "Enough postings?" check. The target counts relevant postings, so relevance must be known first. Labelling runs as parallel batches of 15 through `Send`.

The main design rule is that **Python owns every number**. The LLM parses the request, chooses tool calls, labels postings and writes sentences. Dedupe, pay annualisation, quartiles, skill counts, confidence tags and the outlook are deterministic code. A typed audit checks every number in the model's prose against the analytics. Fields that fail twice fall back to template text.

In `ScoutState`, parallel or repeated writers use reducers (append, a sum for `api_calls_used`, `merge_by_id` for batch labels), so batches never clash and nothing is counted twice. Raw postings stay in state. During fetching the model sees only a JSON summary of counts, at most 1,000 characters.

Tool calling is real: `search_jobs` is a `@tool` bound with `bind_tools`, and the model picks the title variant, page and window for each call. The tool enforces the plan and a budget of 9 calls per run (3 per pass).

## Human-in-the-loop

The pause is in the `clarify` node. Rules flag vague titles, regions instead of cities, shared city names and missing countries; an LLM check backs them up. On "Engineer, Texas" the agent asked two questions (whole state or a city; which kind of engineer). With "Austin" and "software" it produced a Software Engineer brief for Austin from 88 relevant postings. "Data Analyst, Bangalore" went straight through with no pause.

`interrupt()` sends a validated payload: 1–3 questions, each with a default, and a nonce built from the thread id and pause number. The graph is compiled with `InMemorySaver`, and the CLI resumes with `Command(resume=...)` on the same `thread_id`. On resume, only `clarify` re-runs from its first line, so nothing with side effects comes before `interrupt()`. A wrong nonce is treated as "skip" with a warning. The user can answer, skip or cancel. There are at most two pauses. The second happens only if a location problem is still unresolved or the answer changed the request. A vague answer is not asked again: the default is applied, logged as an assumption, and every confidence tag is capped at Medium. A clarification golden set scored 20/20: no pause on 10 clear requests, one pause on each of 10 ambiguous ones.

## Failure modes

- **Pay is thin outside the US.** JSearch has no structured salary, so pay is parsed from description text. Bangalore: 8 usable salaries, 12.6% disclosure, so the band is Low confidence. Austin: 28 salaries, 36.4% disclosure, Medium confidence.
- **Skills are undercounted.** The labeller sees the first 1,500 characters of each description. In a 15-posting spot check, 3 postings had no skills because their opening text was a company introduction.
- **Labels are imperfect.** The same spot check agreed with my judgement on relevance 13/15, agency flags 15/15 and seniority 14/15.
- **The outlook is a proxy.** It uses employer counts, agency share and posting age. It has no candidate-supply data. Its thresholds (15 direct employers, 35% stale) are my judgement, checked on few markets. Only Competitive can reach High confidence.
- **One source, exact dedupe only.** Coverage depends on Google for Jobs. Differently worded copies of the same job are counted twice.
- **Paused runs are in memory** and a restart loses them. Adzuna and the non-Meta providers are tested offline only.

## What's next

1. A persistent checkpointer (SQLite or Postgres) and a small web page that handles the pause.
2. Adzuna as a second live source, with cross-source dedupe.
3. Skill extraction from the full description.
4. A larger evaluation set: more hand-checked labels across markets, plus golden briefs as regression tests.
5. A `Store` for user preferences (currency, default country) and the optional plan-approval pause.
6. Back-testing the outlook thresholds against real time-to-fill data.
