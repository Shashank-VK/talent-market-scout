# Talent Market Scout

A LangGraph agent that turns a hiring request such as "Data Analyst, Bangalore" into a short market brief built from real job postings. Requests that aren't about hiring get a short reply and no search. If the request is vague, it pauses and asks 1–3 questions, then resumes on the same thread. It then plans a search, lets the model call a jobs API through a real LangChain tool, and removes duplicates. An LLM then reads every posting in parallel batches and labels it (relevance, seniority, skills, agency or direct employer, pay period). Python counts those labels and computes every number: posting counts, recency, top employers, the salary band, skill shares, confidence tags and the hiring outlook. So the model does two jobs, labelling postings and writing the prose around the numbers, and an audit checks that prose against the figures. The output is a Pydantic `MarketBrief`, saved as JSON, Markdown and a four-page PDF report, with a clarification transcript and an evidence CSV. It runs from the command line or a local web UI.

Job data: JSearch (Google for Jobs) via RapidAPI.

---

## Contents

- [Quick start](#quick-start)
- [Web UI](#web-ui)
- [Hosted demo](#hosted-demo)
- [How a run works](#how-a-run-works)
- [The graph](#the-graph)
- [State](#state)
- [Human in the loop](#human-in-the-loop)
- [Tool calling](#tool-calling)
- [How the numbers stay grounded](#how-the-numbers-stay-grounded)
- [Long-term memory](#long-term-memory)
- [Configuration](#configuration)
- [Tests](#tests)
- [Samples](#samples)
- [Cost and quotas per run](#cost-and-quotas-per-run)
- [Known Limitations](#known-limitations)
- [What's next](#whats-next)

More detail: [`docs/graph.md`](docs/graph.md) (graph and routing table), [`docs/WRITEUP.md`](docs/WRITEUP.md) (one-page write-up), [`docs/SPOT_CHECK.md`](docs/SPOT_CHECK.md) (label quality check).

---

## Quick start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env        # then fill in MODEL_API_KEY and RAPIDAPI_KEY
uv run scout run "Data Analyst, Bangalore"
```

An ambiguous request pauses and asks questions in the terminal:

```bash
uv run scout run "Engineer, Texas"
```

To answer the pause without typing (for scripts and demos), pass the answers as JSON. The keys are the question ids the agent prints (`q1`, `q2`, ...):

```bash
uv run scout run "Engineer, Texas" --answers '{"q1":"Austin","q2":"software"}'
```

`--user ID` picks whose stored preferences to use (default `local`; see [Long-term memory](#long-term-memory)).

Each completed run writes five files to `outputs/<thread_id>/`:

| File | Contents |
|---|---|
| `brief.json` | The full `MarketBrief` (Pydantic model dump) |
| `brief.md` | The same brief as readable Markdown |
| `brief.pdf` | A four-page report: cover with the outlook and headline numbers; charts (funnel, salary band, seniority mix, recency); what to post (skills, employers, titles); insights with confidence and method notes. Built only from the `MarketBrief` numbers (reportlab and matplotlib). If the PDF fails, the run still completes with a `PDF_EXPORT_FAILED` warning. |
| `transcript.md` | Questions asked and answers given |
| `evidence.csv` | The relevant postings analysed (id, title, company, date, URL) |

Runs started from the web UI also get `steps.json`, the list of progress steps, written by the web server so a reopened run can show how it was made. It is not part of the brief.

The CLI exits with code 0 when a brief was produced and 1 otherwise (cancelled, not a job request, unsupported market, or failed).

---

## Web UI

```bash
uv run scout web            # or: uv run scout web --port 8080
```

Then open http://127.0.0.1:8000. It is FastAPI plus one plain HTML/JS page, with no build step, and it drives the same compiled graph as the CLI.

- **Chat layout.** Type a request; past runs are listed in a sidebar. Finished runs reload from `outputs/`, so the history survives a server restart.
- **Live progress.** A progress bar with a percentage, the current stage and an estimated time left, all estimated from the node updates the graph streams. A **Stop** button ends the run after its current step.
- **Questions inline.** When the graph pauses (clarifying questions, or the "widen the area?" question) the questions appear in the chat. Answers go back as `Command(resume=...)` on the same thread, exactly as in the CLI.
- **The brief.** Rendered in the page, with downloads for the PDF report, JSON, Markdown, transcript and evidence CSV.
- **Display currency.** The pay band can be shown in another currency. Rates come from a public endpoint that needs no key (open.er-api.com); only the three-letter currency code is sent, and rates are cached for 24 hours. This is display only: the brief and its files are never converted.
- **Preferences.** Web runs use the user id `web` for stored preferences (one id per visitor when hosted).

---

## Hosted demo

**Live:** https://talent-market-scout-production.up.railway.app (Railway, HTTPS). No access code is needed for review. The two sample briefs open at no cost; a new search uses live job-search quota, so the run limits below apply.

It is the same web UI with `SCOUT_PUBLIC=1`, started with `scout web --host 0.0.0.0 --port $PORT --proxied`. [`render.yaml`](render.yaml) is a Render Blueprint for the same setup, as an alternative way to deploy.

**Secrets.** `MODEL_API_KEY` and `RAPIDAPI_KEY` are set in the host's environment variables (Railway's Variables tab; in `render.yaml` they are declared `sync: false`). None of them are in the repo. Settings read environment variables first and `.env` only as a local fallback, so no code changes between local and hosted.

**Protections** ([`src/scout/web/guard.py`](src/scout/web/guard.py)), all off locally and switched on by `SCOUT_PUBLIC=1`:

| Risk on a public link | Protection |
|---|---|
| Anyone spends the job-search quota and the model credits | Run limits, set by environment variables. On the live demo: 10 new runs per day in total, 1 per visitor IP per hour, 1 running at a time. A friendly message points to the samples when the limit is reached. Repeat queries within 24 hours come from the cache and cost nothing. |
| Optional access code | Setting `SCOUT_ACCESS_CODE` requires a code before any API call (constant-time compare, 8 guesses per 10 minutes per IP, a signed cookie tied to that browser). It is off on the live demo so reviewers can try it directly. |
| Visitors see each other's research | Each browser gets a signed visitor id and sees only its own runs, plus the two sample briefs. Other visitors' runs and files return 404. |
| Clickjacking, sniffing, leaking URLs | Content-Security-Policy (same origin only, no framing), `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: no-referrer`, HSTS over HTTPS, `no-store` on API responses. Cookies are HttpOnly, SameSite=Lax, Secure over HTTPS. |
| Internals exposed | API docs (`/docs`, `/openapi.json`) are off when hosted. Errors report only the exception type, never URLs or keys; a failed model call is logged with key-like strings hidden. |

The page also tells visitors that requests go to an AI model, so they shouldn't enter personal details. Files written by runs reset when the service restarts; the samples ship with the repo.

---

## How a run works

| Step | What happens | Nodes |
|---|---|---|
| 0. Gate | Is this a hiring request at all? A pure greeting ("hi", "thanks") is caught by a regex; anything else goes to the fast model, which classifies it as hiring, greeting, off-topic or unclear. Greetings and off-topic requests get a short reply from the reasoning model (or a fixed template if that call fails) saying Scout only researches hiring markets for one role in one place, and the run ends with status `stopped_not_a_job` without any job search. Hiring and unclear requests continue. If the classifier fails, the request continues (fails open). | `gate_request` |
| 1. Intake | Parse the request into role, location, country, seniority, work mode and currency. Only the request text goes to the model. Stored preferences fill gaps the request leaves. | `intake` |
| 2. Clarify | Rules check for a vague title ("Engineer"), a region instead of a city ("Texas"), a city name shared by several countries, a missing country, more than one role, or a request that isn't a job. An LLM check backs up the rules. If anything fires, the graph pauses with 1–3 questions and resumes with the answers. | `assess_request`, `clarify` |
| 3. Plan and fetch | The model drafts title variants. Python sets the location, the date window (60 days on the first pass) and the target (60 relevant postings). The model then calls `search_jobs` itself, one call per turn, inside a call budget. | `plan_search`, `fetch_agent`, `tools` |
| 4. Dedupe and analyse with the LLM in batches | Exact-key deduplication, then the `screen_batch` fan-out: every posting is sent, 15 per batch, through LangGraph's `Send`, and the fast model labels each one for relevance, seniority, skills, agency or direct employer, and pay period. The `merge_by_id` reducer and the `join_batches` node merge the batch results. Python then counts the merged labels (step 6). Batching is always on, so a market with more than 200 postings is the normal path, not a special case (tested with 250). | `dedupe`, `screen_batch`, `join_batches` |
| 5. Enough postings? | If fewer than 60 relevant postings were found, broaden and fetch again, at most twice. Level 1 adds title variants, matches on the full description and widens the window to 90 days, inside the same area. Level 2 would widen the area (to the region, or country-wide), so it first pauses and asks: "I found only N relevant postings in X. Should I also search all of Y?" Yes widens the search and caps confidence at Medium. No (or skip) stops searching; the brief covers only X and says so. Cancel ends the run. After that the run continues with what it has and says so in the brief. | `broaden_search` |
| 6. Analyse and write | Python counts the merged labels and computes demand, recency, employers, pay, skills, seniority, confidence tags and the outlook. The reasoning model writes the summary and insight sentences from those figures. A typed number audit checks the prose, and failing fields fall back to template text. The files, including the PDF report, are written last. | `aggregate`, `write_brief`, `render_export` |

Step 4 is where the LLM analyses the postings: it reads every one, because judging relevance, seniority and skills from free text is what a model is good at. It does not do the arithmetic. Shares, quartiles, recency and the outlook are counted in Python from the merged labels, so the numbers are repeatable and can be audited against the labels and the evidence CSV.

Labelling happens before the "enough postings?" check. The brief counts *relevant* postings, so the agent can only decide whether it has enough after it knows which postings are relevant.

---

## The graph

Generated from the compiled graph with
`uv run python -c "from scout.graph import build_graph; print(build_graph().get_graph().draw_mermaid())"` (no API keys needed). Dotted lines are conditional edges.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	gate_request(gate_request)
	intake(intake)
	assess_request(assess_request)
	clarify(clarify)
	plan_search(plan_search)
	review_plan(review_plan)
	fetch_agent(fetch_agent)
	tools(tools<hr/><small><em>__tools = search_jobs</em></small>)
	dedupe(dedupe)
	screen_batch(screen_batch)
	join_batches(join_batches)
	broaden_search(broaden_search)
	aggregate(aggregate)
	write_brief(write_brief)
	render_export(render_export)
	__end__([<p>__end__</p>]):::last
	__start__ --> gate_request;
	aggregate --> write_brief;
	assess_request -.-> __end__;
	assess_request -.-> clarify;
	assess_request -.-> plan_search;
	broaden_search -.-> __end__;
	broaden_search -.-> aggregate;
	broaden_search -.-> fetch_agent;
	clarify -.-> __end__;
	clarify -.-> assess_request;
	dedupe -.-> join_batches;
	dedupe -.-> screen_batch;
	fetch_agent -.-> dedupe;
	fetch_agent -.-> tools;
	gate_request -.-> __end__;
	gate_request -.-> intake;
	intake --> assess_request;
	join_batches -.-> __end__;
	join_batches -.-> aggregate;
	join_batches -.-> broaden_search;
	plan_search --> review_plan;
	review_plan -.-> __end__;
	review_plan -.-> fetch_agent;
	screen_batch --> join_batches;
	tools --> fetch_agent;
	write_brief --> render_export;
	render_export --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

15 nodes and 8 routing functions. The two decisions the brief asks for are `route_after_assess` ("Request clear?") and `route_after_fetch` ("Enough postings?"). `route_after_gate` ends greetings and off-topic requests before intake, `route_after_review` handles the optional plan-review pause, and `route_after_broaden` handles the answer to the "widen the area?" pause. The routing table is in [`docs/graph.md`](docs/graph.md).

`join_batches` is a node, not a conditional edge on `screen_batch`. An edge on `screen_batch` would run inside each parallel task before the other batches had merged, so it could not see the total.

---

## State

`ScoutState` is a `TypedDict` in [`src/scout/state.py`](src/scout/state.py). Fields written by one node per step use the default overwrite. Fields written by parallel nodes, or added to over several passes, use a reducer, so parallel writes never clash and nothing is counted twice.

| Group | Main fields | Reducer |
|---|---|---|
| Gate | `gate_kind`, `assistant_reply` | overwrite |
| Intake | `user_request`, `user_id`, `role`, `location`, `country`, `seniority`, `work_mode`, `requested_currency`, `parent_region`, `preferences_applied` | overwrite |
| Clarification | `is_ambiguous`, `clarifying_questions`, `clarification_attempts`, `clarify_action`, `confidence_cap` | overwrite |
| | `questions_and_answers`, `assumptions_made` | append (`operator.add`) |
| Run | `thread_id`, `execution_status`, `run_timestamp` | overwrite |
| | `warnings`, `errors`, `models_used` | append |
| Search plan | `search_plan` (current) | overwrite |
| | `search_plans_used` (history) | append |
| Fetching | `messages` (the tool-calling conversation) | `add_messages` |
| | `raw_postings`, `fetch_log`, `market_totals` | append |
| | `api_calls_used` | sum (`operator.add` on int) |
| | `api_call_budget`, `search_attempt`, `broaden_attempts`, `fetch_turns_this_pass`, `fatal_fetch_error`, `widen_declined` | overwrite |
| Dedupe | `unique_postings`, `duplicates_removed`, `multi_location_merged`, `missing_id_removed` | overwrite (recomputed from all raw postings each pass) |
| Labelling | `batch_results` (posting id → label), `screened_ids` | `merge_by_id` (dict union keyed by posting id; idempotent) |
| | `batch_errors` | append |
| | `relevant_count`, `screened_count`, `batches_dispatched` | overwrite (written by `join_batches`) |
| Output | `analytics`, `narrative`, `narrative_attempts`, `audit_issues`, `market_brief`, `export_paths` | overwrite |

Raw postings live in state for the analytics code. The model never sees them during fetching.

---

## Human in the loop

| Part | How it works |
|---|---|
| Where it pauses | Up to three places. (1) The `clarify` node calls `interrupt()` with a validated `ClarificationInterrupt`: the thread id, a nonce, the pause number, an echo of the parsed request, and 1–3 questions. Each question has options where useful and a stated default. (2) Optional, opt-in per run: `review_plan` pauses after `plan_search` and before any fetch (`kind="plan_review"`), showing the job titles, area and date window. The user approves (skip), edits any of them, or cancels; edits are applied in Python and logged as a `PLAN_EDITED` warning. Turn it on with `scout run ... --review-plan` or the "Review the search plan first" checkbox in the web UI. (3) `broaden_search` pauses before it would widen the search area (`kind="widen_area"`, see below). |
| Checkpointer | The graph compiles with LangGraph's `InMemorySaver`. A paused run is stored under its `thread_id`. |
| Resume | The client sends `Command(resume=ClarificationResume)` on the same `thread_id`. Only the `clarify` node runs again, from its first line. Earlier nodes come from the checkpoint. So the payload is built purely and nothing with side effects runs before `interrupt()`. |
| Nonce | `"{thread_id}:clarify:{attempt}"` (`"{thread_id}:widen:{level}"` for the widen question). It is the same when the node re-runs and changes for every new pause. A resume with the wrong nonce, or with an answer for a question that wasn't asked, is treated as "skip": defaults are applied and an `INVALID_RESUME` warning is logged. |
| Actions | `answer` (partial answers allowed; unanswered questions take their default), `skip` (all defaults), `cancel` (the run ends with status `cancelled`). |
| At most 2 clarification pauses | After the first answer, `assess_request` checks the request again. It pauses a second time only if a location problem is still unresolved (no location, unknown country, a city shared by several countries, remote with no country), or if the answer changed the role or location and a new rule fires. A vague answer does not trigger another question. The agent applies the default, logs the assumption in the run notes, and caps every confidence tag at Medium. |
| Area is never widened without asking | Broadening level 1 stays inside the requested area. Level 2 would widen it (to the region, or country-wide), so `broaden_search` first pauses with one question: "I found only N relevant postings in X. Should I also search all of Y?" **Yes** widens the search, and every confidence tag is capped at Medium. **No** or **skip** stops searching: the brief covers only X, records an `AREA_KEPT` warning, and its confidence follows the thin-data rules (Low or Medium). **Cancel** ends the run with status `cancelled`. `route_after_broaden` sends the run to END, `aggregate` or `fetch_agent` accordingly. The question is pure computation before `interrupt()`, so the node can safely re-run on resume. If the area is already country-wide there is nothing to widen and no pause. |
| CLI | `scout run` streams progress and reads the pause from `graph.get_state(config).interrupts`. It prints the questions with their defaults and reads answers inline. Press Enter for the default, type `/skip` for all defaults or `/cancel` to stop. Answers over 300 characters are asked for again without touching the graph. With `--answers '{...}'` the CLI answers from JSON instead; plan edits go under `"plan"`, e.g. `--review-plan --answers '{"q1":"software","plan":{"q3":"30 days"}}'`. The web UI shows the same questions in the chat and resumes the same thread. |
| Clean stops | A greeting or off-topic message (caught by `gate_request`), a request that isn't a job, or a country the job source doesn't cover ends the run with a clear message and no brief. |

---

## Tool calling

- **Real `bind_tools`.** `fetch_agent` binds the `search_jobs` tool (a LangChain `@tool`) to the reasoning model with `parallel_tool_calls=False`. The model chooses the title variant, page, window and match mode for each call. Python writes one plan message per pass and checks the caps before each model turn. If the model answers in text on its first turn, it gets one reminder, then the fallback model gets a try. If neither calls the tool, the run records `MODEL_DID_NOT_CALL_TOOL`.
- **Budget gate.** The tool checks every call before any HTTP request. It refuses a call when the country differs from the plan, the window is wider than the plan allows, a page is requested before the previous page showed more results, the same query was already sent, the run budget (9 calls) is used up, the pass limit (3 calls) is reached, or the turn cap (4 model turns per pass) is reached. A refused call returns an error `ToolMessage` and costs nothing.
- **Compact ToolMessage.** The tool returns a LangGraph `Command`. Postings go into `raw_postings` in state. The model sees only a JSON summary of at most 1,000 characters: the query used, counts fetched, new ids, the unique total so far, `has_more_pages`, calls remaining, whether it came from the cache, and any warnings or errors. It never sees titles, companies or descriptions during fetching.
- **Errors.** The HTTP client has a 5 s connect and 60 s read timeout. It retries twice, honours `Retry-After` up to 30 s, and throttles requests. Bad credentials, an exhausted quota or a rate limit set a fatal fetch error. The run then stops fetching and analyses what it has, with a warning. If nothing at all was fetched, the run ends `failed` with no brief.

---

## How the numbers stay grounded

The LLM labels postings and writes sentences. It never produces a number that appears in the brief. All figures come from Python in `src/scout/analysis/`.

**Deduplication** (`analysis/dedupe.py`). Exact keys only, checked in order; the first copy seen is kept:

1. The source's posting id.
2. `sha1(company | title | city)` after normalising (NFKC, case-fold, punctuation removed, legal suffixes such as "Pvt Ltd" dropped, tags like "(m/f/d)", "urgent" and requisition codes removed from titles). An undisclosed company adds a hash of the first 120 characters of the description.
3. A multi-location key, `sha1(company | title | first 200 characters of the description)`, ignoring the city, so one syndicated ad posted in many cities counts once.

A later duplicate can fill in a missing salary or date on the kept copy. A posting whose salary changes this way is labelled again.

**Salary normalisation** (`analysis/salary.py`). JSearch returns no structured salary, so the source adapter keeps the pay sentence from the description (at most 300 characters) and a deterministic regex parses it. The currency is read only from that pay text, never from the rest of the description. It handles currency symbols and codes, ranges, "k", "LPA", "lakh" and "crore", and explicit period markers such as "per hour" or "a month". Then, for each posting:

1. Take the point value (the midpoint of a range).
2. Exclude pay in a currency other than the country's local currency (`FOREIGN_CURRENCY`). Nothing is converted.
3. Resolve the pay period in this order: a period given by the source; then, if the value sits in the annual band for that currency, treat it as annual; then an explicit marker in the text or the model's pay-period label, if the annualised value is within bounds; then the magnitude band.
4. Annualise: hour × 2,080, day × 260, week × 52, month × 12.
5. Exclude values outside the plausible bounds for the currency.
6. With 10 or more values, drop outliers beyond 3 × IQR from the quartiles (one pass).
7. If a seniority was requested and at least 5 values match it, use only those.

Exclusion reasons are counted and shown in the run notes: `PREDICTED`, `MISSING`, `INVALID`, `AMBIGUOUS_PERIOD`, `FOREIGN_CURRENCY`, `OUT_OF_BOUNDS`, `OUTLIER`. With fewer than 5 usable salaries there is no band. Quartiles use `statistics.quantiles(values, n=4, method="inclusive")` (the same as Excel's `QUARTILE.INC`). The brief shows P25, median and P75.

**Skills** are counted once per posting, after mapping spelling variants to one name through about 80 entries in `config/skill_aliases.toml` ("Postgres" and "PostgreSQL" count as one; SQL stays separate).

**Confidence tags** (`analysis/confidence.py`). Every insight has a tag and a reason such as "Medium: 28 disclosed salaries from 25 employers". "Direct employers" excludes staffing agencies and undisclosed companies.

| Insight | High | Medium | Otherwise |
|---|---|---|---|
| Demand volume | ≥ 60 relevant postings, ≥ 15 direct employers, top employer ≤ 30% | ≥ 25 postings, ≥ 5 direct employers | Low |
| Recency | ≥ 60 dated postings, ≤ 10% undated | ≥ 25 dated postings | Low |
| Top employers | ≥ 60 postings, ≥ 15 direct employers, ≤ 20% undisclosed | ≥ 25 postings, ≥ 5 direct employers | Low |
| Pay | ≥ 30 usable salaries, ≥ 5 employers, no employer > 50% of them, disclosure ≥ 25% | ≥ 10 salaries, ≥ 3 employers | Low (fewer than 5: no band) |
| Skills | ≥ 60 postings with text, ≥ 15 employers | ≥ 25 postings, ≥ 5 employers | Low |

Caps applied afterwards can only lower a tag: fewer than 10 relevant postings → Low everywhere. A vague answer or a widened search area → at most Medium. A seniority fallback → Medium. Batches that failed to label covering more than 20% of postings → Medium. Pay disclosed in under 25% of postings → pay at most Medium.

The thresholds start High at the same 60 postings the search aims for, so a normal city run can reach High. They require several employers so that one big employer cannot carry a finding.

**Hiring outlook** (`analysis/outlook.py`). An ordered rule; the first row that matches wins. Each row maps to one of the three label definitions in the brief.

| Row | Condition | Label |
|---|---|---|
| 0 | Fewer than 10 relevant postings | Hard to fill (Low confidence; the reason says the data is too thin to tell low demand from scarce talent) |
| 1 | At least 20 dated postings in the last 60 days, and ≥ 35% of them are 31–60 days old (ads stay open) | Hard to fill |
| 2 | ≥ 15 direct employers, **or** ≥ 8 direct employers with agencies posting ≥ 35% of ads and ≥ 30 relevant postings | Competitive |
| 3 | Both broadenings ran and fewer than 60 relevant postings were found | Hard to fill |
| 4 | Otherwise | Favourable |

The LLM can never change the label; `write_brief` copies it from the analytics. Outlook confidence is a separate check. Only Competitive can be High, because employer competition is the only thing postings show directly. Favourable and Hard to fill are at most Medium. Values near a cut-off (stale share 30–40%, 12–18 direct employers), the agency branch, a widened area or fewer than 60 postings also give Medium. Every outlook carries the caveat that it is a demand-side proxy with no candidate-supply data.

**Typed number audit** (`analysis/audit.py`). Every number in the model-written summary, insight statements, outlook reason and recommendation rationale is extracted and classed as percent, currency (including "6.2 L", "₹6,15,000", "$162k"), days or count. It must match an analytics value of the same class within max(1, 2%). A bare number with no unit must match an analytics value, or be 1–10 or the run year. Published thresholds, such as "60 days" or "35%", pass only with their own unit, so "60% require SQL" fails when SQL is at 59.8%. The writer gets two attempts. Any field that still fails is replaced with template text, and the run notes record `NARRATIVE_TEMPLATE_USED`. The key numbers, salary band and recommendations are rendered by Python, not the model.

---

## Long-term memory

The graph is compiled with a LangGraph `Store` for user preferences. `JsonFileStore` ([`src/scout/store.py`](src/scout/store.py)) is LangGraph's `InMemoryStore`, saved to `.cache/preferences.json` after every write, so preferences survive between CLI runs and web-server restarts.

- **Read.** `intake` reads `("users", user_id, "preferences")`. A stored currency is used when the request names none; a stored country is used when the request has no country (or to pick between same-named cities). `preferences_applied` in state records which stored values were used.
- **Write.** After a completed run, `render_export` stores the currency the user asked for and the country the run used.
- **Precedence.** Explicit request text wins, then a clarification answer, then the stored value, then the default.
- **Per user.** `--user ID` on the CLI (default `local`); the web UI uses `web`.

Tested in `test_it17`: a second run, with a fresh store loaded from the same file, picks up the currency from the first, and a different user id gets nothing.

---

## Configuration

Copy `.env.example` to `.env`. Never commit `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `SCOUT_LLM_PROVIDER` | `meta` | `meta`, `anthropic`, `openai`, `gemini` or `openrouter` |
| `SCOUT_MODEL_REASONING` | `muse-spark-1.3` | Model for intake, clarification, planning, tool calling and the brief. The samples used `muse-spark-1.3-contributor`. |
| `SCOUT_MODEL_FAST` | `muse-ember-1.1` | Model for batch labelling |
| `MODEL_API_KEY` | | Meta Model API key |
| `SCOUT_META_BASE_URL` | `https://api.meta.ai/v1` | Meta endpoint (OpenAI-compatible Responses API) |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY` | | Only the selected provider's key is needed |
| `SCOUT_FALLBACK_PROVIDER` | | Optional cross-provider fallback (needs that provider's key) |
| `SCOUT_JOB_SOURCE` | `jsearch` | `jsearch` or `adzuna` |
| `RAPIDAPI_KEY`, `JSEARCH_HOST` | | JSearch via RapidAPI |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | | Adzuna |
| `SCOUT_CACHE_DIR`, `SCOUT_OUTPUT_DIR`, `SCOUT_CACHE_ENABLED` | `.cache/`, `outputs/`, `true` | Disk cache and output folders |

**LLM.** The default is Meta's Model API. It is called through `langchain-openai` on the OpenAI-compatible Responses API, with `json_schema` structured output. The reasoning model and the fast model are each other's fallback. Every structured call follows the same ladder: primary model, then one retry with the validation error appended, then the fallback model. `src/scout/llm.py` holds the provider factory. To switch provider, set `SCOUT_LLM_PROVIDER`, the two model names and that provider's key. The samples ran on Meta's contributor tier, where Meta may train on traffic. For that reason the agent sends only the hiring request and public posting text to the model.

**Job source.** To use Adzuna, set `SCOUT_JOB_SOURCE=adzuna` and the two Adzuna keys. Both sources sit behind the same `JobSource` interface (`src/scout/tools/sources.py`), so the graph and the tool don't change. The agent uses public APIs only, with no scraping. It covers the 19 countries both sources support: gb, us, at, au, be, br, ca, ch, de, es, fr, in, it, mx, nl, nz, pl, sg, za.

---

## Tests

```bash
uv run pytest -q -p no:warnings
```

554 tests, all offline, in about 30 seconds. They use fake models and recorded HTTP fixtures, so no keys or quota are needed. They cover the off-topic gate, the routing functions, reducers, the interrupt and resume protocol (nonce, skip, cancel, invalid resume, the widen-area question: yes, no, cancel, and the plan review: approve, edit, cancel), the tool's budget gate, dedupe keys, pay parsing and annualisation, confidence tags, every outlook row, the number audit, the PDF report, the preference store, the web API (start, pause and resume, stop, history, downloads, currency rates) and the full compiled graph. One graph test runs a market with 250 postings and checks that every one is labelled, in batches of 15, and counted once. Live tests are marked `live` and run only with `SCOUT_LIVE=1`.

Two live checks were run by hand, with the scripts in `scripts/`:

- **Clarification golden set** (`scripts/golden_set.py`): 20 of 20 correct. 10 clear requests went straight through with no pause, and 10 ambiguous ones paused once each.
- **Label spot check** (`scripts/spot_check.py`, [`docs/SPOT_CHECK.md`](docs/SPOT_CHECK.md)): 15 live "Data Analyst, Bangalore" postings checked by hand. Relevance 13/15, agency flag 15/15, seniority 14/15, pay period 1/1. 3 of 15 postings had no skills extracted.

---

## Samples

Both samples are live runs on 2026-12-14 (JSearch data, Meta Muse models). Each folder holds `brief.json`, `brief.md`, `brief.pdf`, `transcript.md`, `evidence.csv` and `run_meta.json`.

| | [`01_clear_data_analyst_bangalore`](samples/01_clear_data_analyst_bangalore) | [`02_ambiguous_engineer_texas`](samples/02_ambiguous_engineer_texas) |
|---|---|---|
| Request | "Data Analyst, Bangalore" | "Engineer, Texas" |
| Pauses | 0 | 1, with 2 questions: whole state or a city ("Austin"); which kind of engineer ("software") |
| Researched | Data Analyst, Bangalore, India | Software Engineer, Austin, Texas, US |
| Retrieved / unique / relevant | 161 / 114 / 87 | 143 / 89 / 88 |
| Duplicates removed | 47 | 51, plus 3 multi-location merges |
| Source calls / broadenings | 6 / 1 | 5 / 1 |
| Outlook | Competitive (High): 61 direct employers, agencies 24.1% | Competitive (High): 57 direct employers, agencies 13.6% |
| Pay | Median ₹6,15,000 a year (P25 ₹4,15,000, P75 ₹7,01,000). Based on 8 salaries, 12.6% disclosure, Low confidence | Median $162,000 a year (P25 $137,000, P75 $186,000). Based on 28 salaries, 36.4% disclosure, Medium confidence |
| Top skills | SQL 59.8%, Data Visualization 43.7%, Excel 40.2% | REST APIs 36.4%, Java 22.7%, Generative AI 20.5% |

The Bangalore pay band is directional only. 76 of 87 relevant postings stated no pay, and 3 more were in a foreign currency.

---

## Cost and quotas per run

| Item | Per run | Notes |
|---|---|---|
| JSearch requests | At most 27 | 9 tool calls × 3 pages of 10 postings. The samples used 6 and 5 calls. |
| JSearch free plan | 200 requests a month | About 7 full uncached runs. Responses are cached on disk for 24 hours, so repeating a query the same day costs nothing. |
| LLM calls | Bounded by caps | The gate (1 fast-model call; a pure greeting needs none, an off-topic request adds 1 reply and stops), intake and clarification (a few calls), planning (1), tool-calling turns (at most 4 per pass, at most 3 passes), labelling (one call per batch of up to 15 newly found postings; sample 1 ran 5 + 4 = 9 batches over two passes), brief (at most 2). |
| LLM spend | Depends on the provider | The samples ran on Meta's contributor tier. With other providers, cost follows their token prices. |

---

## Known Limitations

- **Demand-side proxy only.** Postings show what employers advertise, not how many candidates exist. The outlook infers difficulty from employer competition and posting age. It has no candidate-supply data, and every brief says so.
- **One aggregator.** All data comes from JSearch (Google for Jobs). Its coverage and ranking shape every number. It returns no market total, so "how many jobs are open" means "how many relevant postings we retrieved", not the full market.
- **JSearch quota.** The free plan allows 200 requests a month, about 7 full uncached runs. A large market is capped at roughly 270 raw postings per run (9 calls × 30).
- **Salary comes from text.** JSearch returns no structured pay, so pay is parsed from descriptions. Disclosure is low in India (12.6% in the Bangalore sample), and those bands are directional. Pay periods are sometimes inferred from magnitude. Foreign-currency pay is excluded, not converted.
- **Skills are lower bounds.** The labeller sees the first 1,500 characters of each description. Postings that open with a long company introduction lose skills (3 of 15 in the spot check).
- **Exclusion counts follow the check order.** The foreign-currency check runs before period resolution. A posting with both a foreign currency and an unclear period is counted only as `FOREIGN_CURRENCY`, so the per-reason counts can differ slightly from a reading that resolves the period first. The band itself is unaffected.
- **No fuzzy dedupe.** Only exact normalised keys are used. Two copies of one job with differently worded titles are both counted.
- **Outlook thresholds are judgement calls.** 35% stale, 15 direct employers, and the 8-employer plus 35%-agency branch are my own choices. They are published so they can be challenged, and they were checked on only a few live markets. Posting dates may reflect a re-post rather than the first posting.
- **Label errors.** Relevance, agency and seniority labels come from a model. The spot check found 1–2 disagreements in 15 per label.
- **In-memory checkpointer.** A paused run lives in `InMemorySaver`. If the process restarts, the paused run is lost. The CLI pauses inline, so this matters mainly for the web server.
- **Adzuna not live-tested.** The Adzuna adapter is covered by offline tests only; the account was still awaiting approval.
- **Other LLM providers not live-tested.** Only Meta's Model API was run live. The Anthropic, OpenAI, Gemini and OpenRouter paths are wired and unit-tested, not checked against the real services.
- **Gemini and parallel tool calls.** With the Gemini provider the agent does not send `parallel_tool_calls`. If the model put two identical calls in one turn, both could run. Meta, OpenAI and Anthropic receive the flag.
- **Display currency is approximate.** The web UI's currency conversion uses a public rate feed, refreshed at most daily. It is for display only and never appears in the brief or its files.
- **Stop is not instant.** The web UI's Stop button takes effect after the current step; a model call already in flight finishes first.
- **Web runs in progress are lost on restart.** Live web runs (including a run paused on a question) are held in memory. Finished runs reload from `outputs/`.
- **Not built:** currency conversion inside the brief (pay in a foreign currency is excluded, not converted).

---

## What's next

1. A persistent checkpointer (SQLite or Postgres) so paused and in-progress web runs survive a server restart.
2. A second live data source (Adzuna once approved) merged with JSearch, with cross-source dedupe.
3. Full-description skill extraction, or a second pass over long descriptions, to remove the 1,500-character limit.
4. A larger labelled evaluation set: more spot-checked postings across markets, plus golden briefs to catch regressions in labels and outlook.
5. Back-testing the outlook thresholds against time-to-fill data, if any becomes available.
6. Trends over time from repeated runs of the same query.

---

Job data: JSearch (Google for Jobs) via RapidAPI.
