# Graph

The diagram below is generated from the compiled graph, not drawn by hand:

```bash
uv run python -c "from scout.graph import build_graph; print(build_graph().get_graph().draw_mermaid())"
```

It needs no API keys. Solid lines are fixed edges. Dotted lines are conditional edges chosen by a routing function.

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

## Nodes

| Node | Job | Uses an LLM? |
|---|---|---|
| `gate_request` | Is this a hiring request? A regex catches pure greetings; otherwise the fast model classifies hiring / greeting / off-topic / unclear. Greetings and off-topic requests get a short reply and the run stops (`stopped_not_a_job`). Fails open | Yes (fast model to classify; reasoning model for the reply) |
| `intake` | Parse the request into role, location, country, seniority, work mode, currency; fill gaps from stored preferences | Yes (reasoning model, request text only) |
| `assess_request` | Run the ambiguity rules, the LLM backstop, and merge answers after a pause | Yes (backstop and answer merge) |
| `clarify` | `interrupt()` with 1–3 questions; validate the resume and its nonce | No |
| `plan_search` | Build the search plan: model-drafted title variants; Python sets location, window and target | Yes (title variants only) |
| `review_plan` | Optional second pause (only when the run was started with `review_plan`, e.g. `--review-plan` or the web checkbox): `interrupt()` shows the titles, area and date window; the user approves, edits or cancels before any fetch | No |
| `fetch_agent` | One model turn with `search_jobs` bound; checks caps first | Yes (reasoning model, tool calling) |
| `tools` | LangGraph `ToolNode` running `search_jobs` (budget gate, HTTP, compact `ToolMessage`) | No |
| `dedupe` | Exact-key dedupe over all raw postings so far | No |
| `screen_batch` | Label one batch of 15 postings (relevance, agency, seniority, pay period, skills) | Yes (fast model) |
| `join_batches` | Fan-in: count relevant postings, write the warning if the target was missed | No |
| `broaden_search` | Fixed ladder: level 1 adds variants and a 90-day window in the same area; level 2 first asks with `interrupt()` (`kind="widen_area"`), then widens the area only if the user says yes | No |
| `aggregate` | All analytics: demand, recency, employers, pay, skills, seniority, confidence, outlook | No |
| `write_brief` | Narrative from the analytics, typed number audit, template fallback, `MarketBrief` | Yes (reasoning model, ≤ 2 attempts) |
| `render_export` | Write `brief.json`, `brief.md`, `transcript.md`, `evidence.csv` and the best-effort `brief.pdf`; store the user's currency and country | No |

## Routing functions

All eight are pure: they read state and return the next node (or a list of `Send`). Seven are in `src/scout/routing.py`; `dispatch_batches` is in `src/scout/nodes/screen.py` because it builds `Send` payloads. Rules are checked top to bottom; the first match wins.

| Function | After | Decides | Rules |
|---|---|---|---|
| `route_after_gate` | `gate_request` | Hiring request or not | Greeting or off-topic, with status `stopped_not_a_job` → END. Hiring, unclear, or the classifier failed → `intake`. |
| `route_after_assess` | `assess_request` | **"Request clear?"** | Status is cancelled, not a job, unsupported market or failed → END. Still ambiguous and fewer than 2 pauses so far → `clarify`. Otherwise → `plan_search` (anything still unclear is resolved by defaults, logged as assumptions, with confidence capped at Medium). |
| `route_after_clarify` | `clarify` | Cancel or continue | The user chose cancel → END. Answer or skip → back to `assess_request`, which merges the answers and checks the request again. |
| `route_after_review` | `review_plan` | Approve or stop | The user cancelled at the plan review → END. Approved, edited, or no review asked for → `fetch_agent`. |
| `route_after_fetch_agent` | `fetch_agent` | Run a tool or stop fetching | The last message is an `AIMessage` with tool calls → `tools`. A fatal fetch error, a text reply, or caps reached → `dedupe`. |
| `dispatch_batches` | `dedupe` | Parallel fan-out | Postings not yet labelled, or whose salary changed since labelling → one `Send("screen_batch", BatchInput)` per 15 postings. Nothing new → `join_batches`. |
| `route_after_fetch` | `join_batches` | **"Enough postings?"** | Status failed (nothing could be fetched or labelled) → END. 60 or more relevant postings → `aggregate`. Fewer than 2 broadenings, call budget left, no fatal error → `broaden_search`. Otherwise → `aggregate`, with a warning that the target was missed. |
| `route_after_broaden` | `broaden_search` | Widen, keep or stop | Status cancelled (the user cancelled at the widen question) → END. The user declined to widen the area → `aggregate`, with an `AREA_KEPT` warning and no more searches. Otherwise (level 1, a widened area, or already country-wide) → `fetch_agent`. |

## Loops and their caps

| Loop | Cap |
|---|---|
| `assess_request` → `clarify` → `assess_request` | 2 pauses, 1–3 questions each |
| `fetch_agent` ⇄ `tools` | 3 counted calls and 4 model turns per pass; 9 calls per run |
| `join_batches` → `broaden_search` → `fetch_agent` | 2 broadenings; the second asks before widening the area |
| `write_brief` narrative attempts (inside the node) | 2, then template text for failing fields |

## Why `join_batches` is a node

All `screen_batch` tasks from one `dispatch_batches` call run in the same super-step. LangGraph runs `join_batches` only after all of them finish, and their results are merged first through the id-keyed reducer. A conditional edge placed on `screen_batch` would run inside each parallel task, before the merge, so it could not see the total number of relevant postings.
