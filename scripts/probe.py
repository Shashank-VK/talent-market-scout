"""Day 0 live probe (hard gate R32). Not part of the package.

Checks JSearch fields/salary/dates and the Meta Model API surface
(structured output, tool calling, parallel_tool_calls). Prints findings,
never keys. Raw JSearch bodies go to ../research/probe_raw/ (outside the repo).

Usage:  uv run python scripts/probe.py [jsearch|meta|all]
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT.parent / "research" / "probe_raw"


def load_env() -> None:
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))


def jsearch(query: str, country: str, date_posted: str = "all", num_pages: int = 1, tag: str = "") -> dict:
    t0 = time.time()
    r = httpx.get(
        f"https://{os.environ['JSEARCH_HOST']}/search-v2",
        params={"query": query, "country": country, "num_pages": num_pages, "date_posted": date_posted, "page": 1},
        headers={"x-rapidapi-host": os.environ["JSEARCH_HOST"], "x-rapidapi-key": os.environ["RAPIDAPI_KEY"]},
        timeout=40,
    )
    dt = time.time() - t0
    print(f"\n=== JSearch {query!r} country={country} pages={num_pages} -> HTTP {r.status_code} "
          f"{r.headers.get('content-type')} in {dt:.1f}s")
    quota = {k: v for k, v in r.headers.items() if "ratelimit" in k.lower()}
    print("  rate headers:", quota)
    try:
        body = r.json()
    except Exception:
        print("  non-JSON body:", r.text[:300])
        return {}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / f"jsearch_{tag or country}.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
    print("  top-level keys:", list(body.keys()))
    data = body.get("data")
    if isinstance(data, dict):
        print("  data keys:", list(data.keys()))
        jobs = data.get("jobs") or data.get("data") or []
    else:
        jobs = data or []
    print("  n jobs:", len(jobs))
    if not jobs:
        print("  body excerpt:", json.dumps(body)[:500])
        return body
    print("  job keys:", sorted(jobs[0].keys()))
    sal = [j for j in jobs if j.get("job_min_salary") or j.get("job_max_salary") or j.get("job_salary")]
    print(f"  with salary: {len(sal)}/{len(jobs)}")
    print("  salary periods:", Counter(j.get("job_salary_period") for j in jobs))
    print("  salary currency:", Counter(j.get("job_salary_currency") for j in jobs))
    for j in sal[:6]:
        print("   ", j.get("job_title")[:40], "|", j.get("job_min_salary"), j.get("job_max_salary"),
              j.get("job_salary_currency"), j.get("job_salary_period"), "| job_salary:", j.get("job_salary"))
    print("  dates:", [j.get("job_posted_at_datetime_utc") for j in jobs[:5]])
    print("  posted_at text:", [j.get("job_posted_at") for j in jobs[:5]])
    print("  missing date:", sum(1 for j in jobs if not j.get("job_posted_at_datetime_utc")))
    print("  desc lengths:", sorted(len(j.get("job_description") or "") for j in jobs)[:: max(1, len(jobs) // 6)])
    print("  publishers:", Counter(j.get("job_publisher") for j in jobs).most_common(6))
    print("  employers:", Counter(j.get("employer_name") for j in jobs).most_common(5))
    print("  cities:", Counter((j.get("job_city"), j.get("job_state"), j.get("job_country")) for j in jobs).most_common(5))
    print("  remote:", Counter(j.get("job_is_remote") for j in jobs))
    print("  ids unique:", len({j.get("job_id") for j in jobs}), "missing id:", sum(1 for j in jobs if not j.get("job_id")))
    return body


def probe_jsearch() -> None:
    jsearch("Data Analyst in Bangalore", "in", tag="in_bangalore")
    jsearch("Software Engineer in Austin, TX", "us", tag="us_austin")
    jsearch("Data Analyst in Bangalore", "in", num_pages=2, tag="in_bangalore_p2")


def probe_meta() -> None:
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel, Field

    base = os.environ.get("SCOUT_META_BASE_URL", "https://api.meta.ai/v1")
    key = os.environ["MODEL_API_KEY"]

    class Parse(BaseModel):
        role: str
        location: str | None = None
        country: str | None = Field(None, description="ISO 3166-1 alpha-2 lowercase")
        skills: list[str] = Field(default_factory=list, max_length=5)

    @tool
    def search_jobs(title: str, country: str, page: int = 1) -> str:
        """Search for job postings. One title per call."""
        return "ok"

    for model in [os.environ.get("SCOUT_MODEL_REASONING"), os.environ.get("SCOUT_MODEL_FAST"), "muse-spark-1.3"]:
        if not model:
            continue
        print(f"\n=== Meta model {model}")
        for use_resp in (True, False):
            surface = "responses" if use_resp else "chat"
            kw = dict(model=model, base_url=base, api_key=key, timeout=60, max_retries=1, max_tokens=2000)
            if use_resp:
                kw.update(use_responses_api=True)
            try:
                llm = ChatOpenAI(**kw)
                t0 = time.time()
                m = llm.invoke([HumanMessage("Reply with the single word: pong")])
                print(f"  [{surface}] plain ok {time.time()-t0:.1f}s: {str(m.content)[:80]!r} usage={m.usage_metadata}")
            except Exception as e:  # noqa: BLE001
                print(f"  [{surface}] plain FAILED: {type(e).__name__}: {str(e)[:300]}")
                continue
            for method in ("json_schema", "function_calling", "json_mode"):
                try:
                    t0 = time.time()
                    s = llm.with_structured_output(Parse, method=method)
                    prompt = "Parse this hiring request: 'Data Analyst in Bangalore, need SQL and Python'."
                    if method == "json_mode":
                        prompt += " Return JSON with keys role, location, country, skills."
                    out = s.invoke([HumanMessage(prompt)])
                    print(f"  [{surface}] structured {method} ok {time.time()-t0:.1f}s: {out}")
                except Exception as e:  # noqa: BLE001
                    print(f"  [{surface}] structured {method} FAILED: {type(e).__name__}: {str(e)[:250]}")
            for ptc in (False, None):
                try:
                    t0 = time.time()
                    kwargs = {} if ptc is None else {"parallel_tool_calls": ptc}
                    b = llm.bind_tools([search_jobs], **kwargs)
                    m = b.invoke([HumanMessage("Find Data Analyst jobs in India (country code 'in'). "
                                               "Also find Business Analyst jobs. Use the tool.")])
                    print(f"  [{surface}] tools ptc={ptc} ok {time.time()-t0:.1f}s: n_calls={len(m.tool_calls)} "
                          f"{[(c['name'], c['args']) for c in m.tool_calls]}")
                except Exception as e:  # noqa: BLE001
                    print(f"  [{surface}] tools ptc={ptc} FAILED: {type(e).__name__}: {str(e)[:250]}")
            try:
                llm2 = ChatOpenAI(**kw, reasoning_effort="low")
                m = llm2.invoke([HumanMessage("2+2? one word")])
                print(f"  [{surface}] reasoning_effort=low ok: {str(m.content)[:40]!r}")
            except Exception as e:  # noqa: BLE001
                print(f"  [{surface}] reasoning_effort FAILED: {type(e).__name__}: {str(e)[:200]}")
            try:
                llm3 = ChatOpenAI(**kw, temperature=0)
                llm3.invoke([HumanMessage("hi, one word")])
                print(f"  [{surface}] temperature=0 accepted")
            except Exception as e:  # noqa: BLE001
                print(f"  [{surface}] temperature FAILED: {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    load_env()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("jsearch", "all"):
        probe_jsearch()
    if what in ("meta", "all"):
        probe_meta()
