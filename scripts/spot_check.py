"""Label spot check: screen 15 cached live postings and print them for a human to judge (write-up numbers)."""
from __future__ import annotations

import sys

from scout.nodes.screen import screen_batch
from scout.schemas import BatchInput, PostingForLLM, salary_signature
from scout.tools.jsearch import JSearchSource
from scout.tools.sources import SourceQuery

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = JSearchSource().search(SourceQuery(title="Data Analyst", country="in", where="Bangalore",
                                             page=1, max_days_old=60), pass_no=1)
    print(f"cached={res.cached} http_attempts={res.http_attempts} n={len(res.postings)}")
    posts = res.postings[:15]
    items = [PostingForLLM(pid=f"P{i+1:02d}", title=p.title, company=p.company, location_display=p.location_display,
                           snippet=p.snippet, pay_text=p.pay_text) for i, p in enumerate(posts)]
    out = screen_batch(BatchInput(batch_id="spot", postings=items, id_map={it.pid: p.id for it, p in zip(items, posts)},
                                  role="Data Analyst", salary_sigs={p.id: salary_signature(p) for p in posts}))
    labels = out.get("batch_results", {})
    for it, p in zip(items, posts):
        lb = labels.get(p.id)
        print(f"\n{it.pid} | {p.title} | {p.company}\n   pay_text: {p.pay_text}\n   desc: {p.snippet[:260]!r}")
        if lb:
            print(f"   -> {lb.relevance} | {lb.seniority} | {lb.work_mode} | agency={lb.is_agency} | pay={lb.pay_period} | skills={lb.skills}")
