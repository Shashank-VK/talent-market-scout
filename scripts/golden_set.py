"""Live check of the clarify-or-skip decision on 20 prompts (PRD §7.3). Intake + assess only; no job search."""
from __future__ import annotations

import sys
import uuid

from scout.nodes.assess import assess_request
from scout.nodes.intake import intake

CLEAR = ["Data Analyst, Bangalore", "Backend Engineer, Remote US", "Registered Nurse, Houston",
         "Senior Java Developer, Pune", "Product Designer, London", "Data Scientist, Berlin",
         "Accountant, Toronto", "DevOps Engineer, Sydney", "Marketing Manager, Mumbai",
         "Mechanical Engineer, Manchester"]
AMBIGUOUS = ["Engineer, Texas", "Manager, California", "Analyst, India", "Developer, Cambridge",
             "Consultant, UK", "Designer", "Software Engineer, Dubai", "Nurse, Portland",
             "what's the weather tomorrow", "Engineer"]


def decide(text: str) -> tuple[bool, list[str]]:
    state = {"user_request": text}
    state.update(intake(state, {"configurable": {"thread_id": str(uuid.uuid4())}}))
    out = assess_request(state)
    return bool(out.get("is_ambiguous")), list(out.get("ambiguity_reasons") or [])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ok = 0
    for expect, prompts in ((False, CLEAR), (True, AMBIGUOUS)):
        for p in prompts:
            amb, why = decide(p)
            hit = amb == expect
            ok += hit
            print(f"{'OK  ' if hit else 'MISS'} expect={'pause' if expect else 'clear'} got={'pause' if amb else 'clear'}  {p!r} {why}")
    print(f"\n{ok}/20 correct")
