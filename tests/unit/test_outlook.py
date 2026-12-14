"""UT-OUT-01…09: hiring-outlook rule rows and outlook confidence (PRD §4.7)."""

from __future__ import annotations

import pytest

from scout.analysis.outlook import compute_outlook
from scout.constants import THIN_PREFIX
from scout.schemas import EmployerStats, RecencyStats


def run(n, e, stale, *, agency=0.0, top1=5.0, broaden=0, stopped=False, widened=False,
        stale_enabled=True, buckets=None):
    rec = RecencyStats(stale_share=stale, n_dated=n, insufficient=False, buckets=buckets or {})
    emp = EmployerStats(distinct_direct_employers=e, agency_share=agency, top1_share=top1, insufficient=False)
    return compute_outlook(n=n, recency=rec, employers=emp, broaden_attempts=broaden,
                           fetch_stopped=stopped, widened=widened, stale_enabled=stale_enabled)


# The six cases of the §4.7 check table (UT-OUT-01…06)
@pytest.mark.parametrize("n,e,stale,agency,broaden,label,row,conf", [
    (97, 25, 0.0, 0.0, 0, "Competitive", 2, "High"),
    (21, 3, 50.0, 0.0, 2, "Hard to fill", 1, "Medium"),
    (18, 6, None, 0.0, 2, "Hard to fill", 3, "Medium"),
    (0, 0, None, 0.0, 2, "Hard to fill", 0, "Low"),
    (60, 8, 10.0, 10.0, 0, "Favourable", 4, "Medium"),
    (95, 8, 8.0, 45.0, 0, "Competitive", 2, "Medium"),
])
def test_out_01_06_check_table(n, e, stale, agency, broaden, label, row, conf):
    o = run(n, e, stale, agency=agency, broaden=broaden)
    assert (o.label, o.row, o.confidence) == (label, row, conf)
    assert len(o.reason_template) <= 160 and "\n" not in o.reason_template
    assert len(o.confidence_reason) <= 160


def test_out_07_template_example():
    o = run(97, 25, 0.0)
    assert o.reason_template == "Competitive: 25 direct employers are hiring for this profile; based on 97 relevant postings."


def test_out_08_agency_branch():
    o = run(95, 8, 8.0, agency=45.0)
    assert o.agency_branch and o.label == "Competitive" and o.confidence == "Medium"
    assert not run(29, 8, 8.0, agency=45.0).agency_branch          # n < 30
    assert run(95, 8, 8.0, agency=34.9).label == "Favourable"
    assert not run(97, 25, 0.0, agency=45.0).agency_branch          # full branch fired


def test_out_09_only_competitive_can_be_high():
    assert run(200, 3, 0.0).confidence != "High"                    # Favourable
    assert run(200, 30, 50.0).confidence != "High"                  # Hard to fill (stale)
    assert run(200, 30, 0.0).confidence == "High"                   # Competitive


def test_row_order():
    # stale beats employers; employers beat scarcity
    assert run(100, 30, 40.0).row == 1
    assert run(40, 20, 0.0, broaden=2).row == 2
    assert run(40, 5, 0.0, broaden=2).row == 3
    assert run(40, 5, 0.0, broaden=1).row == 4


def test_stale_not_computable_skips_row1_and_caps_medium():
    o = run(100, 30, None)
    assert o.row == 2 and not o.stale_computable and o.confidence == "Medium"
    o2 = run(100, 30, 60.0, stale_enabled=False)
    assert o2.row == 2 and o2.stale is None and o2.confidence == "Medium"


def test_stale_reads_only_stale_share():
    a = run(100, 30, 0.0, buckets={"0-7": 50})
    b = run(100, 30, 0.0, buckets={"0-7": 50, "61-90": 40})
    assert (a.label, a.confidence) == (b.label, b.confidence)


def test_fetch_stopped_low_and_partial():
    o = run(40, 5, 0.0, stopped=True)
    assert o.label == "Favourable" and o.confidence == "Low" and o.fetch_stopped
    assert "partial" in o.reason_template
    assert not run(80, 30, 0.0, stopped=True).fetch_stopped        # target reached


def test_near_cutoffs_and_other_medium_conditions():
    assert run(100, 30, 32.0).confidence == "Medium"                 # stale near 35
    assert run(100, 16, 0.0).confidence == "Medium"                  # E near 15
    assert run(100, 30, 0.0, top1=31.0).confidence == "Medium"
    assert run(100, 30, 0.0, agency=51.0).confidence == "Medium"
    assert run(100, 30, 0.0, widened=True).confidence == "Medium"
    assert run(59, 30, 0.0).confidence == "Medium"


def test_s1_prefix_and_labels():
    o = run(7, 2, None)
    prefix = THIN_PREFIX.format(n=7)
    assert o.reason_template.startswith(prefix) and o.confidence_reason.startswith(prefix)
    for args in [(0, 0, None), (50, 20, 0.0), (50, 2, 50.0), (50, 2, 0.0)]:
        assert run(*args).label in ("Favourable", "Competitive", "Hard to fill")
