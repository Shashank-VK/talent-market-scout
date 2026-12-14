"""PDF report: renders the sample briefs to four pages, survives missing data, never fails the export."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_render import brief_state

from scout.nodes import render as render_node
from scout.nodes.render import render_export
from scout.render.pdf import render_pdf
from scout.schemas import MarketBrief

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
SAMPLE_DIRS = ("01_clear_data_analyst_bangalore", "02_ambiguous_engineer_texas")


def load(name: str) -> MarketBrief:
    return MarketBrief.model_validate_json((SAMPLES / name / "brief.json").read_text(encoding="utf-8"))


def page_count(data: bytes) -> int:
    return data.count(b"/Type /Page") - data.count(b"/Type /Pages")


@pytest.mark.parametrize("name", SAMPLE_DIRS)
def test_sample_briefs_render_four_pages(tmp_path: Path, name: str):
    out = render_pdf(load(name), tmp_path / "brief.pdf")
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 20_000
    assert page_count(data) == 4


def test_missing_band_and_seniority_still_renders(tmp_path: Path):
    b = load(SAMPLE_DIRS[0])
    rec = b.recommendations.model_copy(update={
        "recommended_salary_band": None, "salary_band_note": "Not enough data (n = 2)",
        "top_skills_for_jd": [], "alternative_titles": []})
    insights = [i.model_copy(update={"metrics": []}) if i.dimension in ("seniority", "recency", "skills",
                                                                         "employers", "compensation") else i
                for i in b.insights]
    key = [m for m in b.key_numbers if m.unit != "currency_per_year" and m.name != "Pay disclosed"]
    thin = b.model_copy(update={"recommendations": rec, "insights": insights, "key_numbers": key})
    data = render_pdf(thin, tmp_path / "thin.pdf").read_bytes()
    assert data.startswith(b"%PDF") and page_count(data) == 4


def test_pdf_failure_does_not_fail_export(monkeypatch: pytest.MonkeyPatch):
    import scout.render.pdf as pdf_mod

    def boom(*a, **k):
        raise RuntimeError("no fonts")

    monkeypatch.setattr(pdf_mod, "render_pdf", boom)
    st = brief_state()
    out = render_export(st)
    assert "pdf" not in out["export_paths"] and "md" in out["export_paths"]
    assert out["execution_status"] == "completed_with_warnings"
    assert [w.code for w in out["warnings"]] == ["PDF_EXPORT_FAILED"]
    assert render_node.PATH_KEYS["brief.pdf"] == "pdf"
