"""UT-SKL-01…06: skills canonicalisation and counting (PRD §4.6C)."""

from __future__ import annotations

import pytest
from fakes import make_label, make_posting

from scout.analysis.skills import canonical_skill, canonical_skill_names, compute_skills
from scout.config import skill_aliases

VARIANTS = [
    ("Postgres", "PostgreSQL"), ("psql", "PostgreSQL"), ("postgresql", "PostgreSQL"),
    ("JS", "JavaScript"), ("ecmascript", "JavaScript"), ("javascript", "JavaScript"),
    ("K8s", "Kubernetes"), ("kubernetes", "Kubernetes"),
    ("ReactJS", "React"), ("react.js", "React"),
    ("Python3", "Python"), ("py", "Python"),
    ("ci/cd", "CI/CD"), ("CICD", "CI/CD"), ("Continuous Integration", "CI/CD"),
    ("LLMs", "Generative AI"), ("GenAI", "Generative AI"), ("large language models", "Generative AI"),
    ("golang", "Go"), ("c sharp", "C#"), ("cpp", "C++"), ("nodejs", "Node.js"),
    ("dotnet", ".NET"), ("power-bi", "Power BI"), ("MS Excel", "Excel"),
]


def test_skl_01_alias_merge_25_variants():
    assert len(VARIANTS) == 25
    for raw, want in VARIANTS:
        assert canonical_skill(raw) == want, raw


def test_skl_01b_unknown_title_cased_and_sql_separate():
    assert canonical_skill("  machine   vision ") == "Machine Vision"
    assert canonical_skill("SQL") == "SQL"
    assert canonical_skill("postgres") != canonical_skill("sql")
    assert canonical_skill("") == ""


def test_alias_file_shape():
    table = skill_aliases()["aliases"]
    assert 70 <= len(table) <= 110
    assert all(isinstance(v, list) and all(a == a.lower() for a in v) for v in table.values())
    names = canonical_skill_names()
    assert "PostgreSQL" in names and "SQL" in names


def _setup(n: int, skills_for):
    posts = [make_posting(i) for i in range(n)]
    labels = {p.id: make_label(f"P{i:02d}", skills=skills_for(i)) for i, p in enumerate(posts)}
    return posts, labels


def test_skl_02_once_per_posting_despite_repeats():
    posts, labels = _setup(3, lambda i: ["Python", "python3", "PY", "SQL"])
    stats = compute_skills(posts, labels, None)
    counts = {s.name: s.count for s in stats.top}
    assert counts == {"Python": 3, "SQL": 3}


def test_skl_03_cross_batch_duplicates_not_double_counted():
    posts, labels = _setup(4, lambda i: ["SQL"])
    stats = compute_skills(posts + posts[:2], labels, None)
    assert stats.scope_n == 4
    assert stats.top[0].count == 4


def test_skl_04_share_denominator_is_r_t():
    posts, labels = _setup(10, lambda i: ["SQL"] if i < 4 else ["Excel"])
    posts[9] = posts[9].model_copy(update={"snippet": ""})   # not in R_t
    stats = compute_skills(posts, labels, None)
    assert stats.scope_n == 9
    sql = next(s for s in stats.top if s.name == "SQL")
    assert sql.share == round(100 * 4 / 9, 1)


def test_skl_05_jd_rule_count_3_for_large_scope():
    # 15 postings: Python 3, SQL 2 -> only Python qualifies (>= 3)
    posts, labels = _setup(15, lambda i: (["Python"] if i < 3 else []) + (["SQL"] if i < 2 else []) + ["Excel"])
    stats = compute_skills(posts, labels, None)
    assert stats.top_skills_for_jd == ["Excel", "Python"]


def test_skl_05b_jd_rule_count_2_for_small_scope():
    posts, labels = _setup(14, lambda i: (["SQL"] if i < 2 else []) + (["Tableau"] if i == 0 else []))
    stats = compute_skills(posts, labels, None)
    assert stats.top_skills_for_jd == ["SQL"]


def test_skl_05c_rank_ties_name_asc_top10_and_jd_max5():
    names = [f"Skill {c}" for c in "ABCDEFGHIJKL"]
    posts, labels = _setup(20, lambda i: names)
    stats = compute_skills(posts, labels, None)
    assert [s.name for s in stats.top] == sorted(names)[:10]
    assert len(stats.top_skills_for_jd) == 5
    assert len(stats.evidence_ids) <= 10


def test_skl_06_seniority_scope_and_fallback():
    posts = [make_posting(i) for i in range(20)]
    labels = {p.id: make_label(skills=["SQL"] if i < 12 else ["Excel"],
                               seniority="senior" if i < 12 else "junior")
              for i, p in enumerate(posts)}
    scoped = compute_skills(posts, labels, "senior")
    assert scoped.scope_n == 12 and not scoped.seniority_fallback
    assert [s.name for s in scoped.top] == ["SQL"]
    fb = compute_skills(posts, labels, "lead")
    assert fb.scope_n == 20 and fb.seniority_fallback


def test_skl_06b_insufficient_and_employers():
    posts, labels = _setup(5, lambda i: [])
    stats = compute_skills(posts, labels, None)
    assert stats.insufficient and stats.top == []
    posts2 = [make_posting(i, company="Acme" if i % 2 else "Beta") for i in range(6)]
    labels2 = {p.id: make_label(skills=["SQL"]) for p in posts2}
    s2 = compute_skills(posts2, labels2, None)
    assert s2.distinct_employers_in_scope == 2 and not s2.insufficient


@pytest.mark.parametrize("missing", [True])
def test_unlabelled_postings_have_no_skills(missing):
    posts = [make_posting(i) for i in range(3)]
    labels = {posts[0].id: make_label(skills=["SQL"])}
    stats = compute_skills(posts, labels, None)
    assert stats.scope_n == 3 and stats.top[0].count == 1
