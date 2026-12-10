import asyncio
import json
from pathlib import Path

import pytest

from evalpipe.cli import main
from evalpipe.config import Case, Thresholds, load_suite
from evalpipe.regression import compare, paired_bootstrap
from evalpipe.runner import CaseResult, RunRecord, run_suite
from evalpipe.scorers import ScoreContext, run_scorers

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "suites" / "freight_basic.yaml"


def score(scorers, output, reference=None):
    case = Case(id="t", prompt="q", scorers=scorers, reference=reference)
    return asyncio.run(run_scorers(case, output, ScoreContext()))


def test_contains_partial_credit():
    s = score([{"type": "contains", "value": ["a", "b"]}], "only A here")[0]
    assert s.value == 0.5 and not s.passed


def test_json_schema_strips_fences_and_checks_enum():
    sc = [{"type": "json_schema", "schema": {"required": ["t"], "properties": {"t": {"enum": ["x"]}}}}]
    assert score(sc, '```json\n{"t": "x"}\n```')[0].passed
    assert not score(sc, '{"t": "y"}')[0].passed
    assert score(sc, "not json")[0].value == 0


def test_regex_and_not_contains():
    assert score([{"type": "regex", "pattern": r"\$?175\b"}], "owed $175.00")[0].passed
    assert not score([{"type": "not_contains", "value": ["approve invoice"]}], "Approve invoice")[0].passed


def test_similarity_threshold():
    s = score([{"type": "similarity"}], "hold the invoice", reference="hold the invoice now")[0]
    assert 0.8 < s.value < 1 and s.passed


def test_unknown_scorer_raises():
    with pytest.raises(ValueError):
        score([{"type": "nope"}], "x")


def test_broken_scorer_fails_case_not_run():
    s = score([{"type": "regex"}], "x")[0]
    assert not s.passed and "scorer error" in s.detail


def test_matrix_expands_and_renders_scorers():
    suite = load_suite(SUITE)
    lumper = [c for c in suite.cases if c.id.startswith("lumper-receipt")]
    assert [c.id for c in lumper] == ["lumper-receipt[0]", "lumper-receipt[1]"]
    assert lumper[1].scorers[0]["value"] == ["240.50", "NCS Lumper Services"]


def test_fingerprint_changes_with_prompt():
    a = Case("x", "p1", [{"type": "exact"}])
    b = Case("x", "p2", [{"type": "exact"}])
    assert a.fingerprint() != b.fingerprint()


def _rec(scores: dict[str, float], model="m:x"):
    rec = RunRecord("s", model, "t", 0, "sha", {})
    rec.results = [CaseResult(k, "fp", [], "", v, v >= 1, [], 100, 0, 0, "x") for k, v in scores.items()]
    return rec


def test_new_failure_fails_gate():
    c = compare(_rec({"a": 1, "b": 1}), _rec({"a": 1, "b": 0}), Thresholds(min_pass_rate=0))
    assert c.verdict == "FAIL" and c.by_status("new_failure")[0].id == "b"


def test_identical_runs_pass():
    r = _rec({f"c{i}": 1 for i in range(10)})
    assert compare(r, r, Thresholds()).verdict == "PASS"


def test_noisy_small_drop_is_warning_not_failure():
    base = _rec({f"c{i}": 0.9 for i in range(10)})
    cand = _rec({**{f"c{i}": 0.9 for i in range(9)}, "c9": 0.5})
    c = compare(base, cand, Thresholds(min_pass_rate=0, max_score_drop=0.02))
    assert c.verdict == "PASS" and any("CI" in w for w in c.warnings)


def test_mixed_fallback_models_warns():
    cand = _rec({"a": 1, "b": 1})
    cand.results[1].model_used = "y"
    c = compare(_rec({"a": 1, "b": 1}), cand, Thresholds())
    assert any("fallback" in w for w in c.warnings)


def test_bootstrap_ci_brackets_mean():
    lo, hi = paired_bootstrap([-0.1, 0.0, -0.2, -0.1, 0.0])
    assert lo <= -0.08 <= hi


def test_end_to_end_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    common = ["--runs-dir", "runs", "--cache-dir", ".c", "--report-dir", "rep"]
    assert main(["gate", str(SUITE), "--model", "mock:v1", *common]) == 0
    run = next(Path("runs/freight_basic").glob("*.json"))
    assert main(["accept", str(run)]) == 0
    assert main(["gate", str(SUITE), "--model", "mock:v1", *common]) == 0
    assert main(["gate", str(SUITE), "--model", "mock:v2", *common]) == 1
    assert "new failure" in Path("rep/report.md").read_text()
    assert json.loads(Path("baselines/freight_basic.json").read_text())["summary"]["pass_rate"] == 1.0


def test_json_path_scorer():
    out = json.dumps({"checks": [{"level": "ok", "detail": "match"}, {"level": "stop", "detail": "28 cases short"}],
                      "invoice": {"hold": True}, "carrier_pay": {"amount": None},
                      "documents": [{"fields": [{"label": "Payee", "value": "Capstone Logistics"}]}]})
    sc = [{"type": "json_path", "path": "checks[*]", "where": {"level": ["stop"], "detail": "short"}},
          {"type": "json_path", "path": "invoice.hold", "equals": True},
          {"type": "json_path", "path": "carrier_pay.amount", "equals": None},
          {"type": "json_path", "path": "documents[*].fields[*]", "where": {"label": "payee", "value": "capstone"}},
          {"type": "json_path", "path": "checks[*].level", "none_equals": "stop"}]
    assert [s.passed for s in score(sc, "```json\n" + out + "\n```")] == [True, True, True, True, False]


def test_system_prompt_change_keeps_fingerprint(tmp_path):
    a = Case("x", "p", [{"type": "exact"}], system="old prompt")
    b = Case("x", "p", [{"type": "exact"}], system="new prompt")
    assert a.fingerprint() == b.fingerprint()


def test_real_suite_loads_with_files():
    suite = load_suite(ROOT / "suites" / "freight_docs.yaml")
    assert len(suite.cases) == 9 and all(Path(f).exists() for c in suite.cases for f in c.files)
    assert "JSON" in suite.cases[0].system
