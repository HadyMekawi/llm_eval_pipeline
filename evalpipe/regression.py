from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field

from .config import Thresholds
from .runner import RunRecord


@dataclass
class CaseDiff:
    id: str
    base_score: float
    cand_score: float
    base_passed: bool
    cand_passed: bool
    status: str

    @property
    def delta(self) -> float:
        return round(self.cand_score - self.base_score, 4)


@dataclass
class Comparison:
    baseline: RunRecord
    candidate: RunRecord
    diffs: list[CaseDiff]
    mean_delta: float
    ci_low: float
    ci_high: float
    verdict: str = "PASS"
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def by_status(self, *status: str) -> list[CaseDiff]:
        return [d for d in self.diffs if d.status in status]


def paired_bootstrap(deltas: list[float], iters: int = 5000, seed: int = 0) -> tuple[float, float]:
    if not deltas:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(statistics.fmean(rng.choices(deltas, k=n)) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def compare(baseline: RunRecord, candidate: RunRecord, th: Thresholds) -> Comparison:
    base = {r.id: r for r in baseline.results}
    cand = {r.id: r for r in candidate.results}
    diffs: list[CaseDiff] = []

    for cid in sorted(base.keys() | cand.keys()):
        b, c = base.get(cid), cand.get(cid)
        if b is None:
            diffs.append(CaseDiff(cid, 0, c.score, False, c.passed, "added"))
            continue
        if c is None:
            diffs.append(CaseDiff(cid, b.score, 0, b.passed, False, "removed"))
            continue
        if c.error:
            diffs.append(CaseDiff(cid, b.score, c.score, b.passed, c.passed, "error"))
            continue
        if b.fingerprint != c.fingerprint:
            diffs.append(CaseDiff(cid, b.score, c.score, b.passed, c.passed, "changed"))
            continue
        if b.passed and not c.passed:
            status = "new_failure"
        elif not b.passed and c.passed:
            status = "fixed"
        elif c.score < b.score - 1e-9:
            status = "worse"
        elif c.score > b.score + 1e-9:
            status = "better"
        else:
            status = "same"
        diffs.append(CaseDiff(cid, b.score, c.score, b.passed, c.passed, status))

    paired = [d.delta for d in diffs if d.status in ("new_failure", "fixed", "worse", "better", "same")]
    mean_delta = round(statistics.fmean(paired), 4) if paired else 0.0
    lo, hi = paired_bootstrap(paired)
    comp = Comparison(baseline, candidate, diffs, mean_delta, round(lo, 4), round(hi, 4))

    cs = candidate.summary
    new_fail = comp.by_status("new_failure")
    if len(new_fail) > th.max_new_failures:
        comp.reasons.append(f"{len(new_fail)} new failure(s) (allowed {th.max_new_failures}): "
                            + ", ".join(d.id for d in new_fail[:8]))
    if cs["pass_rate"] < th.min_pass_rate:
        comp.reasons.append(f"pass rate {cs['pass_rate']:.0%} is below the floor of {th.min_pass_rate:.0%}")
    if mean_delta < -th.max_score_drop and hi < 0:
        comp.reasons.append(f"mean score dropped {mean_delta:+.3f} (95% CI {lo:+.3f}..{hi:+.3f}), "
                            f"tolerance {th.max_score_drop}")
    elif mean_delta < -th.max_score_drop:
        comp.warnings.append(f"mean score dropped {mean_delta:+.3f} but the 95% CI ({lo:+.3f}..{hi:+.3f}) "
                             "includes 0: likely noise, add cases or repeats to be sure")
    bl, cl = baseline.summary["p50_latency_ms"], cs["p50_latency_ms"]
    if bl and (cl - bl) / bl * 100 > th.max_latency_increase_pct:
        comp.reasons.append(f"p50 latency {bl:.0f}ms -> {cl:.0f}ms "
                            f"(+{(cl - bl) / bl:.0%}, budget +{th.max_latency_increase_pct:.0f}%)")
    if cs["errors"]:
        errs = [r.error for r in candidate.results if r.error]
        hint = " (quota exhausted: wait for the limit to reset or use another key)" if any(
            "quota" in e.lower() for e in errs) else ""
        comp.reasons.append(f"{cs['errors']} case(s) errored and were left out of the score comparison{hint}: "
                            + errs[0][:120])

    for label, rec in (("baseline", baseline), ("candidate", candidate)):
        served = rec.summary["models_served"]
        if len(served) > 1:
            comp.warnings.append(f"{label} was answered by several models because of fallback ({', '.join(served)}). "
                                 "Scores mix models; set GEMINI_STRICT=1 for a clean comparison")
    if changed := comp.by_status("changed"):
        comp.warnings.append(f"{len(changed)} case(s) changed definition since the baseline, excluded from the "
                             "stats; re-accept the baseline once reviewed")
    for st in ("added", "removed"):
        if items := comp.by_status(st):
            comp.warnings.append(f"{len(items)} case(s) {st} vs baseline")

    comp.verdict = "FAIL" if comp.reasons else "PASS"
    return comp
