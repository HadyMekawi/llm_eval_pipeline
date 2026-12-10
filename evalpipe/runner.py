from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import Suite
from .providers import AuthError, Completion, Provider, get_provider
from .scorers import ScoreContext, run_scorers


@dataclass
class CaseResult:
    id: str
    fingerprint: str
    tags: list[str]
    output: str
    score: float
    passed: bool
    scores: list[dict]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    model_used: str
    error: str = ""
    samples: int = 1


@dataclass
class RunRecord:
    suite: str
    model: str
    started_at: str
    duration_s: float
    git_sha: str
    params: dict
    results: list[CaseResult] = field(default_factory=list)

    @property
    def summary(self) -> dict:
        ok = [r for r in self.results if not r.error]
        lat = sorted(r.latency_ms for r in ok) or [0]
        served = sorted({r.model_used for r in ok})
        return {
            "cases": len(self.results),
            "pass_rate": round(sum(r.passed for r in self.results) / len(self.results), 4),
            "mean_score": round(statistics.fmean(r.score for r in self.results), 4),
            "errors": sum(bool(r.error) for r in self.results),
            "p50_latency_ms": round(lat[len(lat) // 2], 1),
            "p95_latency_ms": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 1),
            "tokens": sum(r.input_tokens + r.output_tokens for r in self.results),
            "models_served": served,
        }

    def to_json(self) -> dict:
        return {**{k: v for k, v in asdict(self).items() if k != "results"},
                "summary": self.summary, "results": [asdict(r) for r in self.results]}

    @classmethod
    def load(cls, path: str | Path) -> "RunRecord":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        rec = cls(d["suite"], d["model"], d["started_at"], d["duration_s"], d["git_sha"], d["params"])
        rec.results = [CaseResult(**r) for r in d["results"]]
        return rec


_MIME = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".webp": "image/webp"}


class Cache:

    def __init__(self, root: Path | None, ttl_hours: float = 24):
        self.root = root
        self.ttl_s = ttl_hours * 3600
        if root:
            root.mkdir(parents=True, exist_ok=True)

    def key(self, spec, prompt, system, params, sample, files=()) -> str:
        blob = json.dumps([spec, prompt, system, params, sample, list(files)], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, k: str) -> Completion | None:
        if not self.root or not (p := self.root / f"{k}.json").exists():
            return None
        if time.time() - p.stat().st_mtime > self.ttl_s:
            return None
        c = Completion(**json.loads(p.read_text()))
        c.cached = True
        return c

    def put(self, k: str, c: Completion) -> None:
        if self.root:
            (self.root / f"{k}.json").write_text(json.dumps(asdict(c)))


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


async def run_suite(suite: Suite, model_spec: str, *, judge_spec: str | None = None,
                    concurrency: int = 4, cache_dir: Path | None = Path(".evalcache"), cache_ttl_hours: float = 24,
                    tags: list[str] | None = None, progress: bool = True) -> RunRecord:
    provider: Provider = get_provider(model_spec)
    judge_spec = judge_spec or suite.judge_model
    judge = get_provider(judge_spec) if judge_spec else None
    cache = Cache(None if provider.name == "mock" else cache_dir, cache_ttl_hours)
    sem = asyncio.Semaphore(concurrency)
    cases = [c for c in suite.cases if not tags or set(tags) & set(c.tags)]
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    done = 0

    async def one(case) -> CaseResult:
        nonlocal done
        samples, errors = [], []
        attachments = [(Path(f).name, _MIME.get(Path(f).suffix.lower(), "application/octet-stream"),
                        Path(f).read_bytes()) for f in case.files]
        hashes = case.file_hashes()
        for i in range(suite.repeats):
            k = cache.key(provider.spec, case.prompt, case.system, suite.params, i, hashes)
            comp = cache.get(k)
            if comp is None:
                async with sem:
                    try:
                        comp = await provider.complete(case.prompt, case.system, suite.params, case.id,
                                                       files=attachments)
                        comp.model_used = comp.model_used or provider.model
                        cache.put(k, comp)
                    except AuthError:
                        raise
                    except Exception as e:
                        errors.append(str(e))
                        continue
            scores = await run_scorers(case, comp.text, ScoreContext(judge=judge, latency_ms=comp.latency_ms))
            samples.append((comp, scores))

        done += 1
        if progress:
            print(f"  [{done}/{len(cases)}] {case.id}", flush=True)
        if not samples:
            return CaseResult(case.id, case.fingerprint(), case.tags, "", 0.0, False, [], 0, 0, 0, "",
                              error=errors[-1][:300], samples=0)

        sample_scores = [statistics.fmean(s.value for s in sc) if sc else 0.0 for _, sc in samples]
        sample_pass = [all(s.passed for s in sc) for _, sc in samples]
        comp0, scores0 = samples[0]
        return CaseResult(
            id=case.id, fingerprint=case.fingerprint(), tags=case.tags, output=comp0.text,
            score=round(statistics.fmean(sample_scores), 4),
            passed=sum(sample_pass) > len(sample_pass) / 2,
            scores=[asdict(s) for s in scores0],
            latency_ms=round(statistics.fmean(c.latency_ms for c, _ in samples), 1),
            input_tokens=sum(c.input_tokens for c, _ in samples),
            output_tokens=sum(c.output_tokens for c, _ in samples),
            model_used=",".join(sorted({c.model_used for c, _ in samples})),
            samples=len(samples),
        )

    tasks = [asyncio.create_task(one(c)) for c in cases]
    try:
        results = await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        for p in {provider, judge} - {None}:
            await p.aclose()
    rec = RunRecord(suite=suite.name, model=provider.spec, started_at=started.isoformat(timespec="seconds"),
                    duration_s=round(time.perf_counter() - t0, 2), git_sha=_git_sha(), params=suite.params)
    rec.results = sorted(results, key=lambda r: r.id)
    return rec
