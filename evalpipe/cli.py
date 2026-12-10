from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
from pathlib import Path

from .config import load_suite
from .regression import compare
from .report import comparison_html, comparison_markdown, run_markdown
from .providers import AuthError, ProviderError
from .runner import RunRecord, run_suite


def _save_run(rec: RunRecord, out_dir: Path) -> Path:
    d = out_dir / rec.suite
    d.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9.]+", "_", rec.model)
    stamp = rec.started_at.replace(":", "").replace("-", "").replace("+0000", "Z")
    p = d / f"{stamp}_{safe_model}.json"
    p.write_text(json.dumps(rec.to_json(), indent=2), encoding="utf-8")
    return p


def _write_reports(cmp, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    md = comparison_markdown(cmp)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "report.html").write_text(comparison_html(cmp), encoding="utf-8")
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md + "\n")
    print("\n" + md)
    print(f"\nReports: {out / 'report.md'}  {out / 'report.html'}")


def _run(args, suite):
    use_cache = getattr(args, "use_cache", True) and not args.no_cache
    return asyncio.run(run_suite(suite, args.model, judge_spec=args.judge, concurrency=args.concurrency,
                                 cache_dir=Path(args.cache_dir) if use_cache else None,
                                 cache_ttl_hours=args.cache_ttl_hours, tags=args.tag))


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser(prog="evalpipe", description="LLM evaluation & regression pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_run_opts(p):
        p.add_argument("suite")
        p.add_argument("--model", required=True, help="provider:model, e.g. gemini:auto, mock:v1")
        p.add_argument("--judge", help="judge model spec (overrides suite judge_model)")
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument("--tag", action="append", help="only run cases with this tag (repeatable)")
        p.add_argument("--runs-dir", default="runs")
        p.add_argument("--cache-dir", default=".evalcache")
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--cache-ttl-hours", type=float, default=24, help="ignore cached answers older than this")
        p.add_argument("--system-file", help="use this system prompt instead of the suite's (to test a prompt change)")

    add_run_opts(sub.add_parser("run", help="run a suite once"))
    g = sub.add_parser("gate", help="run + compare against baseline, exit 1 on regression")
    add_run_opts(g)
    g.add_argument("--baseline", help="default: baselines/<suite>.json")
    g.add_argument("--report-dir", default="reports")
    g.add_argument("--use-cache", action="store_true",
                   help="reuse cached answers (off by default: a gate should see the model as it is now)")

    c = sub.add_parser("compare", help="compare two saved runs")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument("--suite", required=True, help="suite YAML (for thresholds)")
    c.add_argument("--report-dir", default="reports")

    a = sub.add_parser("accept", help="promote a run to the baseline")
    a.add_argument("run")
    a.add_argument("--baselines-dir", default="baselines")

    args = ap.parse_args(argv)
    try:
        return _dispatch(args)
    except AuthError as e:
        print(f"\nStopped: the API key was rejected or is missing.\n  {e}\n"
              "Check the key variable for this provider (see README). Nothing was saved.", file=sys.stderr)
        return 2
    except (ProviderError, ValueError, FileNotFoundError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 2


def _dispatch(args) -> int:

    if args.cmd == "run":
        suite = load_suite(args.suite, getattr(args, "system_file", None))
        print(f"Running {suite.name} ({len(suite.cases)} cases) on {args.model}")
        rec = _run(args, suite)
        path = _save_run(rec, Path(args.runs_dir))
        print("\n" + run_markdown(rec) + f"\n\nSaved {path}")
        return 0

    if args.cmd == "compare":
        suite = load_suite(args.suite)
        cmp = compare(RunRecord.load(args.baseline), RunRecord.load(args.candidate), suite.thresholds)
        _write_reports(cmp, Path(args.report_dir))
        return 0 if cmp.verdict == "PASS" else 1

    if args.cmd == "gate":
        suite = load_suite(args.suite, args.system_file)
        baseline_path = Path(args.baseline or f"baselines/{suite.name}.json")
        print(f"Gating {suite.name} ({len(suite.cases)} cases) on {args.model}")
        rec = _run(args, suite)
        path = _save_run(rec, Path(args.runs_dir))
        print(f"Saved {path}")
        if not baseline_path.exists():
            print(f"\nNo baseline at {baseline_path}. Review the run, then: evalpipe accept {path}")
            print(run_markdown(rec))
            return 0 if rec.summary["pass_rate"] >= suite.thresholds.min_pass_rate else 1
        cmp = compare(RunRecord.load(baseline_path), rec, suite.thresholds)
        _write_reports(cmp, Path(args.report_dir))
        return 0 if cmp.verdict == "PASS" else 1

    if args.cmd == "accept":
        rec = RunRecord.load(args.run)
        dest = Path(args.baselines_dir) / f"{rec.suite}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.run, dest)
        s = rec.summary
        print(f"Baseline for '{rec.suite}' is now {args.run} "
              f"({rec.model}, pass {s['pass_rate']:.0%}, score {s['mean_score']:.3f}). Commit {dest}.")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
