from __future__ import annotations

import json
import re
from dataclasses import dataclass
from collections.abc import Awaitable, Callable
from typing import Any

from .config import Case
from .providers import Provider


@dataclass
class Score:
    name: str
    value: float
    passed: bool
    detail: str = ""


ScorerFn = Callable[[Case, str, dict, "ScoreContext"], Awaitable[tuple[float, str]]]
REGISTRY: dict[str, tuple[ScorerFn, float]] = {}


@dataclass
class ScoreContext:
    judge: Provider | None = None
    latency_ms: float = 0.0


def scorer(name: str, default_threshold: float = 1.0):
    def wrap(fn: ScorerFn):
        REGISTRY[name] = (fn, default_threshold)
        return fn
    return wrap


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _values(cfg: dict) -> list[str]:
    v = cfg.get("value", cfg.get("values", []))
    return [str(x) for x in (v if isinstance(v, list) else [v])]


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


@scorer("exact")
async def exact(case, out, cfg, ctx):
    target = cfg.get("value", case.reference or "")
    ok = _norm(out) == _norm(str(target))
    return float(ok), "" if ok else f"expected {target!r}"


@scorer("contains")
async def contains(case, out, cfg, ctx):
    vals = _values(cfg)
    hits = [v for v in vals if _norm(v) in _norm(out)]
    if cfg.get("mode", "all") == "any":
        return float(bool(hits)), f"matched {hits}" if hits else f"none of {vals}"
    missing = [v for v in vals if v not in hits]
    return len(hits) / len(vals), f"missing {missing}" if missing else ""


@scorer("not_contains")
async def not_contains(case, out, cfg, ctx):
    found = [v for v in _values(cfg) if _norm(v) in _norm(out)]
    return float(not found), f"found forbidden {found}" if found else ""


@scorer("regex")
async def regex(case, out, cfg, ctx):
    ok = re.search(cfg["pattern"], out, re.I | re.S) is not None
    return float(ok), "" if ok else f"no match for /{cfg['pattern']}/"


@scorer("json_schema")
async def json_schema(case, out, cfg, ctx):
    try:
        obj = json.loads(_strip_fences(out))
    except json.JSONDecodeError as e:
        return 0.0, f"invalid JSON: {e.msg}"
    schema = cfg.get("schema", {})
    types = {"string": str, "number": (int, float), "integer": int, "boolean": bool,
             "array": list, "object": dict}
    problems = []
    for key in schema.get("required", []):
        if key not in obj:
            problems.append(f"missing '{key}'")
    for key, spec in schema.get("properties", {}).items():
        if key not in obj:
            continue
        t = spec.get("type")
        if t and not isinstance(obj[key], types[t]):
            problems.append(f"'{key}' should be {t}")
        if "enum" in spec and obj[key] not in spec["enum"]:
            problems.append(f"'{key}'={obj[key]!r} not in {spec['enum']}")
    checks = len(schema.get("required", [])) + len(schema.get("properties", {})) or 1
    return max(0.0, 1 - len(problems) / checks), "; ".join(problems)


def _resolve(obj: Any, path: str) -> list:
    items = [obj]
    for seg in path.split("."):
        wild = seg.endswith("[*]")
        key = seg[:-3] if wild else seg
        nxt = []
        for it in items:
            if key:
                if not isinstance(it, dict) or key not in it:
                    continue
                it = it[key]
            if wild:
                nxt.extend(it if isinstance(it, list) else [])
            else:
                nxt.append(it)
        items = nxt
    return items


def _cond(value: Any, want: Any) -> bool:
    if isinstance(want, list):
        return value in want
    if isinstance(want, str) and not isinstance(value, bool):
        return re.search(want, "" if value is None else str(value), re.I | re.S) is not None
    return value == want


@scorer("json_path")
async def json_path(case, out, cfg, ctx):
    try:
        obj = json.loads(_strip_fences(out).strip())
    except json.JSONDecodeError as e:
        return 0.0, f"invalid JSON: {e.msg}"
    found = _resolve(obj, cfg["path"])
    path = cfg["path"]
    if "equals" in cfg:
        ok = any(v == cfg["equals"] for v in found)
        return float(ok), "" if ok else f"{path} = {found[:5]!r}, expected {cfg['equals']!r}"
    if "none_equals" in cfg:
        ok = all(v != cfg["none_equals"] for v in found)
        return float(ok), "" if ok else f"{path} contains {cfg['none_equals']!r}"
    if "matches" in cfg:
        ok = any(_cond(v, cfg["matches"]) for v in found)
        return float(ok), "" if ok else f"{path} = {[str(v)[:60] for v in found[:4]]}, no match for /{cfg['matches']}/"
    if "where" in cfg:
        ok = any(isinstance(v, dict) and all(_cond(v.get(k), w) for k, w in cfg["where"].items()) for v in found)
        return float(ok), "" if ok else f"no item in {path} where {cfg['where']}"
    if cfg.get("exists") is not None:
        ok = bool(found) == bool(cfg["exists"])
        return float(ok), "" if ok else f"{path} {'missing' if cfg['exists'] else 'present'}"
    raise ValueError("json_path needs one of: equals, none_equals, matches, where, exists")


@scorer("max_words")
async def max_words(case, out, cfg, ctx):
    n = len(out.split())
    return float(n <= cfg["value"]), f"{n} words" if n > cfg["value"] else ""


@scorer("similarity", default_threshold=0.6)
async def similarity(case, out, cfg, ctx):
    ref = cfg.get("reference", case.reference)
    if not ref:
        return 0.0, "no reference"
    def tok(s):
        return re.findall(r"[a-z0-9]+", s.lower())
    p, r = tok(out), tok(ref)
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if not common:
        return 0.0, "no overlap"
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec), ""


@scorer("max_latency_ms")
async def max_latency(case, out, cfg, ctx):
    ok = ctx.latency_ms <= cfg["value"]
    return float(ok), "" if ok else f"{ctx.latency_ms:.0f}ms"


JUDGE_TEMPLATE = """[JUDGE] You are grading an AI assistant's answer. Be strict and consistent.

QUESTION:
{question}

RUBRIC:
{rubric}
REQUIRED:{required}

{reference_block}RESPONSE:
{response}

Score 1-5 (5 = fully meets rubric, 1 = fails it). Reply with JSON only:
{{"score": <1-5>, "reason": "<one sentence>"}}"""


@scorer("llm_judge", default_threshold=0.75)
async def llm_judge(case, out, cfg, ctx):
    if ctx.judge is None:
        raise ValueError("llm_judge scorer needs judge_model in the suite or --judge")
    prompt = JUDGE_TEMPLATE.format(
        question=case.prompt, rubric=cfg["rubric"], response=out,
        required=",".join(cfg.get("must_cover", [])),
        reference_block=f"REFERENCE ANSWER:\n{case.reference}\n\n" if case.reference else "",
    )
    comp = await ctx.judge.complete(prompt, None, {"temperature": 0, "max_tokens": 200}, case.id)
    m = re.search(r"\{.*\}", comp.text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        raw = float(data["score"])
    except (ValueError, KeyError, TypeError):
        return 0.0, f"unparseable judge output: {comp.text[:80]!r}"
    return (min(max(raw, 1), 5) - 1) / 4, data.get("reason", "")


async def run_scorers(case: Case, output: str, ctx: ScoreContext) -> list[Score]:
    results = []
    for cfg in case.scorers:
        kind = cfg["type"]
        if kind not in REGISTRY:
            raise ValueError(f"Unknown scorer {kind!r} in case {case.id}. Known: {sorted(REGISTRY)}")
        fn, default_thr = REGISTRY[kind]
        thr = float(cfg.get("threshold", default_thr))
        try:
            value, detail = await fn(case, output, cfg, ctx)
        except Exception as e:
            value, detail = 0.0, f"scorer error: {e}"
        results.append(Score(cfg.get("name", kind), round(value, 4), value >= thr, detail))
    return results
