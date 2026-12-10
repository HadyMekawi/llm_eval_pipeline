from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Thresholds:
    min_pass_rate: float = 0.8
    max_score_drop: float = 0.02
    max_new_failures: int = 0
    max_latency_increase_pct: float = 50.0


@dataclass
class Case:
    id: str
    prompt: str
    scorers: list[dict[str, Any]]
    system: str | None = None
    reference: str | None = None
    tags: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)

    def file_hashes(self) -> list[str]:
        return [hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for f in self.files]

    def fingerprint(self) -> str:
        blob = json.dumps(
            {"p": self.prompt, "r": self.reference, "sc": self.scorers, "f": self.file_hashes()},
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


@dataclass
class Suite:
    name: str
    cases: list[Case]
    thresholds: Thresholds
    params: dict[str, Any]
    judge_model: str | None = None
    repeats: int = 1
    description: str = ""
    path: str = ""


def _render(template: Any, variables: dict[str, Any]) -> Any:
    if isinstance(template, list):
        return [_render(t, variables) for t in template]
    if isinstance(template, dict):
        return {k: _render(v, variables) for k, v in template.items()}
    if not isinstance(template, str):
        return template
    for k, v in variables.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def load_suite(path: str | Path, system_file: str | Path | None = None) -> Suite:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    default_system = raw.get("system")
    if system_file:
        default_system = Path(system_file).read_text(encoding="utf-8")
    elif raw.get("system_file"):
        options = raw["system_file"] if isinstance(raw["system_file"], list) else [raw["system_file"]]
        found = [path.parent / f for f in options if (path.parent / f).exists()]
        if not found:
            raise FileNotFoundError(f"none of these prompt files exist next to {path.name}: {options}")
        default_system = found[0].read_text(encoding="utf-8")
    default_scorers = raw.get("default_scorers", [])
    cases: list[Case] = []
    seen: set[str] = set()

    for c in raw["cases"]:
        variants = c.get("matrix") or [{}]
        for i, variables in enumerate(variants):
            cid = c["id"] if len(variants) == 1 else f"{c['id']}[{i}]"
            if cid in seen:
                raise ValueError(f"Duplicate case id: {cid}")
            seen.add(cid)
            cases.append(
                Case(
                    id=cid,
                    prompt=_render(c["prompt"], variables),
                    system=c.get("system", default_system),
                    reference=_render(c["reference"], variables) if c.get("reference") else None,
                    scorers=_render(c.get("scorers") or default_scorers, variables),
                    tags=c.get("tags", []),
                    files=[str((path.parent / f).resolve()) for f in _render(c.get("files", []), variables)],
                )
            )

    if not cases:
        raise ValueError(f"Suite {path} has no cases")

    return Suite(
        name=raw.get("name", path.stem),
        description=raw.get("description", ""),
        cases=cases,
        thresholds=Thresholds(**raw.get("thresholds", {})),
        params={"temperature": 0.0, "max_tokens": 512, **raw.get("params", {})},
        judge_model=raw.get("judge_model"),
        repeats=int(raw.get("repeats", 1)),
        path=str(path),
    )
