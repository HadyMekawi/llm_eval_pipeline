from __future__ import annotations

import html
from .regression import Comparison
from .runner import RunRecord


def _fmt_summary_row(label: str, s: dict) -> str:
    return (f"| {label} | {s['pass_rate']:.0%} | {s['mean_score']:.3f} | {s['p50_latency_ms']:.0f} ms | "
            f"{s['errors']} | {', '.join(s['models_served'])} |")


def run_markdown(rec: RunRecord) -> str:
    s = rec.summary
    lines = [f"## Eval run: `{rec.suite}` on `{rec.model}`", "",
             "| | Pass rate | Mean score | p50 latency | Errors | Served by |", "|---|---|---|---|---|---|",
             _fmt_summary_row("run", s), "", "| Case | Score | Result | Notes |", "|---|---|---|---|"]
    for r in rec.results:
        notes = r.error or "; ".join(f"{x['name']}: {x['detail']}" for x in r.scores if not x["passed"])
        lines.append(f"| `{r.id}` | {r.score:.2f} | {'✅' if r.passed else '❌'} | {notes[:120]} |")
    return "\n".join(lines)


def comparison_markdown(c: Comparison) -> str:
    icon = "✅" if c.verdict == "PASS" else "❌"
    lines = [f"## {icon} Regression gate: {c.verdict}",
             f"`{c.baseline.model}` (baseline) → `{c.candidate.model}` (candidate), suite `{c.candidate.suite}`", "",
             "| | Pass rate | Mean score | p50 latency | Errors | Served by |", "|---|---|---|---|---|---|",
             _fmt_summary_row("baseline", c.baseline.summary), _fmt_summary_row("candidate", c.candidate.summary), "",
             f"**Mean per-case delta:** {c.mean_delta:+.3f} (95% CI {c.ci_low:+.3f} .. {c.ci_high:+.3f})", ""]
    if c.reasons:
        lines += ["### Why it failed"] + [f"- {r}" for r in c.reasons] + [""]
    if c.warnings:
        lines += ["### Warnings"] + [f"- {w}" for w in c.warnings] + [""]
    moved = [d for d in c.diffs if d.status != "same"]
    if moved:
        lines += ["### Cases that moved", "| Case | Baseline | Candidate | Δ | Status |", "|---|---|---|---|---|"]
        order = {"error": -1, "new_failure": 0, "worse": 1, "changed": 2, "removed": 3, "added": 4, "better": 5, "fixed": 6}
        for d in sorted(moved, key=lambda d: (order.get(d.status, 9), d.delta)):
            lines.append(f"| `{d.id}` | {d.base_score:.2f} | {d.cand_score:.2f} | {d.delta:+.2f} | {d.status} |")
    return "\n".join(lines)


_CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--line:#e7e5e4;--ok:#15803d;--bad:#b91c1c;--warn:#a16207}
@media(prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--line:#44403c;--ok:#4ade80;--bad:#f87171;--warn:#facc15}}
body{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:1100px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem;margin:0}.sub{color:var(--mut);margin:.25rem 0 1.5rem}
.verdict{display:inline-block;padding:.2rem .7rem;border-radius:6px;font-weight:700;color:#fff}
.PASS{background:var(--ok)}.FAIL{background:var(--bad)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.75rem;margin:1rem 0}
.kpi{border:1px solid var(--line);border-radius:8px;padding:.75rem}.kpi b{display:block;font-size:1.4rem}
.kpi span{color:var(--mut);font-size:.85rem}
table{width:100%;border-collapse:collapse;margin:1rem 0}th,td{text-align:left;padding:.45rem .5rem;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:.85rem}td.num{font-variant-numeric:tabular-nums}
.new_failure,.worse,.error{color:var(--bad)}.fixed,.better{color:var(--ok)}.changed{color:var(--warn)}
details pre{white-space:pre-wrap;background:rgba(127,127,127,.08);padding:.6rem;border-radius:6px;font-size:.85rem}
ul.r li{color:var(--bad)}
.tw{overflow-x:auto}td:nth-child(5){white-space:nowrap}ul.w li{color:var(--warn)}
"""


def comparison_html(c: Comparison) -> str:
    e = html.escape
    bs, cs = c.baseline.summary, c.candidate.summary
    cand = {r.id: r for r in c.candidate.results}
    base = {r.id: r for r in c.baseline.results}

    def kpi(label, b, a, fmt):
        return f"<div class=kpi><span>{label}</span><b>{fmt(a)}</b><span>baseline {fmt(b)}</span></div>"

    rows = []
    for d in sorted(c.diffs, key=lambda d: d.delta):
        r, b = cand.get(d.id), base.get(d.id)
        fails = "; ".join(f"{x['name']}: {x['detail']}" for x in (r.scores if r else []) if not x["passed"])
        rows.append(
            f"<tr><td><code>{e(d.id)}</code><details><summary>outputs</summary>"
            f"<b>baseline</b><pre>{e(b.output if b else '(none)')}</pre><b>candidate</b><pre>{e(r.output if r else '(none)')}</pre>"
            f"</details></td><td class=num>{d.base_score:.2f}</td><td class=num>{d.cand_score:.2f}</td>"
            f"<td class='num {d.status}'>{d.delta:+.2f}</td><td class={d.status}>{d.status.replace('_', ' ')}</td>"
            f"<td>{e((r.error if r and r.error else fails)[:200])}</td></tr>")

    return f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Eval: {e(c.candidate.suite)}</title>
<style>{_CSS}</style></head><body>
<h1>Regression gate <span class="verdict {c.verdict}">{c.verdict}</span></h1>
<p class=sub>Suite <b>{e(c.candidate.suite)}</b> · baseline <code>{e(c.baseline.model)}</code> ({e(c.baseline.started_at)})
→ candidate <code>{e(c.candidate.model)}</code> ({e(c.candidate.started_at)}, git {e(c.candidate.git_sha)})</p>
<div class=kpis>
{kpi("Pass rate", bs["pass_rate"], cs["pass_rate"], lambda v: f"{v:.0%}")}
{kpi("Mean score", bs["mean_score"], cs["mean_score"], lambda v: f"{v:.3f}")}
{kpi("p50 latency", bs["p50_latency_ms"], cs["p50_latency_ms"], lambda v: f"{v:.0f} ms")}
<div class=kpi><span>Mean Δ per case</span><b>{c.mean_delta:+.3f}</b><span>95% CI {c.ci_low:+.3f} .. {c.ci_high:+.3f}</span></div>
</div>
{"<h3>Why it failed</h3><ul class=r>" + "".join(f"<li>{e(x)}</li>" for x in c.reasons) + "</ul>" if c.reasons else ""}
{"<h3>Warnings</h3><ul class=w>" + "".join(f"<li>{e(x)}</li>" for x in c.warnings) + "</ul>" if c.warnings else ""}
<h3>Cases (worst first)</h3>
<div class=tw><table><thead><tr><th>Case</th><th>Base</th><th>Cand</th><th>Δ</th><th>Status</th><th>Failing checks</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></body></html>"""
