"""Render reports as text, Markdown or JSON."""
import json
from typing import List

from .rules import Report

TAG = {"error": "ERROR", "warn": "WARN ", "info": "INFO "}


def _si(n: float) -> str:
    for unit, div in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n:.0f} "


def _headline(r: Report) -> List[str]:
    s = r.summary
    lines = [
        f"Target: {r.target} ({r.precision})   Score: {r.score}/100   Verdict: {r.verdict.upper()}",
        f"Model: {_si(s['params'])}params | fp32 {s['size_fp32_mb']} MB -> {r.precision} {s['size_target_mb']} MB"
        f" | {_si(s['macs'])}MACs | {s['nodes']} nodes | opset {s['opset']}",
    ]
    if s["latency_lower_bound_ms"] is not None:
        lines.append(f"Latency: >= {s['latency_lower_bound_ms']} ms (compute-bound lower bound, not a benchmark)")
    return lines


def render_text(r: Report, max_nodes: int = 5) -> str:
    out = [f"EdgeFit report: {r.model}", *_headline(r), ""]
    if not r.findings:
        out.append("No issues found for this target.")
    else:
        out.append(f"Findings ({len(r.findings)}):")
    for x in r.findings:
        out.append(f" [{TAG[x.severity]}] {x.code} {x.title}")
        if x.detail:
            out.append(f"    {x.detail}")
        if x.nodes:
            more = f" (+{len(x.nodes) - max_nodes} more)" if len(x.nodes) > max_nodes else ""
            out.append(f"    at: {', '.join(x.nodes[:max_nodes])}{more}")
        if x.fix:
            out.append(f"    fix: {x.fix}")
    return "\n".join(out) + "\n"


def render_markdown(r: Report) -> str:
    out = [f"# EdgeFit report: `{r.model}`", ""]
    out += [f"- {l}" for l in _headline(r)]
    out += ["", "## Findings", ""]
    if not r.findings:
        out.append("No issues found for this target.")
    for x in r.findings:
        out.append(f"### {x.severity.upper()} · {x.code} · {x.title}")
        if x.detail:
            out.append(x.detail)
        if x.nodes:
            out.append("\nNodes: " + ", ".join(f"`{n}`" for n in x.nodes[:10]))
        if x.fix:
            out.append(f"\n**Fix:** {x.fix}")
        out.append("")
    return "\n".join(out)


def render_json(r: Report) -> str:
    return json.dumps(r.to_dict(), indent=2)


def render_compare(model: str, reports: List[Report]) -> str:
    rows = [("TARGET", "PREC", "SCORE", "VERDICT", "ERR", "WARN", "SIZE MB", "LATENCY>=ms")]
    for r in reports:
        lat = r.summary["latency_lower_bound_ms"]
        rows.append((r.target, r.precision, str(r.score), r.verdict,
                     str(sum(x.severity == "error" for x in r.findings)),
                     str(sum(x.severity == "warn" for x in r.findings)),
                     str(r.summary["size_target_mb"]), "-" if lat is None else str(lat)))
    w = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(row)) for row in rows]
    return f"EdgeFit comparison: {model}\n" + "\n".join(lines) + "\n"
