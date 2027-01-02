"""Standalone, privacy-minimized comparison reports."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .core import canonical_json
from .errors import InputError


def write_json(path: Path, value: dict[str, Any]) -> None:
    if path.is_symlink() or path.is_dir():
        raise InputError(f"output must be a regular file path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    if temp.is_symlink() or temp.is_dir():
        raise InputError(f"temporary output must be a regular file path: {temp}")
    temp.write_bytes(canonical_json(value) + b"\n")
    temp.replace(path)


def render_html(report: dict[str, Any]) -> str:
    first = report["first"]
    second = report["second"]
    metrics = (first["metrics"], second["metrics"])
    labels = (first["model"], second["model"])
    inference = first.get("inference") or {}
    inference_text = (
        f"Thinking: {inference.get('thinking_mode', 'unknown')} · "
        f"output cap: {inference.get('max_output_tokens', 'unknown')} tokens · "
        f"context: {inference.get('context_length', 'unknown')} tokens · "
        f"temperature: {inference.get('temperature', 'unknown')} · "
        f"seed: {inference.get('seed', 'unknown')}"
    )
    rows = []
    for title, key, fmt in (
        ("Accuracy", "accuracy", ".1%"),
        ("Answerable accuracy", "answerable_accuracy", ".1%"),
        ("Correct abstention rate", "correct_abstention_rate", ".1%"),
        ("Invalid response rate", "invalid_response_rate", ".1%"),
        ("Mean client time", "mean_client_elapsed_ms", ".0f"),
        ("Mean output tokens", "mean_output_tokens", ".1f"),
        ("Generated tokens per second", "generated_tokens_per_second", ".1f"),
    ):
        cells = []
        for metric in metrics:
            value = metric[key]
            shown = (
                "unknown"
                if value is None
                else format(value, fmt) + (" ms" if key == "mean_client_elapsed_ms" else "")
            )
            cells.append(f"<td>{html.escape(shown)}</td>")
        rows.append(f'<tr><th scope="row">{html.escape(title)}</th>{"".join(cells)}</tr>')
    paired_rows = []
    for label, key in (
        ("Overall accuracy", "accuracy_delta"),
        ("Answerable accuracy", "answerable_accuracy_delta"),
        ("Correct abstention rate", "correct_abstention_rate_delta"),
    ):
        delta = report[key]
        interval = delta["ci95"]
        estimate = delta["mean_delta_a_minus_b"]
        estimate_text = "not estimated" if estimate is None else f"{estimate:+.1%}"
        interval_text = (
            "not estimated" if interval is None else f"[{interval[0]:+.1%}, {interval[1]:+.1%}]"
        )
        paired_rows.append(
            f'<tr><th scope="row">{html.escape(label)}</th>'
            f"<td>{html.escape(estimate_text)}</td><td>{html.escape(interval_text)}</td>"
            f"<td>{delta['groups']}</td></tr>"
        )
    limits = "".join(f"<li>{html.escape(item)}</li>" for item in report["limits"])
    runtime_rows = []
    for label, summary in zip(labels, (first, second), strict=True):
        runtime = summary.get("runtime") or {}
        memory = summary.get("memory") or {}
        quantization = runtime.get("model_quantization") or "unknown"
        digest = runtime.get("model_digest") or "unavailable"
        vram = memory.get("loaded_model_vram_bytes")
        memory_text = "unknown" if not isinstance(vram, int) else f"{vram / (1024**3):.2f} GiB"
        runtime_rows.append(
            f'<tr><th scope="row">{html.escape(label)}</th>'
            f"<td>{html.escape(quantization)}</td><td><code>{html.escape(str(digest))}</code></td>"
            f"<td>{html.escape(memory_text)}</td></tr>"
        )
    slice_rows = []
    first_slices = first.get("slices", {})
    second_slices = second.get("slices", {})
    for key in sorted(set(first_slices) | set(second_slices)):
        one = first_slices.get(key, {})
        two = second_slices.get(key, {})
        one_value = one.get("answerable_accuracy")
        two_value = two.get("answerable_accuracy")
        one_text = "unknown" if one_value is None else f"{one_value:.1%}"
        two_text = "unknown" if two_value is None else f"{two_value:.1%}"
        count = one.get("case_count", two.get("case_count", 0))
        slice_rows.append(
            f'<tr><th scope="row">{html.escape(key)}</th><td>{count}</td>'
            f"<td>{html.escape(one_text)}</td><td>{html.escape(two_text)}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>LocalModelLens paired comparison</title>
<style>
:root {{ color-scheme: light; font: 16px/1.5 system-ui, sans-serif; color: #172033; background: #f4f6f8; }}
body {{ max-width: 900px; margin: 2rem auto; padding: 0 1rem; }}
header, section {{ background: white; border: 1px solid #d8dee8; border-radius: 14px; padding: 1.25rem; margin-bottom: 1rem; }}
h1 {{ margin: 0 0 .25rem; font-size: 1.6rem; }}
.subtle {{ color: #58677a; }} table {{ width: 100%; border-collapse: collapse; }}
th, td {{ text-align: left; padding: .7rem .5rem; border-bottom: 1px solid #e1e6ed; }}
thead th {{ color: #46556a; font-size: .9rem; }} code {{ overflow-wrap: anywhere; }}
@media(max-width:620px) {{ body {{ margin: 1rem auto; }} section, header {{ padding: .9rem; }} th, td {{ padding: .55rem .25rem; }} }}
</style>
<body>
<header><h1>Local model comparison</h1><div class="subtle">Synthetic graph-path task · {html.escape(report["split"])} split · {report["accuracy_delta"]["groups"]} paired source groups</div></header>
<section><h2>Models</h2><p><strong>A:</strong> {html.escape(labels[0])}</p><p><strong>B:</strong> {html.escape(labels[1])}</p><p class="subtle">{html.escape(inference_text)}</p><p class="subtle">Dataset SHA-256: <code>{html.escape(report["dataset_sha256"])}</code></p></section>
<section><h2>Results</h2><div style="overflow-x:auto"><table><thead><tr><th scope="col">Measure</th><th scope="col">Model A</th><th scope="col">Model B</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div><h3>Paired difference: Model A − Model B</h3><div style="overflow-x:auto"><table><thead><tr><th scope="col">Measure</th><th scope="col">Mean difference</th><th scope="col">95% group-bootstrap interval</th><th scope="col">Groups</th></tr></thead><tbody>{"".join(paired_rows)}</tbody></table></div><p class="subtle">Each interval resamples whole source groups. It is not a per-question interval. A positive difference favors Model A.</p></section>
<section><h2>Answerable accuracy by difficulty</h2><p class="subtle">Each slice varies chain depth and connected dead-end branches. Small per-slice samples are descriptive.</p><div style="overflow-x:auto"><table><thead><tr><th scope="col">Slice</th><th scope="col">Cases per run</th><th scope="col">Model A</th><th scope="col">Model B</th></tr></thead><tbody>{"".join(slice_rows)}</tbody></table></div></section>
<section><h2>Runtime identity</h2><div style="overflow-x:auto"><table><thead><tr><th scope="col">Model</th><th scope="col">Quantization</th><th scope="col">Digest</th><th scope="col">Reported loaded VRAM</th></tr></thead><tbody>{"".join(runtime_rows)}</tbody></table></div><p class="subtle">A missing value means Ollama did not report it. A model file size is not a measurement of peak system memory.</p></section>
<section><h2>Limits</h2><ul>{limits}</ul></section>
<footer class="subtle">Generated locally. No raw model responses are included.</footer>
</body></html>"""
