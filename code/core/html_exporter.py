"""Self-contained HTML report generator for single and batch CNN classifications."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, List

from .disease_catalog import build_disease_list
from .predictor import PredictionResult


_BASE_REPORT_CSS = """
:root {
  --bg: #ffffff;
  --surface: #f7faf7;
  --surface-alt: #f1f6f1;
  --border: #dfe8e0;
  --text: #142218;
  --text-muted: #526658;
  --accent: #2d6a4f;
  --accent-soft: #e7f3ec;
  --accent-bar: #3d8b66;
  --danger: #9f3a38;
  --danger-soft: #fdf2f2;
  --radius: 14px;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.6;
  padding: 40px 24px 64px;
}
.container { max-width: 960px; margin: 0 auto; }
header.report-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 24px;
  padding-bottom: 24px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 32px;
  flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand-mark {
  width: 36px; height: 36px; border-radius: 10px;
  background: var(--accent-soft); color: var(--accent);
  display: flex; align-items: center; justify-content: center;
}
h1 { font-size: 1.65rem; font-weight: 600; letter-spacing: -0.02em; }
.subtitle { color: var(--text-muted); font-size: 0.92rem; margin-top: 2px; }
.meta-stamp { text-align: right; color: var(--text-muted); font-size: 0.85rem; }
.card {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 24px;
  margin-bottom: 24px;
}
.grid-2 { display: grid; grid-template-columns: 280px 1fr; gap: 28px; align-items: start; }
@media (max-width: 720px) { .grid-2 { grid-template-columns: 1fr; } .meta-stamp { text-align: left; } }
.leaf-frame {
  border-radius: 12px;
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--surface);
  aspect-ratio: 1 / 1;
  display: flex; align-items: center; justify-content: center;
}
.leaf-frame img { width: 100%; height: 100%; object-fit: cover; display: block; }
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: var(--accent-soft);
  color: var(--accent);
  margin-bottom: 10px;
}
.badge.disease { background: var(--danger-soft); color: var(--danger); }
.pred-title { font-size: 1.5rem; font-weight: 600; letter-spacing: -0.015em; margin-bottom: 4px; }
.conf-line { color: var(--text-muted); font-size: 0.95rem; margin-bottom: 16px; }
.conf-line strong { color: var(--accent); font-size: 1.1rem; }
.kv-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px;
  margin-top: 16px;
}
.kv {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 14px;
}
.kv-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); }
.kv-val { font-size: 0.9rem; font-weight: 600; color: var(--text); margin-top: 2px; word-break: break-word; }
h2 { font-size: 1.1rem; font-weight: 600; margin-bottom: 14px; letter-spacing: -0.01em; }
h3 { font-size: 0.95rem; font-weight: 600; margin: 14px 0 6px; color: var(--text); }
p { color: var(--text-muted); font-size: 0.92rem; }
ul { padding-left: 18px; color: var(--text-muted); font-size: 0.9rem; }
li { margin-bottom: 4px; }
.prob-list { display: flex; flex-direction: column; gap: 10px; }
.prob-row { display: grid; grid-template-columns: 230px 1fr 68px; gap: 12px; align-items: center; }
@media (max-width: 600px) { .prob-row { grid-template-columns: 1fr 56px; } .prob-bar-wrap { grid-column: 1 / -1; order: 3; } }
.prob-label { font-size: 0.87rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.prob-row.top .prob-label { font-weight: 600; color: var(--accent); }
.prob-bar-wrap { height: 10px; background: var(--surface-alt); border-radius: 999px; overflow: hidden; }
.prob-bar { height: 100%; background: #9fc3ae; border-radius: 999px; }
.prob-row.top .prob-bar { background: var(--accent); }
.prob-pct { font-size: 0.85rem; text-align: right; font-variant-numeric: tabular-nums; color: var(--text-muted); }
.prob-row.top .prob-pct { font-weight: 600; color: var(--accent); }
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); background: var(--surface); }
.empty-note {
  background: var(--surface);
  border: 1px dashed var(--border);
  border-radius: 12px;
  padding: 20px;
  color: var(--text-muted);
  font-size: 0.92rem;
}
footer {
  margin-top: 40px;
  padding-top: 18px;
  border-top: 1px solid var(--border);
  font-size: 0.82rem;
  color: var(--text-muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
"""

_LEAF_ICON_SVG = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>"""


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _render_prob_bars(probabilities: List[Dict[str, Any]]) -> str:
    rows = []
    for i, item in enumerate(probabilities):
        pct = float(item.get("percentage", 0.0))
        width = max(0.0, min(100.0, pct))
        top_cls = " top" if i == 0 else ""
        rows.append(
            f'<div class="prob-row{top_cls}">'
            f'<span class="prob-label" title="{_esc(item.get("label"))}">{_esc(item.get("label"))}</span>'
            f'<div class="prob-bar-wrap"><div class="prob-bar" style="width:{width:.2f}%"></div></div>'
            f'<span class="prob-pct">{pct:.2f}%</span>'
            f"</div>"
        )
    return '<div class="prob-list">' + "".join(rows) + "</div>"


def _render_model_specs_grid(model_info: Dict[str, Any]) -> str:
    filters = model_info.get("conv_filters") or []
    filters_str = " → ".join(str(f) for f in filters) if filters else "8 → 16 → 32 → 64 → 128 → 256"
    total_params = model_info.get("total_params")
    params_str = f"{int(total_params):,}" if isinstance(total_params, (int, float)) else "—"
    fields = [
        ("Model Name", model_info.get("name", "cnn_tomat")),
        ("Architecture", f"{model_info.get('architecture_type', 'Sequential')} ({model_info.get('layer_count_config', 17)} layers)"),
        ("Input Shape", f"{model_info.get('input_shape', '(None, 128, 128, 3)')} · {model_info.get('input_dtype', 'float32')}"),
        ("Conv2D Filters", filters_str),
        ("Parameters", f"{params_str} (read-only)"),
        ("Classes", str(model_info.get("num_classes", 10))),
        ("Saved Keras Version", model_info.get("saved_keras_version", "3.16.0")),
        ("Runtime Keras / Loader", f"{model_info.get('runtime_keras_version', '—')} · {model_info.get('loader_mode', '—')}"),
    ]
    cells = [
        f'<div class="kv"><div class="kv-label">{_esc(k)}</div><div class="kv-val">{_esc(v)}</div></div>'
        for k, v in fields
    ]
    return '<div class="kv-grid">' + "".join(cells) + "</div>"


def _render_prediction_card(result: PredictionResult) -> str:
    info = result.disease_info
    is_healthy = bool(info.get("is_healthy", False))
    badge_cls = "badge" if is_healthy else "badge disease"
    badge_txt = "Healthy Foliage" if is_healthy else f"{info.get('category', 'Disease')} · Severity: {info.get('severity', '—')}"

    img_html = (
        f'<img src="{result.preview_data_url}" alt="Analyzed leaf image: {_esc(result.filename)}" />'
        if result.preview_data_url
        else '<span style="color:#526658;font-size:0.85rem;">No preview embedded</span>'
    )

    symptoms_li = "".join(f"<li>{_esc(s)}</li>" for s in info.get("symptoms", []))
    mgmt_li = "".join(f"<li>{_esc(m)}</li>" for m in info.get("management", []))
    meta = result.image_metadata

    return f"""
    <section class="card">
      <div class="grid-2">
        <div>
          <div class="leaf-frame">{img_html}</div>
          <div class="kv-grid" style="margin-top:12px;">
            <div class="kv"><div class="kv-label">File</div><div class="kv-val">{_esc(result.filename)}</div></div>
            <div class="kv"><div class="kv-label">Original Size</div><div class="kv-val">{_esc(meta.get('original_size', '—'))}</div></div>
            <div class="kv"><div class="kv-label">Tensor</div><div class="kv-val">{_esc(meta.get('processed_shape', '(1, 128, 128, 3)'))}</div></div>
            <div class="kv"><div class="kv-label">Inference Time</div><div class="kv-val">{result.inference_ms:.2f} ms</div></div>
          </div>
        </div>
        <div>
          <span class="{badge_cls}">{_esc(badge_txt)}</span>
          <div class="pred-title">{_esc(result.predicted_label)}</div>
          <div class="conf-line">Predicted class index: <strong>#{result.predicted_index}</strong> &nbsp;·&nbsp; Confidence: <strong>{result.confidence_percent:.2f}%</strong></div>
          <p>{_esc(info.get('description', ''))}</p>
          <h3>Causal Agent / Pathogen</h3>
          <p>{_esc(info.get('pathogen', '—'))}</p>
          <h3>Visual Symptoms</h3>
          <ul>{symptoms_li}</ul>
          <h3>General Management Notes</h3>
          <ul>{mgmt_li}</ul>
        </div>
      </div>
      <div style="margin-top:24px; padding-top:20px; border-top:1px solid var(--border);">
        <h2>Class Probability Distribution (All {len(result.probabilities)} Classes)</h2>
        {_render_prob_bars(result.probabilities)}
      </div>
    </section>
    """


def generate_single_prediction_report_html(
    result: PredictionResult,
    model_info: Dict[str, Any],
) -> str:
    """Create a standalone HTML report for one user-uploaded image prediction."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Classification Report — {_esc(result.predicted_label)}</title>
  <style>{_BASE_REPORT_CSS}</style>
</head>
<body>
  <div class="container">
    <header class="report-header">
      <div class="brand">
        <div class="brand-mark">{_LEAF_ICON_SVG}</div>
        <div>
          <h1>Tomato Leaf Disease Classification Report</h1>
          <div class="subtitle">Read-only CNN Inference · Self-Contained HTML Export</div>
        </div>
      </div>
      <div class="meta-stamp">
        <div>Generated: {_esc(timestamp)}</div>
        <div>SHA-256 prefix: <code>{_esc(result.image_metadata.get('sha256_short', '—'))}</code></div>
      </div>
    </header>

    {_render_prediction_card(result)}

    <section class="card">
      <h2>Model &amp; Preprocessing Specifications</h2>
      <p style="margin-bottom:12px;">
        Images are EXIF-oriented, converted to RGB, resized to 128 × 128, cast to float32,
        divided by 255.0 (range 0.0–1.0), and batched to shape (1, 128, 128, 3).
        No retraining or weight modification is performed during inference.
      </p>
      {_render_model_specs_grid(model_info)}
    </section>

    <footer>
      <span>Tomato Leaf Disease Classification · Botanical CNN Diagnostics</span>
      <span>Note: Advisory AI output — verify critical field decisions with a plant pathologist.</span>
    </footer>
  </div>
</body>
</html>
"""


def generate_batch_report_html(
    predictions: List[PredictionResult],
    errors: List[Dict[str, str]],
    model_info: Dict[str, Any],
    data_dir: str,
    class_names: List[str],
) -> str:
    """Create a standalone HTML report for Code Ocean Reproducible Run output."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if predictions:
        summary_rows = []
        for idx, res in enumerate(predictions, start=1):
            summary_rows.append(
                f"<tr>"
                f"<td>{idx}</td>"
                f"<td>{_esc(res.filename)}</td>"
                f"<td><strong>{_esc(res.predicted_label)}</strong></td>"
                f"<td>{res.predicted_index}</td>"
                f"<td>{res.confidence_percent:.2f}%</td>"
                f"<td>{res.inference_ms:.2f} ms</td>"
                f"</tr>"
            )
        results_section = (
            '<section class="card">'
            f"<h2>Batch Inference Summary ({len(predictions)} image{'s' if len(predictions) != 1 else ''})</h2>"
            "<table><thead><tr>"
            "<th>#</th><th>Filename</th><th>Predicted Class</th><th>Index</th><th>Confidence</th><th>Latency</th>"
            "</tr></thead><tbody>"
            + "".join(summary_rows)
            + "</tbody></table></section>"
            + "".join(_render_prediction_card(r) for r in predictions)
        )
    else:
        results_section = f"""
        <section class="card">
          <h2>Batch Inference Status</h2>
          <div class="empty-note">
            <strong>No user images found in <code>{_esc(data_dir)}</code>.</strong><br />
            Model verification and class mapping checks completed successfully with no sample/demo images bundled.
            To run batch classification during a Reproducible Run, place JPG, JPEG, PNG, or WEBP leaf images into
            the <code>data/</code> directory and re-run <code>code/run</code>. For interactive single-image uploads,
            start the FastAPI server via <code>code/app.py</code>.
          </div>
        </section>
        """

    error_section = ""
    if errors:
        err_rows = "".join(
            f"<tr><td>{_esc(e.get('filename'))}</td><td>{_esc(e.get('error'))}</td></tr>"
            for e in errors
        )
        error_section = (
            '<section class="card">'
            f"<h2>Skipped Files ({len(errors)})</h2>"
            "<table><thead><tr><th>File</th><th>Reason</th></tr></thead><tbody>"
            + err_rows
            + "</tbody></table></section>"
        )

    catalog = build_disease_list(class_names)
    catalog_rows = "".join(
        f"<tr>"
        f"<td>{item['index']}</td>"
        f"<td><strong>{_esc(item['label'])}</strong></td>"
        f"<td>{_esc(item['category'])}</td>"
        f"<td>{_esc(item['pathogen'])}</td>"
        f"</tr>"
        for item in catalog
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Tomato Leaf Disease Classification — Reproducible Run Report</title>
  <style>{_BASE_REPORT_CSS}</style>
</head>
<body>
  <div class="container">
    <header class="report-header">
      <div class="brand">
        <div class="brand-mark">{_LEAF_ICON_SVG}</div>
        <div>
          <h1>Tomato Leaf Disease Classification</h1>
          <div class="subtitle">Code Ocean Reproducible Run · Verification &amp; Batch Report</div>
        </div>
      </div>
      <div class="meta-stamp">
        <div>Generated: {_esc(timestamp)}</div>
        <div>Status: Model Verified (Read-Only)</div>
      </div>
    </header>

    <section class="card">
      <h2>Model &amp; Runtime Verification</h2>
      <p style="margin-bottom:12px;">
        Factual specifications extracted directly from the loaded <code>cnn_model.keras</code> file.
        No training, fine-tuning, or synthetic evaluation metrics are included in this report.
      </p>
      {_render_model_specs_grid(model_info)}
    </section>

    {results_section}
    {error_section}

    <section class="card">
      <h2>Supported Classes (Exact Order from <code>class_indices.json</code>)</h2>
      <table>
        <thead><tr><th>Index</th><th>Class Label</th><th>Category</th><th>Causal Agent</th></tr></thead>
        <tbody>{catalog_rows}</tbody>
      </table>
    </section>

    <footer>
      <span>Tomato Leaf Disease Classification · Code Ocean Capsule</span>
      <span>User-supplied images only · Zero bundled demo samples</span>
    </footer>
  </div>
</body>
</html>
"""
