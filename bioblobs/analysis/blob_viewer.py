"""
Blob visualization helpers for post-hoc interpretability exports.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


_BLOB_COLORS = [
    "#d1495b",
    "#edae49",
    "#00798c",
    "#30638e",
    "#003d5b",
    "#7f5539",
    "#588157",
    "#9c6644",
]


def load_protein_export(protein_json_path: str) -> Dict[str, Any]:
    """Load a single exported protein JSON file."""
    with open(protein_json_path, "r") as handle:
        return json.load(handle)


def _validate_top_k_blobs(top_k_blobs: Optional[int]) -> Optional[int]:
    if top_k_blobs is None:
        return None
    if top_k_blobs <= 0:
        raise ValueError("top_k_blobs must be positive when provided")
    return top_k_blobs


def _selected_blobs(protein_data: Dict[str, Any], top_k_blobs: Optional[int]) -> List[Dict[str, Any]]:
    top_k_blobs = _validate_top_k_blobs(top_k_blobs)
    blobs = sorted(protein_data.get("blobs", []), key=lambda blob: blob["rank"])
    if top_k_blobs is None:
        return blobs
    return blobs[: min(top_k_blobs, len(blobs))]


def render_blob_summary_html(
    protein_json_path: str,
    top_k_blobs: Optional[int] = 5,
    show_prediction_panel: bool = True,
    show_blob_scores: bool = True,
) -> str:
    """Render the textual summary panel for one exported protein."""
    protein_data = load_protein_export(protein_json_path)
    prediction = protein_data["prediction"]
    selected_blobs = _selected_blobs(protein_data, top_k_blobs)

    sections = []
    if show_prediction_panel:
        sections.append(
            f"""
            <div class="panel">
              <h2>{html.escape(protein_data['protein_id'])}</h2>
              <p><strong>Split:</strong> {html.escape(str(protein_data['split']))}</p>
              <p><strong>Predicted:</strong> {html.escape(str(prediction['pred_label_text']))}
                 ({prediction['confidence']:.4f})</p>
              <p><strong>True:</strong> {html.escape(str(prediction['true_label_text']))}</p>
            </div>
            """
        )

    if show_blob_scores:
        rows = []
        for blob in selected_blobs:
            rows.append(
                "<tr>"
                f"<td>{blob['rank']}</td>"
                f"<td>{blob['blob_index']}</td>"
                f"<td>{blob['attention']:.4f}</td>"
                f"<td>{blob['size']}</td>"
                "</tr>"
            )
        sections.append(
            """
            <div class="panel">
              <h3>Selected Blobs</h3>
              <table>
                <thead>
                  <tr><th>Rank</th><th>Blob</th><th>Attention</th><th>Size</th></tr>
                </thead>
                <tbody>
            """
            + "".join(rows)
            + """
                </tbody>
              </table>
            </div>
            """
        )

    return "".join(sections)


def render_blob_view(
    protein_json_path: str,
    top_k_blobs: Optional[int] = 5,
    show_prediction_panel: bool = True,
    show_blob_scores: bool = True,
    width: int = 900,
    height: int = 600,
):
    """
    Render a live py3Dmol view for one exported protein.
    """
    try:
        import py3Dmol
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise ImportError(
            "py3Dmol is required for render_blob_view(). Install py3Dmol to use the notebook renderer."
        ) from exc

    protein_data = load_protein_export(protein_json_path)
    selected_blobs = _selected_blobs(protein_data, top_k_blobs)
    pdb_text = Path(protein_data["pdb_path"]).read_text()

    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")
    view.setBackgroundColor("white")
    view.setStyle({}, {"cartoon": {"color": "lightgray"}})

    all_selected_residues = []
    for idx, blob in enumerate(selected_blobs):
        residues = blob["residue_numbers"]
        all_selected_residues.extend(residues)
        color = _BLOB_COLORS[idx % len(_BLOB_COLORS)]
        view.setStyle(
            {"resi": residues},
            {
                "cartoon": {"color": color},
                "stick": {"radius": 0.25, "color": color},
            },
        )

    if all_selected_residues:
        view.zoomTo({"resi": all_selected_residues})
    else:
        view.zoomTo()

    # Expose the textual summary for notebook consumers.
    view.blob_summary_html = render_blob_summary_html(
        protein_json_path,
        top_k_blobs=top_k_blobs,
        show_prediction_panel=show_prediction_panel,
        show_blob_scores=show_blob_scores,
    )
    return view


def render_blob_html(
    protein_json_path: str,
    output_html: Optional[str] = None,
    top_k_blobs: Optional[int] = 5,
    show_prediction_panel: bool = True,
    show_blob_scores: bool = True,
    width: int = 900,
    height: int = 600,
) -> str:
    """
    Render a standalone HTML document for one exported protein.
    """
    protein_data = load_protein_export(protein_json_path)
    selected_blobs = _selected_blobs(protein_data, top_k_blobs)
    pdb_text = Path(protein_data["pdb_path"]).read_text()
    viewer_id = f"blob_viewer_{protein_data['protein_id']}"

    selection_payload = []
    selected_residue_numbers = []
    for idx, blob in enumerate(selected_blobs):
        color = _BLOB_COLORS[idx % len(_BLOB_COLORS)]
        selection_payload.append(
            {
                "blob_index": blob["blob_index"],
                "rank": blob["rank"],
                "attention": blob["attention"],
                "residue_numbers": blob["residue_numbers"],
                "color": color,
            }
        )
        selected_residue_numbers.extend(blob["residue_numbers"])

    summary_html = render_blob_summary_html(
        protein_json_path,
        top_k_blobs=top_k_blobs,
        show_prediction_panel=show_prediction_panel,
        show_blob_scores=show_blob_scores,
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(protein_data['protein_id'])} Blob View</title>
  <script src="https://cdn.jsdelivr.net/npm/3dmol@2.5.3/build/3Dmol-min.js"></script>
  <style>
    body {{
      margin: 0;
      font-family: "Helvetica Neue", Arial, sans-serif;
      background: #f5f3ef;
      color: #1f2933;
    }}
    .page {{
      display: grid;
      grid-template-columns: minmax(280px, 320px) 1fr;
      gap: 18px;
      padding: 18px;
      align-items: start;
    }}
    .panel {{
      background: white;
      border: 1px solid #d9d4ca;
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 12px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.06);
    }}
    h2, h3 {{
      margin: 0 0 10px 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      border-bottom: 1px solid #ece7de;
      text-align: left;
      padding: 6px 4px;
    }}
    #{viewer_id} {{
      width: {int(width)}px;
      height: {int(height)}px;
      background: white;
      border-radius: 14px;
      border: 1px solid #d9d4ca;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.06);
    }}
  </style>
</head>
<body>
  <div class="page">
    <div>{summary_html}</div>
    <div id="{viewer_id}"></div>
  </div>
  <script>
    const pdbText = {json.dumps(pdb_text)};
    const selections = {json.dumps(selection_payload)};
    const zoomResidues = {json.dumps(selected_residue_numbers)};
    const viewer = $3Dmol.createViewer(document.getElementById("{viewer_id}"), {{
      backgroundColor: "white"
    }});
    viewer.addModel(pdbText, "pdb");
    viewer.setStyle({{}}, {{cartoon: {{color: "lightgray"}}}});
    selections.forEach((blob) => {{
      viewer.setStyle(
        {{resi: blob.residue_numbers}},
        {{
          cartoon: {{color: blob.color}},
          stick: {{radius: 0.25, color: blob.color}},
        }}
      );
    }});
    if (zoomResidues.length > 0) {{
      viewer.zoomTo({{resi: zoomResidues}});
    }} else {{
      viewer.zoomTo();
    }}
    viewer.render();
  </script>
</body>
</html>
"""

    if output_html is not None:
        output_path = Path(output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html_doc)

    return html_doc
