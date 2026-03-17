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


def render_interpretability_browser_html(
    manifest_url: str = "./manifest.json",
    default_top_k_blobs: int = 5,
) -> str:
    """Render the standalone EC ProteinShake interpretability browser shell."""
    if default_top_k_blobs <= 0:
        raise ValueError("default_top_k_blobs must be positive")

    viewer_colors = json.dumps(_BLOB_COLORS)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EC ProteinShake Interpretability Browser</title>
  <script src="https://cdn.jsdelivr.net/npm/3dmol@2.5.3/build/3Dmol-min.js"></script>
  <style>
    :root {{
      --sand: #f3efe6;
      --paper: #fffdf8;
      --ink: #17313b;
      --muted: #5e6d73;
      --line: #d8d1c2;
      --accent: #2f6c7c;
      --accent-soft: #d7e8ed;
      --warm: #b95c50;
      --shadow: 0 16px 36px rgba(17, 31, 38, 0.10);
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      margin: 0;
      font-family: "Helvetica Neue", Arial, sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(191, 216, 224, 0.55), transparent 32%),
        linear-gradient(180deg, #f7f2e9 0%, var(--sand) 56%, #ede8dd 100%);
    }}
    .shell {{
      min-height: 100vh;
      padding: 24px;
    }}
    .hero {{
      display: flex;
      justify-content: space-between;
      gap: 20px;
      align-items: end;
      margin-bottom: 20px;
    }}
    .hero h1 {{
      margin: 0;
      font-size: clamp(28px, 4vw, 42px);
      line-height: 0.95;
      letter-spacing: -0.04em;
    }}
    .hero p {{
      margin: 10px 0 0;
      color: var(--muted);
      max-width: 720px;
    }}
    .controls {{
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 14px 16px;
      border: 1px solid rgba(216, 209, 194, 0.85);
      border-radius: 16px;
      background: rgba(255, 253, 248, 0.88);
      box-shadow: var(--shadow);
    }}
    .controls label {{
      font-size: 13px;
      color: var(--muted);
    }}
    select, button {{
      font: inherit;
    }}
    select {{
      margin-left: 8px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: white;
      color: var(--ink);
    }}
    button {{
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: white;
      color: var(--ink);
      cursor: pointer;
    }}
    button:hover {{
      border-color: var(--accent);
      color: var(--accent);
    }}
    .layout {{
      display: grid;
      grid-template-columns: minmax(280px, 340px) 1fr;
      gap: 20px;
      align-items: start;
    }}
    .panel {{
      background: rgba(255, 253, 248, 0.93);
      border: 1px solid rgba(216, 209, 194, 0.92);
      border-radius: 18px;
      box-shadow: var(--shadow);
    }}
    .library {{
      overflow: hidden;
      position: sticky;
      top: 24px;
    }}
    .panel-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 16px 18px 12px;
      border-bottom: 1px solid rgba(216, 209, 194, 0.75);
    }}
    .panel-head h2,
    .panel-head h3 {{
      margin: 0;
      font-size: 16px;
      letter-spacing: -0.02em;
    }}
    .panel-head span {{
      color: var(--muted);
      font-size: 13px;
    }}
    .protein-list {{
      max-height: calc(100vh - 180px);
      overflow: auto;
      padding: 8px 10px 12px;
    }}
    .protein-row {{
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      width: 100%;
      text-align: left;
      padding: 14px 12px;
      margin: 8px 0;
      border-radius: 14px;
      border: 1px solid transparent;
      background: transparent;
    }}
    .protein-row strong {{
      display: block;
      font-size: 14px;
      margin-bottom: 4px;
    }}
    .protein-row span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }}
    .protein-row .confidence {{
      justify-self: end;
      align-self: start;
      padding: 6px 8px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 12px;
      font-weight: 700;
    }}
    .protein-row.is-active {{
      background: linear-gradient(135deg, rgba(47, 108, 124, 0.14), rgba(215, 232, 237, 0.68));
      border-color: rgba(47, 108, 124, 0.32);
    }}
    .workspace {{
      display: grid;
      gap: 20px;
    }}
    .metadata {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      padding: 18px;
    }}
    .meta-card {{
      padding: 16px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid rgba(216, 209, 194, 0.82);
    }}
    .meta-label {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 8px;
    }}
    .meta-value {{
      display: block;
      font-size: 18px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .viewer-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(320px, 420px);
      gap: 20px;
    }}
    .viewer-card {{
      padding: 16px;
    }}
    .viewer-stage {{
      position: relative;
      overflow: hidden;
      display: block;
      width: 100%;
      height: 660px;
      border-radius: 16px;
      border: 1px solid rgba(216, 209, 194, 0.82);
      background: white;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.6);
    }}
    .viewer-empty {{
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--muted);
      font-size: 15px;
    }}
    .sidebar {{
      display: grid;
      gap: 20px;
    }}
    .blob-card {{
      padding: 0 0 12px;
      overflow: hidden;
    }}
    .blob-table-wrap {{
      padding: 0 14px 12px;
      max-height: 620px;
      overflow: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 8px;
      border-bottom: 1px solid rgba(216, 209, 194, 0.72);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      position: sticky;
      top: 0;
      background: rgba(255, 253, 248, 0.98);
    }}
    .blob-row {{
      cursor: pointer;
    }}
    .blob-row.is-active {{
      background: rgba(47, 108, 124, 0.10);
    }}
    .helper {{
      padding: 0 18px 16px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }}
    .empty-state {{
      padding: 28px 20px;
      color: var(--muted);
      text-align: center;
    }}
    @media (max-width: 1180px) {{
      .layout,
      .viewer-grid,
      .metadata {{
        grid-template-columns: 1fr;
      }}
      .library {{
        position: static;
      }}
      .viewer-stage {{
        height: 520px;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <header class="hero">
      <div>
        <h1>EC ProteinShake Interpretability Browser</h1>
        <p>
          Browse deterministic train and validation samples, inspect 3D structures,
          and review blob attention with one active viewer.
        </p>
      </div>
      <div class="controls">
        <label for="split-select">Split
          <select id="split-select">
            <option value="train">Train</option>
            <option value="val">Validation</option>
          </select>
        </label>
        <button id="reset-blobs" type="button">Show top {int(default_top_k_blobs)}</button>
      </div>
    </header>

    <div class="layout">
      <aside class="panel library">
        <div class="panel-head">
          <div>
            <h2>Sampled Structures</h2>
            <span id="split-summary">Loading samples...</span>
          </div>
        </div>
        <div id="protein-list" class="protein-list"></div>
      </aside>

      <section class="workspace">
        <div class="panel metadata">
          <div class="meta-card">
            <span class="meta-label">PDB ID</span>
            <strong id="meta-protein-id" class="meta-value">Select a structure</strong>
          </div>
          <div class="meta-card">
            <span class="meta-label">Original Label</span>
            <strong id="meta-true-label" class="meta-value">-</strong>
          </div>
          <div class="meta-card">
            <span class="meta-label">Predicted Label</span>
            <strong id="meta-pred-label" class="meta-value">-</strong>
          </div>
        </div>

        <div class="viewer-grid">
          <div class="panel viewer-card">
            <div id="viewer-stage" class="viewer-stage viewer-empty">Select a sampled structure to load the 3D view.</div>
          </div>

          <div class="sidebar">
            <div class="panel blob-card">
              <div class="panel-head">
                <div>
                  <h3>Blob Importance</h3>
                  <span>Click a blob row to isolate it in the viewer.</span>
                </div>
              </div>
              <div class="helper">
                Default coloring highlights the top {int(default_top_k_blobs)} blobs by attention.
              </div>
              <div class="blob-table-wrap">
                <table id="blob-table">
                  <thead>
                    <tr>
                      <th>Rank</th>
                      <th>Blob</th>
                      <th>Attention</th>
                      <th>Size</th>
                    </tr>
                  </thead>
                  <tbody id="blob-table-body">
                    <tr><td colspan="4" class="empty-state">Select a structure to inspect its blobs.</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>

  <script>
    const MANIFEST_URL = {json.dumps(manifest_url)};
    const DEFAULT_TOP_K_BLOBS = {int(default_top_k_blobs)};
    const VIEWER_COLORS = {viewer_colors};

    let manifest = null;
    let viewer = null;
    let currentEntry = null;
    let currentPdbText = null;
    let activeSplit = "train";
    let activeBlobIndex = null;

    const splitSelect = document.getElementById("split-select");
    const proteinList = document.getElementById("protein-list");
    const splitSummary = document.getElementById("split-summary");
    const proteinIdNode = document.getElementById("meta-protein-id");
    const trueLabelNode = document.getElementById("meta-true-label");
    const predLabelNode = document.getElementById("meta-pred-label");
    const blobTableBody = document.getElementById("blob-table-body");
    const resetBlobsButton = document.getElementById("reset-blobs");
    const viewerStage = document.getElementById("viewer-stage");

    function labelText(label) {{
      if (!label) {{
        return "-";
      }}
      return `${{label.text}} (${{label.index}})`;
    }}

    function clearViewerState(message) {{
      currentEntry = null;
      currentPdbText = null;
      activeBlobIndex = null;
      proteinIdNode.textContent = "Select a structure";
      trueLabelNode.textContent = "-";
      predLabelNode.textContent = "-";
      blobTableBody.innerHTML = `<tr><td colspan="4" class="empty-state">${{message}}</td></tr>`;
      if (viewer) {{
        viewer.clear();
        viewer.render();
      }}
      viewerStage.classList.add("viewer-empty");
      viewerStage.textContent = message;
    }}

    function ensureViewer() {{
      if (!viewer) {{
        viewerStage.textContent = "";
        viewerStage.classList.remove("viewer-empty");
        viewer = $3Dmol.createViewer(viewerStage, {{ backgroundColor: "white" }});
        viewer.resize();
      }}
    }}

    function colorBlob(blob, paletteIndex) {{
      const color = VIEWER_COLORS[paletteIndex % VIEWER_COLORS.length];
      if (!blob.residue_numbers || blob.residue_numbers.length === 0) {{
        return;
      }}
      viewer.setStyle(
        {{ resi: blob.residue_numbers }},
        {{
          cartoon: {{ color }},
          stick: {{ radius: 0.25, color }},
        }}
      );
    }}

    function applyViewerStyles() {{
      ensureViewer();
      viewer.clear();
      viewer.addModel(currentPdbText, "pdb");
      viewer.setStyle({{}}, {{ cartoon: {{ color: "lightgray" }} }});

      let selected = [];
      if (currentEntry) {{
        if (activeBlobIndex !== null) {{
          selected = currentEntry.blobs.filter((blob) => blob.blob_index === activeBlobIndex);
        }} else {{
          selected = [...currentEntry.blobs]
            .sort((a, b) => a.rank - b.rank)
            .slice(0, DEFAULT_TOP_K_BLOBS);
        }}
      }}

      const zoomResidues = [];
      selected.forEach((blob, index) => {{
        colorBlob(blob, index);
        if (blob.residue_numbers) {{
          zoomResidues.push(...blob.residue_numbers);
        }}
      }});

      if (zoomResidues.length > 0) {{
        viewer.zoomTo({{ resi: zoomResidues }});
      }} else {{
        viewer.zoomTo();
      }}
      viewer.resize();
      viewer.render();
    }}

    function renderBlobTable() {{
      if (!currentEntry) {{
        return;
      }}
      if (!currentEntry.blobs.length) {{
        blobTableBody.innerHTML = '<tr><td colspan="4" class="empty-state">No blobs available for this protein.</td></tr>';
        return;
      }}

      blobTableBody.innerHTML = "";
      const sortedBlobs = [...currentEntry.blobs].sort((a, b) => a.rank - b.rank);
      sortedBlobs.forEach((blob) => {{
        const row = document.createElement("tr");
        row.className = "blob-row";
        if (blob.blob_index === activeBlobIndex) {{
          row.classList.add("is-active");
        }}
        row.innerHTML = `
          <td>${{blob.rank}}</td>
          <td>${{blob.blob_index}}</td>
          <td>${{blob.attention.toFixed(4)}}</td>
          <td>${{blob.size}}</td>
        `;
        row.addEventListener("click", () => {{
          activeBlobIndex = blob.blob_index;
          renderBlobTable();
          applyViewerStyles();
        }});
        blobTableBody.appendChild(row);
      }});
    }}

    async function loadProtein(entry) {{
      currentEntry = entry;
      activeBlobIndex = null;
      proteinIdNode.textContent = entry.protein_id;
      trueLabelNode.textContent = labelText(entry.true_label);
      predLabelNode.textContent = labelText(entry.predicted_label);

      const response = await fetch(entry.pdb_url);
      if (!response.ok) {{
        throw new Error(`Failed to load PDB asset: ${{entry.pdb_url}}`);
      }}
      currentPdbText = await response.text();
      renderBlobTable();
      applyViewerStyles();
      renderProteinList();
    }}

    function renderProteinList() {{
      const entries = manifest.splits[activeSplit] || [];
      splitSummary.textContent = `${{entries.length}} sampled structure${{entries.length === 1 ? "" : "s"}}`;
      proteinList.innerHTML = "";

      if (!entries.length) {{
        proteinList.innerHTML = '<div class="empty-state">No sampled structures available for this split.</div>';
        clearViewerState("No sampled structures available for this split.");
        return;
      }}

      entries.forEach((entry) => {{
        const button = document.createElement("button");
        button.type = "button";
        button.className = "protein-row";
        if (currentEntry && currentEntry.protein_id === entry.protein_id && currentEntry.split === entry.split) {{
          button.classList.add("is-active");
        }}
        button.innerHTML = `
          <div>
            <strong>${{entry.protein_id}}</strong>
            <span>True: ${{labelText(entry.true_label)}}</span>
            <span>Pred: ${{labelText(entry.predicted_label)}}</span>
          </div>
          <span class="confidence">${{entry.confidence.toFixed(3)}}</span>
        `;
        button.addEventListener("click", async () => {{
          try {{
            await loadProtein(entry);
          }} catch (error) {{
            clearViewerState(error.message);
          }}
        }});
        proteinList.appendChild(button);
      }});
    }}

    function syncSplitOptions() {{
      ["train", "val"].forEach((split) => {{
        const option = splitSelect.querySelector(`option[value="${{split}}"]`);
        option.disabled = !(manifest.splits[split] && manifest.splits[split].length);
      }});

      if (!manifest.splits[activeSplit] || !manifest.splits[activeSplit].length) {{
        activeSplit = manifest.splits.train && manifest.splits.train.length ? "train" : "val";
      }}
      splitSelect.value = activeSplit;
    }}

    async function bootstrap() {{
      try {{
        const response = await fetch(MANIFEST_URL);
        if (!response.ok) {{
          throw new Error(`Failed to load manifest: ${{MANIFEST_URL}}`);
        }}
        manifest = await response.json();
        syncSplitOptions();
        renderProteinList();

        const initialEntries = manifest.splits[activeSplit] || [];
        if (initialEntries.length) {{
          await loadProtein(initialEntries[0]);
        }} else {{
          clearViewerState("No sampled structures available for this split.");
        }}
      }} catch (error) {{
        clearViewerState(error.message);
      }}
    }}

    splitSelect.addEventListener("change", async (event) => {{
      activeSplit = event.target.value;
      currentEntry = null;
      renderProteinList();
      const entries = manifest.splits[activeSplit] || [];
      if (entries.length) {{
        try {{
          await loadProtein(entries[0]);
        }} catch (error) {{
          clearViewerState(error.message);
        }}
      }}
    }});

    resetBlobsButton.addEventListener("click", () => {{
      if (!currentEntry) {{
        return;
      }}
      activeBlobIndex = null;
      renderBlobTable();
      applyViewerStyles();
    }});

    window.addEventListener("resize", () => {{
      if (!viewer) {{
        return;
      }}
      viewer.resize();
      viewer.render();
    }});

    bootstrap();
  </script>
</body>
</html>
"""


def render_mcsa_browser_html(manifest_url: str = "./manifest.json") -> str:
    """Render the standalone M-CSA catalytic site browser."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>M-CSA Catalytic Site Browser</title>
  <script src="https://cdn.jsdelivr.net/npm/3dmol@2.5.3/build/3Dmol-min.js"></script>
  <style>
    :root {{
      --sand: #f3efe6;
      --paper: #fffdf8;
      --ink: #17313b;
      --muted: #5e6d73;
      --line: #d8d1c2;
      --accent: #2f6c7c;
      --accent-soft: #d7e8ed;
      --warm: #b95c50;
      --shadow: 0 16px 36px rgba(17, 31, 38, 0.10);
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      margin: 0;
      font-family: "Helvetica Neue", Arial, sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(191, 216, 224, 0.55), transparent 32%),
        linear-gradient(180deg, #f7f2e9 0%, var(--sand) 56%, #ede8dd 100%);
    }}
    .shell {{
      min-height: 100vh;
      padding: 24px;
    }}
    .hero {{
      display: flex;
      justify-content: space-between;
      gap: 20px;
      align-items: end;
      margin-bottom: 20px;
    }}
    .hero h1 {{
      margin: 0;
      font-size: clamp(28px, 4vw, 42px);
      line-height: 0.95;
      letter-spacing: -0.04em;
    }}
    .hero p {{
      margin: 10px 0 0;
      color: var(--muted);
      max-width: 720px;
    }}
    .controls {{
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 14px 16px;
      border: 1px solid rgba(216, 209, 194, 0.85);
      border-radius: 16px;
      background: rgba(255, 253, 248, 0.88);
      box-shadow: var(--shadow);
    }}
    .controls label {{
      font-size: 13px;
      color: var(--muted);
    }}
    input[type="search"], button {{
      font: inherit;
    }}
    input[type="search"] {{
      margin-left: 8px;
      padding: 10px 14px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: white;
      color: var(--ink);
      width: 220px;
    }}
    button {{
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: white;
      color: var(--ink);
      cursor: pointer;
    }}
    button:hover {{
      border-color: var(--accent);
      color: var(--accent);
    }}
    .layout {{
      display: grid;
      grid-template-columns: minmax(280px, 340px) 1fr;
      gap: 20px;
      align-items: start;
    }}
    .panel {{
      background: rgba(255, 253, 248, 0.93);
      border: 1px solid rgba(216, 209, 194, 0.92);
      border-radius: 18px;
      box-shadow: var(--shadow);
    }}
    .library {{
      overflow: hidden;
      position: sticky;
      top: 24px;
    }}
    .panel-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 16px 18px 12px;
      border-bottom: 1px solid rgba(216, 209, 194, 0.75);
    }}
    .panel-head h2,
    .panel-head h3 {{
      margin: 0;
      font-size: 16px;
      letter-spacing: -0.02em;
    }}
    .panel-head span {{
      color: var(--muted);
      font-size: 13px;
    }}
    .protein-list {{
      max-height: calc(100vh - 180px);
      overflow: auto;
      padding: 8px 10px 12px;
    }}
    .protein-row {{
      display: block;
      width: 100%;
      text-align: left;
      padding: 14px 12px;
      margin: 8px 0;
      border-radius: 14px;
      border: 1px solid transparent;
      background: transparent;
    }}
    .protein-row strong {{
      display: block;
      font-size: 14px;
      margin-bottom: 4px;
    }}
    .protein-row span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }}
    .protein-row.is-active {{
      background: linear-gradient(135deg, rgba(47, 108, 124, 0.14), rgba(215, 232, 237, 0.68));
      border-color: rgba(47, 108, 124, 0.32);
    }}
    .workspace {{
      display: grid;
      gap: 20px;
    }}
    .metadata {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      padding: 18px;
    }}
    .meta-card {{
      padding: 16px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid rgba(216, 209, 194, 0.82);
    }}
    .meta-label {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 8px;
    }}
    .meta-value {{
      display: block;
      font-size: 18px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .viewer-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(320px, 420px);
      gap: 20px;
    }}
    .viewer-card {{
      padding: 16px;
    }}
    .viewer-stage {{
      position: relative;
      overflow: hidden;
      display: block;
      width: 100%;
      height: 660px;
      border-radius: 16px;
      border: 1px solid rgba(216, 209, 194, 0.82);
      background: white;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.6);
    }}
    .viewer-empty {{
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--muted);
      font-size: 15px;
    }}
    .sidebar {{
      display: grid;
      gap: 20px;
    }}
    .blob-card {{
      padding: 0 0 12px;
      overflow: hidden;
    }}
    .blob-table-wrap {{
      padding: 0 14px 12px;
      max-height: 620px;
      overflow: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      padding: 10px 8px;
      border-bottom: 1px solid rgba(216, 209, 194, 0.72);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      position: sticky;
      top: 0;
      background: rgba(255, 253, 248, 0.98);
    }}
    .empty-state {{
      padding: 28px 20px;
      color: var(--muted);
      text-align: center;
    }}
    @media (max-width: 1180px) {{
      .layout,
      .viewer-grid,
      .metadata {{
        grid-template-columns: 1fr;
      }}
      .library {{
        position: static;
      }}
      .viewer-stage {{
        height: 520px;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <header class="hero">
      <div>
        <h1>M-CSA Catalytic Site Browser</h1>
        <p>
          Browse M-CSA enzyme entries, inspect 3D structures, and explore
          manually curated catalytic residues highlighted in the viewer.
        </p>
      </div>
      <div class="controls">
        <label for="search-input">Search
          <input id="search-input" type="search" placeholder="Enzyme, EC, M-CSA ID&hellip;" />
        </label>
      </div>
    </header>

    <div class="layout">
      <aside class="panel library">
        <div class="panel-head">
          <div>
            <h2>M-CSA Entries</h2>
            <span id="entry-summary">Loading&hellip;</span>
          </div>
        </div>
        <div id="protein-list" class="protein-list"></div>
      </aside>

      <section class="workspace">
        <div class="panel metadata">
          <div class="meta-card">
            <span class="meta-label">M-CSA ID</span>
            <strong id="meta-mcsa-id" class="meta-value">Select an entry</strong>
          </div>
          <div class="meta-card">
            <span class="meta-label">EC Number</span>
            <strong id="meta-ec-number" class="meta-value">-</strong>
          </div>
          <div class="meta-card">
            <span class="meta-label">Enzyme Name</span>
            <strong id="meta-enzyme-name" class="meta-value">-</strong>
          </div>
        </div>

        <div class="viewer-grid">
          <div class="panel viewer-card">
            <div id="viewer-stage" class="viewer-stage viewer-empty">Select an entry to load the 3D view.</div>
          </div>

          <div class="sidebar">
            <div class="panel blob-card">
              <div class="panel-head">
                <div>
                  <h3>Catalytic Residues</h3>
                  <span>Manually curated from M-CSA.</span>
                </div>
              </div>
              <div class="blob-table-wrap">
                <table id="residue-table">
                  <thead>
                    <tr>
                      <th>Chain</th>
                      <th>Resid</th>
                      <th>Amino Acid</th>
                      <th>Role</th>
                    </tr>
                  </thead>
                  <tbody id="residue-table-body">
                    <tr><td colspan="4" class="empty-state">Select an entry to view its catalytic residues.</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>

  <script>
    const MANIFEST_URL = {json.dumps(manifest_url)};
    const CATALYTIC_COLOR = "#f5c518";

    let manifest = null;
    let viewer = null;
    let currentEntry = null;
    let currentPdbText = null;
    let searchQuery = "";

    const searchInput = document.getElementById("search-input");
    const proteinList = document.getElementById("protein-list");
    const entrySummary = document.getElementById("entry-summary");
    const metaMcsaId = document.getElementById("meta-mcsa-id");
    const metaEcNumber = document.getElementById("meta-ec-number");
    const metaEnzymeName = document.getElementById("meta-enzyme-name");
    const residueTableBody = document.getElementById("residue-table-body");
    const viewerStage = document.getElementById("viewer-stage");

    function clearViewerState(message) {{
      currentEntry = null;
      currentPdbText = null;
      metaMcsaId.textContent = "Select an entry";
      metaEcNumber.textContent = "-";
      metaEnzymeName.textContent = "-";
      residueTableBody.innerHTML = `<tr><td colspan="4" class="empty-state">${{message}}</td></tr>`;
      if (viewer) {{
        viewer.clear();
        viewer.render();
      }}
      viewerStage.classList.add("viewer-empty");
      viewerStage.textContent = message;
    }}

    function ensureViewer() {{
      if (!viewer) {{
        viewerStage.textContent = "";
        viewerStage.classList.remove("viewer-empty");
        viewer = $3Dmol.createViewer(viewerStage, {{ backgroundColor: "white" }});
        viewer.resize();
      }}
    }}

    function applyViewerStyles() {{
      ensureViewer();
      viewer.clear();
      viewer.addModel(currentPdbText, "pdb");
      viewer.setStyle({{}}, {{ cartoon: {{ color: "lightgray" }} }});
      if (currentEntry && currentEntry.catalytic_residues.length > 0) {{
        const catResis = currentEntry.catalytic_residues.map(r => r.resid);
        viewer.setStyle(
          {{ resi: catResis }},
          {{ cartoon: {{ color: CATALYTIC_COLOR }}, stick: {{ radius: 0.4, color: CATALYTIC_COLOR }} }}
        );
      }}
      viewer.zoomTo();
      viewer.resize();
      viewer.render();
    }}

    function renderResidueTable() {{
      if (!currentEntry || !currentEntry.catalytic_residues.length) {{
        residueTableBody.innerHTML = '<tr><td colspan="4" class="empty-state">No catalytic residues available.</td></tr>';
        return;
      }}
      residueTableBody.innerHTML = "";
      currentEntry.catalytic_residues.forEach((res) => {{
        const row = document.createElement("tr");
        row.innerHTML = `
          <td>${{res.chain || "-"}}</td>
          <td>${{res.resid}}</td>
          <td>${{res.amino_acid || "-"}}</td>
          <td>${{res.role || "-"}}</td>
        `;
        residueTableBody.appendChild(row);
      }});
    }}

    async function loadEntry(entry) {{
      currentEntry = entry;
      metaMcsaId.textContent = entry.mcsa_id;
      metaEcNumber.textContent = entry.ec_number || "-";
      metaEnzymeName.textContent = entry.enzyme_name || "-";
      const response = await fetch(entry.pdb_url);
      if (!response.ok) {{
        throw new Error(`Failed to load PDB: ${{entry.pdb_url}}`);
      }}
      currentPdbText = await response.text();
      renderResidueTable();
      applyViewerStyles();
      renderEntryList();
    }}

    function filteredEntries() {{
      if (!manifest || !manifest.entries) {{
        return [];
      }}
      if (!searchQuery) {{
        return manifest.entries;
      }}
      const q = searchQuery.toLowerCase();
      return manifest.entries.filter(e =>
        (e.enzyme_name || "").toLowerCase().includes(q) ||
        (e.ec_number || "").toLowerCase().includes(q) ||
        (e.mcsa_id || "").toLowerCase().includes(q) ||
        (e.pdb_id || "").toLowerCase().includes(q)
      );
    }}

    function renderEntryList() {{
      const entries = filteredEntries();
      entrySummary.textContent = `${{entries.length}} entr${{entries.length === 1 ? "y" : "ies"}}`;
      proteinList.innerHTML = "";
      if (!entries.length) {{
        proteinList.innerHTML = '<div class="empty-state">No entries match your search.</div>';
        return;
      }}
      entries.forEach((entry) => {{
        const button = document.createElement("button");
        button.type = "button";
        button.className = "protein-row";
        if (currentEntry && currentEntry.mcsa_id === entry.mcsa_id) {{
          button.classList.add("is-active");
        }}
        button.innerHTML = `
          <strong>${{entry.enzyme_name || entry.mcsa_id}}</strong>
          <span>EC ${{entry.ec_number || "&mdash;"}} &nbsp;&middot;&nbsp; M-CSA ${{entry.mcsa_id}} &nbsp;&middot;&nbsp; ${{entry.pdb_id}}</span>
        `;
        button.addEventListener("click", async () => {{
          try {{
            await loadEntry(entry);
          }} catch (error) {{
            clearViewerState(error.message);
          }}
        }});
        proteinList.appendChild(button);
      }});
    }}

    async function bootstrap() {{
      try {{
        const response = await fetch(MANIFEST_URL);
        if (!response.ok) {{
          throw new Error(`Failed to load manifest: ${{MANIFEST_URL}}`);
        }}
        manifest = await response.json();
        renderEntryList();
        const entries = filteredEntries();
        if (entries.length) {{
          await loadEntry(entries[0]);
        }} else {{
          clearViewerState("No entries available.");
        }}
      }} catch (error) {{
        clearViewerState(error.message);
      }}
    }}

    searchInput.addEventListener("input", (event) => {{
      searchQuery = event.target.value.trim();
      renderEntryList();
    }});

    window.addEventListener("resize", () => {{
      if (!viewer) {{
        return;
      }}
      viewer.resize();
      viewer.render();
    }});

    bootstrap();
  </script>
</body>
</html>
"""
