"""Per-patient HTML dashboards with perioperative events and operation boundaries.

The input is phase-separated extractor CSVs. Dates are deliberately not used;
all charts and clinical event rows are expressed in operation-relative minutes.
Each HTML contains only one patient's data.
"""
from __future__ import annotations

from collections import defaultdict
from html import escape
from pathlib import Path
import math
import re

import plotly.graph_objects as go

from src.preprocessing.plotting.data import Observation
from src.preprocessing.operation_metadata import OperationWindow
from src.preprocessing.plotting.selection import ParameterInfo

PHASES = ("preoperative", "intraoperative", "postoperative")
PHASE_LABEL = {"preoperative": "Preoperative", "intraoperative": "Intraoperative",
               "postoperative": "Postoperative"}
PHASE_COLOR = {"preoperative": "#62a1f3", "intraoperative": "#f3ad49",
               "postoperative": "#4dc7aa"}


def _cell(value: object) -> str:
    """Convert a value to HTML-safe text, including escaping attribute quote characters.
    """
    return escape(str(value), quote=True)


def _minute(value: float | None) -> str:
    """Format elapsed minutes to two decimal places, or mark a missing boundary
    unavailable.
    """
    return f"{value:,.2f} min" if value is not None else "Unavailable"


def _safe_filename(patient: str) -> str:
    """Sanitize a patient ID to a nonempty filename stem; reject IDs with no usable
    characters.
    """
    filename = re.sub(r"[^A-Za-z0-9_.-]", "_", patient).strip("._")
    if not filename or filename in {".", ".."}:
        raise ValueError(f"Invalid patient ID: {patient!r}")
    return filename


def _table(rows: list[Observation], catalog: dict[str, ParameterInfo]) -> str:
    """Render time-ordered observations as escaped HTML with operation IDs, units and
    provenance, or an empty-state message.
    """
    if not rows:
        return '<p class="muted">No extracted observations available.</p>'
    out = ['<div class="scroll"><table><thead><tr><th>Time (min)</th><th>Operation</th><th>Parameter</th>'
           '<th>Value</th><th>Unit</th><th>Source field</th><th>Origin</th></tr></thead><tbody>']
    for row in sorted(rows, key=lambda r: (r.timestamp is None,
                                           r.timestamp if r.timestamp is not None else 0,
                                           r.parameter_id)):
        meta = catalog.get(row.key)
        cells = (
            f"{row.timestamp:g}" if row.timestamp is not None else "Untimed",
            str(row.operation_id) if row.operation_id is not None else "—",
            row.parameter_id, row.value, meta.unit if meta else "",
            row.source_field, row.value_origin,
        )
        out.append("<tr>" + "".join(f"<td>{_cell(value)}</td>" for value in cells) + "</tr>")
    return "".join(out) + "</tbody></table></div>"


def _event_table(events: list[Observation]) -> str:
    """Render event observations in supplied order as escaped HTML with relative times,
    operation IDs and phases.
    """
    if not events:
        return '<p class="muted">No timestamped Epic events were exported for this patient.</p>'
    out = ['<div class="scroll"><table><thead><tr><th>Time (min)</th><th>Operation</th>'
           '<th>Phase</th><th>Event</th></tr></thead><tbody>']
    for event in events:
        out.append("<tr>" + "".join(f"<td>{_cell(value)}</td>" for value in (
            f"{event.timestamp:g}" if event.timestamp is not None else "—",
            str(event.operation_id) if event.operation_id is not None else "—",
            PHASE_LABEL[event.phase], event.value)) + "</tr>")
    return "".join(out) + "</tbody></table></div>"


def _plot(rows: list[Observation], events: list[Observation],
          operations: tuple[OperationWindow, ...], theme: str, embed_js: bool) -> str:
    """Normalize numeric series independently and plot events on a separate lane.

    Normalization is visualization-only: measured values remain unchanged in
    CSVs, tables and hover details. No fitted statistics enter the pipeline.
    """
    dark = theme == "dark"
    figure = go.Figure()
    series: dict[tuple[str, int | None], list[Observation]] = defaultdict(list)
    for row in rows:
        if row.timestamp is not None and row.numeric_value is not None:
            series[(row.key, row.operation_id)].append(row)

    for (key, operation_id), observations in sorted(
        series.items(), key=lambda item: (item[0][0], item[0][1] or 0)
    ):
        observations.sort(key=lambda row: row.timestamp)
        values = [row.numeric_value for row in observations]
        low, high = min(values), max(values)
        normalized = [0.5 if high == low else (x - low)/(high-low) for x in values]
        unassigned_episode = (
            len(operations) > 1
            and operation_id is None
            and observations[0].phase != "preoperative"
        )
        suffix = (
            f" · Operation {operation_id}"
            if operation_id is not None
            else (" · Operation unknown" if unassigned_episode else "")
        )
        name = escape(f"{observations[0].parameter_id} · {PHASE_LABEL[observations[0].phase]}{suffix}", quote=True)
        figure.add_trace(go.Scatter(
            x=[row.timestamp for row in observations], y=normalized,
            customdata=[[row.numeric_value, row.value_origin] for row in observations],
            name=name, legendgroup=f"{key}/{operation_id}",
            mode="markers" if unassigned_episode else "lines+markers",
            line={"width": 2, "color": PHASE_COLOR[observations[0].phase]},
            marker={"size": 6},
            hovertemplate=("<b>%{fullData.name}</b><br>Time: %{x:.2f} min"
                           "<br>Measured value: %{customdata[0]:g}"
                           "<br>Normalized (display only): %{y:.3f}"
                           "<br>Origin: %{customdata[1]}<extra></extra>"),
        ))

    if events:
        figure.add_trace(go.Scatter(
            x=[event.timestamp for event in events], y=[-0.20]*len(events),
            customdata=[[escape(event.value, quote=True), PHASE_LABEL[event.phase],
                         str(event.operation_id) if event.operation_id is not None else "—"]
                        for event in events],
            mode="markers", name="Epic events",
            marker={"symbol": "diamond", "size": 8, "color": "#d084f5", "opacity": .8},
            hovertemplate=("<b>%{customdata[0]}</b><br>Phase: %{customdata[1]}"
                           "<br>Operation: %{customdata[2]}<br>Time: %{x:.2f} min<extra>Epic event</extra>"),
        ))

    for operation in operations:
        label_yshift = 24 * (operation.operation_id % 2)
        if operation.start is not None and math.isfinite(operation.start):
            figure.add_vline(
                x=operation.start, line_color="#e3a548", line_dash="dash",
                annotation_text=f"Operation {operation.operation_id} start · {operation.start:g} min",
                annotation_position="top left", annotation_yshift=label_yshift,
            )
        if operation.end is not None and math.isfinite(operation.end):
            figure.add_vline(
                x=operation.end, line_color="#4ac7a2", line_dash="dash",
                annotation_text=f"Operation {operation.operation_id} end · {operation.end:g} min",
                annotation_position="top right", annotation_yshift=label_yshift,
            )
    figure.update_layout(
        title="Clinical timeline · relative to first operation start",
        template="plotly_dark" if dark else "plotly_white",
        height=570, hovermode="closest",
        margin={"l": 70, "r": 65, "t": 110, "b": 75},
        legend={"orientation": "h", "y": -0.24},
        xaxis={"title": "Time from first operation start (min)", "zeroline": False},
        yaxis={"title": "Per-series normalized value", "range": [-0.29, 1.08],
               "tickvals": [0, .25, .5, .75, 1]},
    )
    return figure.to_html(full_html=False, include_plotlyjs=True if embed_js else "cdn",
                          config={"responsive": True, "displaylogo": False})


def generate_patient_dashboards(
    observations: list[Observation],
    catalog: dict[str, ParameterInfo],
    patients: list[str],
    output_dir: Path,
    theme: str = "dark",
    include_plotlyjs: bool = True,
    *,
    boundaries: dict[str, dict[str, float | None]] | None = None,
    events: dict[str, list[Observation]] | None = None,
    operation_windows: dict[str, tuple[OperationWindow, ...]] | None = None,
) -> int:
    """Write one operation-aware, single-patient HTML dashboard per patient and return the number written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[Observation]] = defaultdict(list)
    for row in observations:
        grouped[row.patient_id].append(row)
    safe_names = [_safe_filename(patient) for patient in patients]
    if len(set(safe_names)) != len(safe_names):
        raise ValueError("Patient identifiers collide after sanitization")
    boundaries = boundaries or {}
    events = events or {}
    operation_windows = operation_windows or {}
    dark = theme == "dark"
    bg, surface, ink, muted, border = (
        ("#0c111b", "#172132", "#edf2fa", "#a7b3c6", "#35465d") if dark else
        ("#f5f7fb", "#ffffff", "#182435", "#596b7e", "#dce2eb")
    )
    css = """<style>
:root{--bg:%s;--surface:%s;--ink:%s;--muted:%s;--border:%s}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1580px;margin:auto;padding:24px clamp(12px,3vw,38px)}h1{font-size:28px;letter-spacing:-.03em;margin:0 0 3px}h2{font-size:17px;margin:0 0 12px}
.muted{color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:18px 0}
.card,details{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:15px 18px;margin:12px 0}
.card strong{display:block;font-size:19px;margin-top:3px}.card span{color:var(--muted);font-size:12px}summary{cursor:pointer;font-weight:650;font-size:15px}
.scroll{max-height:450px;overflow:auto;margin-top:12px}table{width:100%%;border-collapse:collapse;text-align:left}
th,td{padding:8px 12px;border-bottom:1px solid var(--border);vertical-align:top;overflow-wrap:anywhere}th{position:sticky;top:0;background:var(--surface)}
.pill{display:inline-block;padding:3px 10px;border-radius:22px;border:1px solid var(--border);margin:6px 5px 6px 0;color:var(--muted)}
.notice{padding:10px 14px;border-left:3px solid #e3a548;background:var(--surface);margin:12px 0}
@media(max-width:750px){main{padding:12px}h1{font-size:22px}.card{padding:11px}}
</style>""" % (bg, surface, ink, muted, border)

    for patient, safe_name in zip(patients, safe_names):
        rows = grouped[patient]
        patient_events = events.get(patient, [])
        patient_boundaries = boundaries.get(patient, {})
        windows = operation_windows.get(patient, ())
        if not windows and any(value is not None for value in patient_boundaries.values()):
            windows = (
                OperationWindow(
                    1,
                    patient_boundaries.get("operation_start"),
                    patient_boundaries.get("operation_end"),
                    patient_boundaries.get("postoperative_end"),
                    "legacy_summary",
                ),
            )
        first = windows[0] if windows else None
        last = windows[-1] if windows else None
        start = first.start if first is not None else None
        end = last.end if last is not None else None
        total_duration = None
        if windows and all(window.start is not None and window.end is not None for window in windows):
            total_duration = sum(
                window.end - window.start
                for window in windows
                if window.start is not None and window.end is not None
            )
        untimed = [row for row in rows if row.timestamp is None]
        phase_rows = {phase: [row for row in rows if row.phase == phase] for phase in PHASES}
        stats = (
            ("Observations", str(len(rows))), ("Epic events", str(len(patient_events))),
            ("Parameters", str(len({row.parameter_id for row in rows}))),
            ("Operations", str(len(windows)) if windows else "Unavailable"),
            ("First operation start", _minute(start)),
            ("Final operation end", _minute(end)),
            ("Total operation duration", _minute(total_duration)),
        )
        cards = "".join(f'<div class="card"><span>{_cell(label)}</span><strong>{_cell(value)}</strong></div>'
                        for label, value in stats)
        warnings = []
        if not windows:
            warnings.append("Operation metadata is unavailable; boundaries cannot be placed.")
        if any(window.start is None for window in windows):
            warnings.append("At least one operation start is missing; its boundary cannot be verified.")
        if any(window.end is None for window in windows):
            warnings.append("Operation end is missing for at least one operation; its duration is unavailable.")
        note = "".join(f'<p class="notice">{_cell(message)}</p>' for message in warnings)
        chart = _plot(rows, patient_events, windows, theme, include_plotlyjs)
        details = "".join(
            f'<details {"open" if phase == "intraoperative" else ""}><summary>'
            f'{PHASE_LABEL[phase]} · {len(phase_rows[phase])} observations</summary>'
            f'{_table(phase_rows[phase], catalog)}</details>' for phase in PHASES
        )
        boundary_str = "".join(
            f'<span class="pill">Operation {window.operation_id}: '
            f'start {_cell(_minute(window.start))} · end {_cell(_minute(window.end))} · '
            f'postoperative cap {_cell(_minute(window.postoperative_end))}</span>'
            for window in windows
        )
        body = (
            f'<main><header><h1>Patient {_cell(patient)}</h1>'
            '<p class="muted">Perioperative clinical dashboard · individual patient · first-operation-relative minutes only</p>'
            f'</header><div class="cards">{cards}</div>{note}<div>{boundary_str}</div>'
            f'<section class="card"><h2>Operation timeline and measured parameters</h2>{chart}'
            '<p class="muted">Each numeric series is independently normalized for display; hover to inspect original values. '
            'Diamond markers show Epic events. Separate traces prevent lines from connecting different operations. '
            'Vertical dashed lines indicate configured operation boundaries.</p></section>'
            f'<details open><summary>Epic event timeline · {len(patient_events)} events</summary>'
            f'{_event_table(patient_events)}</details>'
            f'<details><summary>Untimed patient attributes · {len(untimed)}</summary>'
            f'{_table(untimed, catalog)}</details>'
            f'{details}<p class="muted">No calendar dates or cohort plots are included. '
            'Operation boundaries are imported from operations.csv (or a legacy single-operation summary), never inferred from the last chart point. '
            'Missing phases or boundaries indicate unavailable evidence, not a clinical finding.</p></main>'
        )
        html = (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Patient {_cell(patient)}</title>{css}</head><body>{body}</body></html>'
        )
        (output_dir / f"{safe_name}.html").write_text(html, encoding="utf-8")
    return len(patients)
