"""Draw a reproducible synthetic example using the actual Rosenblatt kernel.

Run from the checkout with ``uv run python docs/figures/generate_rosenblatt.py``.
No patient data, randomness, classifier pipeline or Ray execution is involved.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    """Train on a synthetic unit circle and plot real boundary/history values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("rosenblatt-synthetic.svg"),
    )
    output = parser.parse_args().output
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.models.rosenblatt_perceptron.core import train

    angles = np.deg2rad(np.arange(0, 360, 20))
    x = np.column_stack((np.cos(angles), np.sin(angles)))
    y = np.where(x[:, 0] + 0.35 * x[:, 1] > 0, 1, -1)
    first, _ = train(x.tolist(), y.tolist(), epochs=1, threshold=0, clamped=False)
    model, stats = train(x.tolist(), y.tolist(), epochs=100, threshold=0, clamped=False)
    margins = np.array([label * model.score(row) for row, label in zip(x, y)])
    assert stats["converged"] and np.all(margins > 0)
    assert [model.predict(row) for row in x] == y.tolist()
    history = stats["history"]

    bg, ink, muted = "#091721", "#f0f6f5", "#a9bfc8"
    teal, amber, grid = "#63d8d2", "#f6ca7a", "#28414e"
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": ink, "axes.labelcolor": muted, "axes.edgecolor": grid,
        "xtick.color": muted, "ytick.color": muted,
        "figure.facecolor": bg, "axes.facecolor": bg,
        "svg.fonttype": "none", "svg.hashsalt": "neoprism-rosenblatt-092",
    }):
        fig, (geometry, diagnostics) = plt.subplots(1, 2, figsize=(12, 5.6))
        fig.subplots_adjust(left=0.075, right=0.97, bottom=0.28, top=0.78, wspace=0.32)
        fig.text(0.055, 0.94, "ROSENBLATT / SYNTHETIC SOFTWARE EXAMPLE", color=teal,
                 fontsize=10, weight="bold")
        fig.text(0.055, 0.865, "A learned boundary, not a clinical risk score", fontsize=18,
                 weight="bold")
        for axis in (geometry, diagnostics):
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(color=grid, linewidth=0.6, alpha=0.7)
        for label, color, marker in ((1, teal, "o"), (-1, amber, "s")):
            rows = x[y == label]
            geometry.scatter(rows[:, 0], rows[:, 1], c=color, marker=marker, s=55,
                             edgecolor=bg, linewidth=0.8, label=f"Class {label:+d}", zorder=4)
        line_y = np.linspace(-1.25, 1.25, 100)
        for fitted, color, style, name in (
            (first, muted, "--", "After epoch 1"),
            (model, teal, "-", "Final boundary"),
        ):
            line_x = -(fitted.weights[1] * line_y + fitted.bias) / fitted.weights[0]
            geometry.plot(line_x, line_y, color=color, linestyle=style, linewidth=1.6,
                          label=name)
        geometry.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), xlabel="Synthetic feature x₁",
                     ylabel="Synthetic feature x₂", title="Decision geometry · score = 0")
        geometry.set_aspect("equal", adjustable="box")
        geometry.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
                        frameon=False, labelcolor=ink, fontsize=8)

        epochs = [row["epoch"] for row in history]
        diagnostics.bar(epochs, [row["updates_epoch"] for row in history], width=0.45,
                        color=teal, alpha=0.8, label="Updates in epoch")
        diagnostics.plot(epochs, [row["nonpositive_margins"] for row in history],
                         color=amber, marker="o", linewidth=2, label="Nonpositive margins at epoch end")
        diagnostics.set(xlabel="Epoch · fixed order, no shuffling", ylabel="Count",
                        title="Actual kernel history · training only", xticks=epochs,
                        ylim=(0, max(row["updates_epoch"] for row in history) + 1))
        diagnostics.legend(loc="upper right", frameon=False, labelcolor=ink, fontsize=8)
        fig.text(0.56, 0.14,
                 f"{len(x)} synthetic points · {stats['epochs_run']} epochs · "
                 f"{stats['updates']} updates · all final margins > 0", color=muted, fontsize=9)
        fig.text(0.055, 0.035,
                 "Homogeneous model · θ = 0 · y x / N update · No patient data or held-out performance claim",
                 color=muted, fontsize=9)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="svg", metadata={
            "Date": None,
            "Title": "Synthetic Rosenblatt boundary and actual training diagnostics",
            "Description": "Deterministic unit-circle examples, not patient data. "
                           "A real course-kernel fit supplies every plotted training value.",
        })
        plt.close(fig)
    # Keep text selectable with browser-safe fallbacks, without embedding fonts.
    svg = output.read_text(encoding="utf-8")
    svg = svg.replace("<defs>", "<defs><style>text,tspan{font-family:Arial,sans-serif!important}</style>", 1)
    output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                      encoding="utf-8", newline="\n")
    print(f"Wrote {output.name}: {len(x)} synthetic points, {stats['epochs_run']} epochs, "
          f"{stats['updates']} updates, converged={stats['converged']}")


if __name__ == "__main__":
    main()
