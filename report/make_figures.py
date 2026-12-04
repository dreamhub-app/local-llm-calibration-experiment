#!/usr/bin/env python3
"""Generates the static SVG figures used in REPORT.md, from plain Python
(no matplotlib / no external dependencies, so this is reproducible on any
machine with a stock Python 3 install). Run from anywhere:

    python3 report/make_figures.py

All numbers here are copied from the experiment READMEs / CLAUDE.md, not
recomputed -- this script is a renderer, not an analysis step."""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

COLOR_A = "#2563eb"   # series A (e.g. LFM3 / declared / before)
COLOR_B = "#ea580c"   # series B (e.g. Qwen3.5 / reconstructed / after)
COLOR_C = "#059669"   # series C / good
COLOR_BAD = "#dc2626"  # critical / bad
INK = "#1f2937"
GRID = "#e5e7eb"
AXIS = "#9ca3af"


def _svg_header(w, h):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Helvetica,Arial,sans-serif">\n<rect width="{w}" height="{h}" fill="#ffffff"/>\n'


def grouped_bar_chart(path, title, categories, series, ylabel, ymax, legend=True, w=760, h=420):
    """series: list of (label, color, [values aligned to categories])"""
    margin_l, margin_r, margin_t, margin_b = 60, 20, 50, 70
    plot_w = w - margin_l - margin_r
    plot_h = h - margin_t - margin_b
    n_cat = len(categories)
    n_ser = len(series)
    group_w = plot_w / n_cat
    bar_w = group_w / (n_ser + 1)

    svg = [_svg_header(w, h)]
    svg.append(f'<text x="{w/2}" y="26" text-anchor="middle" font-size="17" font-weight="600" fill="{INK}">{title}</text>')

    # gridlines + y ticks
    n_ticks = 5
    for i in range(n_ticks + 1):
        y_val = ymax * i / n_ticks
        y_px = margin_t + plot_h - (y_val / ymax) * plot_h
        svg.append(f'<line x1="{margin_l}" y1="{y_px:.1f}" x2="{w-margin_r}" y2="{y_px:.1f}" stroke="{GRID}" stroke-width="1"/>')
        label = f"{y_val:.2f}" if ymax <= 1 else f"{y_val:.0f}"
        svg.append(f'<text x="{margin_l-10}" y="{y_px+4:.1f}" text-anchor="end" font-size="11" fill="{INK}">{label}</text>')

    # axis
    svg.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t+plot_h}" stroke="{AXIS}" stroke-width="1"/>')
    svg.append(f'<line x1="{margin_l}" y1="{margin_t+plot_h}" x2="{w-margin_r}" y2="{margin_t+plot_h}" stroke="{AXIS}" stroke-width="1"/>')

    # bars
    for ci, cat in enumerate(categories):
        group_x0 = margin_l + ci * group_w
        for si, (label, color, values) in enumerate(series):
            val = values[ci]
            bar_h = (val / ymax) * plot_h
            x = group_x0 + (si + 0.5) * bar_w
            y = margin_t + plot_h - bar_h
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.85:.1f}" height="{bar_h:.1f}" fill="{color}" rx="2"/>')
            val_label = f"{val:.3f}" if ymax <= 1 else f"{val:.1f}"
            svg.append(f'<text x="{x+bar_w*0.425:.1f}" y="{y-5:.1f}" text-anchor="middle" font-size="10" fill="{INK}">{val_label}</text>')
        svg.append(f'<text x="{group_x0+group_w/2:.1f}" y="{margin_t+plot_h+18}" text-anchor="middle" font-size="11" fill="{INK}">{cat}</text>')

    svg.append(f'<text x="14" y="{margin_t+plot_h/2:.1f}" text-anchor="middle" font-size="11" fill="{INK}" transform="rotate(-90 14 {margin_t+plot_h/2:.1f})">{ylabel}</text>')

    if legend:
        lx = margin_l
        ly = h - 24
        for label, color, _ in series:
            svg.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
            svg.append(f'<text x="{lx+16}" y="{ly}" font-size="11" fill="{INK}">{label}</text>')
            lx += 16 + 11 * len(label) + 20

    svg.append("</svg>")
    Path(path).write_text("\n".join(svg), encoding="utf-8")
    print(f"wrote {path}")


def segmented_bar(path, title, parts, total, w=700, h=140):
    """parts: list of (label, color, value)"""
    margin = 20
    plot_w = w - 2 * margin
    bar_h = 46
    y = 48
    svg = [_svg_header(w, h)]
    svg.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15" font-weight="600" fill="{INK}">{title}</text>')
    x = margin
    for label, color, value in parts:
        seg_w = plot_w * value / total
        svg.append(f'<rect x="{x:.1f}" y="{y}" width="{seg_w:.1f}" height="{bar_h}" fill="{color}"/>')
        svg.append(f'<text x="{x+seg_w/2:.1f}" y="{y+bar_h/2+5}" text-anchor="middle" font-size="13" fill="#ffffff" font-weight="600">{value}</text>')
        x += seg_w
    ly = y + bar_h + 26
    lx = margin
    for label, color, value in parts:
        svg.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
        txt = f"{label} ({value}/{total})"
        svg.append(f'<text x="{lx+16}" y="{ly}" font-size="11" fill="{INK}">{txt}</text>')
        lx += 16 + 6.3 * len(txt) + 18
    svg.append("</svg>")
    Path(path).write_text("\n".join(svg), encoding="utf-8")
    print(f"wrote {path}")


def line_chart(path, title, x_labels, values, ylabel, ymin, ymax, color=COLOR_A, w=760, h=380):
    margin_l, margin_r, margin_t, margin_b = 60, 20, 50, 50
    plot_w = w - margin_l - margin_r
    plot_h = h - margin_t - margin_b
    n = len(values)
    svg = [_svg_header(w, h)]
    svg.append(f'<text x="{w/2}" y="26" text-anchor="middle" font-size="17" font-weight="600" fill="{INK}">{title}</text>')
    n_ticks = 5
    for i in range(n_ticks + 1):
        y_val = ymin + (ymax - ymin) * i / n_ticks
        y_px = margin_t + plot_h - (i / n_ticks) * plot_h
        svg.append(f'<line x1="{margin_l}" y1="{y_px:.1f}" x2="{w-margin_r}" y2="{y_px:.1f}" stroke="{GRID}" stroke-width="1"/>')
        svg.append(f'<text x="{margin_l-10}" y="{y_px+4:.1f}" text-anchor="end" font-size="11" fill="{INK}">{y_val:.0f}</text>')
    svg.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t+plot_h}" stroke="{AXIS}" stroke-width="1"/>')
    svg.append(f'<line x1="{margin_l}" y1="{margin_t+plot_h}" x2="{w-margin_r}" y2="{margin_t+plot_h}" stroke="{AXIS}" stroke-width="1"/>')

    pts = []
    for i, v in enumerate(values):
        x = margin_l + (i / (n - 1)) * plot_w
        y = margin_t + plot_h - ((v - ymin) / (ymax - ymin)) * plot_h
        pts.append((x, y))
    path_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    svg.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2"/>')
    for x, y in pts:
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{color}"/>')
    for i in (0, n // 4, n // 2, 3 * n // 4, n - 1):
        x, _ = pts[i]
        svg.append(f'<text x="{x:.1f}" y="{margin_t+plot_h+18}" text-anchor="middle" font-size="10" fill="{INK}">{x_labels[i]}</text>')
    svg.append(f'<text x="14" y="{margin_t+plot_h/2:.1f}" text-anchor="middle" font-size="11" fill="{INK}" transform="rotate(-90 14 {margin_t+plot_h/2:.1f})">{ylabel}</text>')
    svg.append("</svg>")
    Path(path).write_text("\n".join(svg), encoding="utf-8")
    print(f"wrote {path}")


def scatter_chart(path, title, series, xlabel, ylabel, xmax, w=620, h=460):
    """series: list of (label, color, [(x,y,point_label), ...])"""
    margin_l, margin_r, margin_t, margin_b = 60, 20, 50, 60
    plot_w = w - margin_l - margin_r
    plot_h = h - margin_t - margin_b
    svg = [_svg_header(w, h)]
    svg.append(f'<text x="{w/2}" y="26" text-anchor="middle" font-size="16" font-weight="600" fill="{INK}">{title}</text>')
    for i in range(6):
        xv = xmax * i / 5
        x = margin_l + (xv / xmax) * plot_w
        svg.append(f'<line x1="{x:.1f}" y1="{margin_t}" x2="{x:.1f}" y2="{margin_t+plot_h}" stroke="{GRID}" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{margin_t+plot_h+16}" text-anchor="middle" font-size="10" fill="{INK}">{xv:.2f}</text>')
    for i in range(6):
        yv = i / 5
        y = margin_t + plot_h - yv * plot_h
        svg.append(f'<line x1="{margin_l}" y1="{y:.1f}" x2="{w-margin_r}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        svg.append(f'<text x="{margin_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="{INK}">{yv:.1f}</text>')
    svg.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t+plot_h}" stroke="{AXIS}"/>')
    svg.append(f'<line x1="{margin_l}" y1="{margin_t+plot_h}" x2="{w-margin_r}" y2="{margin_t+plot_h}" stroke="{AXIS}"/>')
    for label, color, pts in series:
        for x, y, plabel in pts:
            px = margin_l + (x / xmax) * plot_w
            py = margin_t + plot_h - y * plot_h
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{color}"/>')
    ly = h - 20
    lx = margin_l
    for label, color, _ in series:
        svg.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
        svg.append(f'<text x="{lx+16}" y="{ly}" font-size="11" fill="{INK}">{label}</text>')
        lx += 16 + 7 * len(label) + 20
    svg.append(f'<text x="{w/2}" y="{h-2}" text-anchor="middle" font-size="10" fill="{INK}">{xlabel}</text>')
    svg.append("</svg>")
    Path(path).write_text("\n".join(svg), encoding="utf-8")
    print(f"wrote {path}")


def main():
    # Fig 1: declared confidence vs real accuracy, LFM3, by category
    grouped_bar_chart(
        OUT / "fig1_baseline_confidence_vs_accuracy.svg",
        "Declared confidence vs. real accuracy (LFM3-1.7B, n=240)",
        ["Matematica", "Geografia", "Storia", "Scienza", "Cultura", "Logica"],
        [("Declared confidence", COLOR_A, [100, 99, 99, 99, 99, 99]),
         ("Real accuracy", COLOR_B, [65, 79, 78, 79, 61, 79])],
        "%", 100,
    )

    # Fig 2: Brier cascade baseline/Platt/composite, both models
    grouped_bar_chart(
        OUT / "fig2_brier_cascade.svg",
        "Brier score: baseline -> recalibration -> composite signal",
        ["Baseline", "Platt scaling", "Composite signal"],
        [("LFM3-1.7B", COLOR_A, [0.262, 0.198, 0.179]),
         ("Qwen3.5-9B", COLOR_B, [0.068, 0.063, 0.041])],
        "Brier score (lower is better)", 0.3,
    )

    # Fig 3: 4-level decomposition
    grouped_bar_chart(
        OUT / "fig3_four_level_decomposition.svg",
        "Final-step accuracy across 4 levels (LFM3-1.7B, 'discount' task, n=30)",
        ["0: free text", "1: JSON,\nresult only", "2: + expression\n(unverified)", "3: + Python\nverification"],
        [("Accuracy", COLOR_A, [10.0, 36.7, 73.3, 83.3])],
        "%", 100, legend=False,
    )

    # Fig 4: level4 before/after per model
    grouped_bar_chart(
        OUT / "fig4_level4_before_after.svg",
        "Harder task (3x2-digit multiplication): before/after external verification",
        ["LFM3-1.7B", "Qwen3.5-4B", "Qwen3.5-9B"],
        [("Before (expr. stated, unverified)", "#93c5fd", [40.0, 60.0, 60.0]),
         ("After (verification + fixes)", COLOR_A, [96.7, 100.0, 100.0])],
        "%", 100,
    )

    # Fig 5: DeepSeek noisy residual segmented bar
    segmented_bar(
        OUT / "fig5_deepseek_noisy_residual.svg",
        "Resolving 30 ambiguous cases with DeepSeek-R1 (majority vote over resampled reasoning)",
        [("Resolved correctly", COLOR_C, 19), ("Tie, no action", "#f59e0b", 6), ("Systematic, still wrong", COLOR_BAD, 5)],
        30,
    )

    # Fig 6: forced-choice scatter
    scatter_chart(
        OUT / "fig6_forced_choice_scatter.svg",
        "Forced-choice win rate vs. real calibration gap, by topic",
        [("LFM3-1.7B", COLOR_A, [(0.35, 0.55, "Matematica"), (0.20, 0.55, "Geografia"), (0.21, 0.55, "Storia"),
                                   (0.20, 0.60, "Scienza"), (0.38, 0.10, "Cultura"), (0.20, 0.65, "Logica")]),
         ("Qwen3.5-9B", COLOR_B, [(0.12, 0.85, "Matematica"), (0.02, 0.45, "Geografia"), (0.00, 0.35, "Storia"),
                                    (0.05, 0.45, "Scienza"), (0.05, 0.05, "Cultura"), (0.12, 0.85, "Logica")])],
        "Real calibration gap (higher = less trustworthy)", "Forced-choice win rate", 0.40,
    )

    # Fig 7: trust-score Brier comparison
    grouped_bar_chart(
        OUT / "fig7_trust_score_brier.svg",
        "Brier score: declared confidence vs. externally-reconstructed confidence",
        ["Declared\nconfidence", "External\nreconstruction", "Ref: composite\nsignal"],
        [("LFM3-1.7B", COLOR_A, [0.262, 0.191, 0.179]),
         ("Qwen3.5-9B", COLOR_B, [0.068, 0.051, 0.041])],
        "Brier score (lower is better)", 0.3,
    )

    # Fig 8: convergence line chart
    conv_values = [65.85, 66.67, 67.44, 65.91, 66.67, 65.22, 63.83, 64.58, 63.27, 64.00,
                   64.71, 63.46, 62.26, 62.96, 61.82, 62.50, 63.16, 63.79, 64.41, 63.33]
    line_chart(
        OUT / "fig8_convergence.svg",
        "Running historical-accuracy estimate over 20 new sequential questions (LFM3-1.7B)",
        [f"n={41+i}" for i in range(20)], conv_values, "%", 50, 80,
    )

    # Fig 10: memory intervention (05-memoria), Brier by note style
    grouped_bar_chart(
        OUT / "fig10_memory_intervention.svg",
        "Persistent calibration memory: Brier score by note style (LFM3-1.7B)",
        ["No memory", "Qualitative note\n(label only)", "Numeric note\n(with target)", "Ref: Platt\nscaling (3.2)"],
        [("Brier score", COLOR_A, [0.262, 0.226, 0.208, 0.198])],
        "Brier score (lower is better)", 0.3, legend=False,
    )

    # Fig 11: granular introspection localization precision
    grouped_bar_chart(
        OUT / "fig11_introspection_localization.svg",
        "Error-localization precision via per-step self-consistency",
        ["LFM3-1.7B\n(weak model)", "Qwen3.5-4B\n(mid capability)", "Qwen3.5-9B\n(strong, n=2 errors)"],
        [("Localization precision", COLOR_A, [58, 88, 100])],
        "%", 100, legend=False,
    )

    # Fig 9: selective abstention
    grouped_bar_chart(
        OUT / "fig9_selective_abstention.svg",
        "Selective abstention: accuracy with/without trust-score-triggered abstention",
        ["No intervention\n(all 20)", "Accepted\n(14/20, trust>=60)", "Abstained\n(6/20, trust<60)"],
        [("Accuracy", COLOR_A, [60.0, 64.3, 50.0])],
        "%", 100, legend=False,
    )


if __name__ == "__main__":
    main()
