# -*- coding: utf-8 -*-
"""
Publication-grade clustered pairwise log(EBGM) heatmaps (Chinese & English editions).
Groups the 27 elements by chemical family:
  - Nonmetals (7): B, N, P, S, Se, Te, F
  - Earth-abundant metals (13): Ti, Ce, Mo, W, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Sn
  - Noble metals (7): Ru, Ir, Rh, Pd, Pt, Au, Ag
Uses a zero-centered symmetric color scale [-0.85, +0.85] so white strictly represents
the BiCM null expectation (log EBGM = 0) and high-synergy pairs retain tonal gradation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

WORKSPACE = Path(__file__).resolve().parents[2]
DATA_CSV = WORKSPACE / "results/pair_scores_train_long.csv"
OUT_DIR = WORKSPACE / "assets/figures_publication"
MANUSCRIPT_FIG_DIR = WORKSPACE / "docs/manuscript/figures"

ORDER = [
    # 7 Nonmetals (Group 13 -> 15 -> 16 -> 17)
    "B", "N", "P", "S", "Se", "Te", "F",
    # 13 Earth-abundant metals (Oxophilic/early TM -> 3d Cantor core -> post-transition)
    "Ti", "Ce", "Mo", "W", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Sn",
    # 7 Noble metals (hcp Ru -> fcc PGM -> fcc coinage)
    "Ru", "Ir", "Rh", "Pd", "Pt", "Au", "Ag",
]


def load_matrix(score_col: str = "log_EBGM") -> np.ndarray:
    df = pd.read_csv(DATA_CSV)
    sub = df[(df["method_id"] == "A_BiCM_SG") & (df["shape_cap"] == 150) & (df["eligible"])]
    if len(sub) != 351:
        raise ValueError(f"Expected 351 eligible pairs, got {len(sub)}")
    if len(set(ORDER)) != 27:
        raise ValueError("ORDER must contain 27 unique elements")
    ix = {e: i for i, e in enumerate(ORDER)}
    n = len(ORDER)
    mat = np.full((n, n), np.nan, dtype=float)
    for a, b, s in zip(sub["element_i"], sub["element_j"], sub[score_col]):
        mat[ix[a], ix[b]] = mat[ix[b], ix[a]] = float(s)
    return mat


def build_cmap():
    cmap = LinearSegmentedColormap.from_list(
        "amber_white_navy_pub",
        [
            "#7a4900",
            "#b87a14",
            "#dfb35b",
            "#f5e7c4",
            "#ffffff",
            "#cde0f2",
            "#5a9bd4",
            "#1d5fa7",
            "#072b61",
        ],
        N=256,
    )
    cmap.set_bad("#e8eaed")
    return cmap


def draw_heatmap(mat: np.ndarray, lang: str = "zh", annotated: bool = True, out_stem: str = "fig2_heatmap"):
    if lang == "zh":
        fonts = ["Microsoft YaHei", "SimHei", "Arial"]
    else:
        fonts = ["Arial", "Helvetica", "DejaVu Sans"]

    plt.rcParams.update({
        "font.sans-serif": fonts,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n = len(ORDER)
    cmap = build_cmap()
    vmax = 0.85
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)

    fig, ax = plt.subplots(figsize=(8.2, 8.6), dpi=300)
    im = ax.imshow(mat, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")

    # Subtle white gridlines between cells for crisp visual separation
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Major ticks & element symbols
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(ORDER, fontsize=8.5, fontweight="medium", color="#1a1a1a")
    ax.set_yticklabels(ORDER, fontsize=8.5, fontweight="medium", color="#1a1a1a")
    ax.tick_params(axis="x", pad=4, length=2.5, color="#555555")
    ax.tick_params(axis="y", pad=4, length=2.5, color="#555555")

    # Color-code tick labels subtly by chemical group for instant readability
    for idx, tick in enumerate(ax.get_xticklabels()):
        if idx < 7:
            tick.set_color("#2b5c3f")
        elif idx < 20:
            tick.set_color("#1f2937")
        else:
            tick.set_color("#5b2c6f")
    for idx, tick in enumerate(ax.get_yticklabels()):
        if idx < 7:
            tick.set_color("#2b5c3f")
        elif idx < 20:
            tick.set_color("#1f2937")
        else:
            tick.set_color("#5b2c6f")

    # Block boundary lines: solid at 6.5 (Nonmetals | Metals), dashed at 19.5 (Earth-abundant | Noble)
    ax.axhline(6.5, color="#111111", lw=1.35, zorder=5)
    ax.axvline(6.5, color="#111111", lw=1.35, zorder=5)
    ax.axhline(19.5, color="#333333", lw=1.0, ls=(0, (4, 2.5)), zorder=5)
    ax.axvline(19.5, color="#333333", lw=1.0, ls=(0, (4, 2.5)), zorder=5)

    # Top category header bars & text
    groups = [
        (0, 6, "#2b5c3f", "非金属 (7)" if lang == "zh" else "Nonmetals (7)"),
        (7, 19, "#1e3a5f", "非贵金属 (13)" if lang == "zh" else "Earth-Abundant Metals (13)"),
        (20, 26, "#5b2c6f", "贵金属 (7)" if lang == "zh" else "Noble Metals (7)"),
    ]
    for x0, x1, col, label in groups:
        xm = 0.5 * (x0 + x1)
        ax.plot([x0 - 0.35, x1 + 0.35], [-1.05, -1.05], color=col, lw=2.2, clip_on=False, solid_capstyle="round")
        ax.text(xm, -1.55, label, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col, clip_on=False)

    # Optional structural cluster & bridge highlights
    if annotated:
        # 1a) 3d transition-metal core cluster box (V..Cu: indices 11..17)
        rect_3d = Rectangle(
            (11 - 0.48, 11 - 0.48), 7 - 0.04, 7 - 0.04,
            fill=False, edgecolor="#08306b", lw=1.5, ls="-", zorder=6
        )
        ax.add_patch(rect_3d)
        # 1b) Post-transition Cu-Zn-Sn alloy sub-cluster (Cu..Sn: indices 17..19)
        rect_ptm = Rectangle(
            (17 - 0.46, 17 - 0.46), 3 - 0.08, 3 - 0.08,
            fill=False, edgecolor="#08306b", lw=1.2, ls=(0, (3, 2)), zorder=6
        )
        ax.add_patch(rect_ptm)
        # 2) fcc Noble metal cluster box (Ir..Ag: indices 21..26)
        rect_pm = Rectangle(
            (21 - 0.48, 21 - 0.48), 6 - 0.04, 6 - 0.04,
            fill=False, edgecolor="#4a148c", lw=1.5, ls="-", zorder=6
        )
        ax.add_patch(rect_pm)

        # Highlight top representative cross-cluster bridge cells in upper-right off-diagonal block
        # (Row in Earth-abundant 7..19, Col in Noble 20..26)
        ix = {e: i for i, e in enumerate(ORDER)}
        bridges = [("Ti", "Pt"), ("Ti", "Ru"), ("Ce", "Ru"), ("Cu", "Ag"), ("Cu", "Pd")]
        for e_ea, e_pm in bridges:
            r_i, c_j = ix[e_ea], ix[e_pm]
            # Mark both symmetric positions subtly or upper-right triangle clearly
            for rr, cc in [(r_i, c_j), (c_j, r_i)]:
                rb = Rectangle(
                    (cc - 0.44, rr - 0.44), 0.88, 0.88,
                    fill=False, edgecolor="#ffffff", lw=1.15, zorder=6
                )
                rb_outer = Rectangle(
                    (cc - 0.47, rr - 0.47), 0.94, 0.94,
                    fill=False, edgecolor="#0b4f6c", lw=0.85, zorder=7
                )
                ax.add_patch(rb)
                ax.add_patch(rb_outer)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.9)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)

    # Colorbar
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.042, pad=0.068, aspect=32, extend="both")
    cb.outline.set_edgecolor("#333333")
    cb.outline.set_linewidth(0.8)
    ticks = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=8.0, color="#333333", length=3)
    if lang == "zh":
        cb_label = "后验对数超额共现分数  log EBGM（0 = BiCM 背景随机期望；对称色阶 [−0.85, +0.85]）"
        if annotated:
            sub_note = "实线框：3d 过渡金属团簇与 fcc 贵金属团簇（虚线框：Cu–Zn–Sn 亚簇）；双层小框：跨团簇正向桥接对（Pt–Ti, Ru–Ti, Ru–Ce, Cu–Ag, Cu–Pd）"
            fig.text(0.5, 0.012, sub_note, ha="center", va="bottom", fontsize=7.3, color="#444444")
    else:
        cb_label = "Posterior log excess co-occurrence, log EBGM  (0 = BiCM null expectation; symmetric scale [−0.85, +0.85])"
        if annotated:
            sub_note = "Solid boxes: 3d TM & fcc noble-metal clusters (dashed: Cu–Zn–Sn sub-cluster); framed cells: key cross-cluster bridges (Pt–Ti, Ru–Ti, Ru–Ce, Cu–Ag, Cu–Pd)"
            fig.text(0.5, 0.012, sub_note, ha="center", va="bottom", fontsize=7.1, color="#444444")
    cb.set_label(cb_label, fontsize=8.3, labelpad=5, color="#1a1a1a")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext, dpi in [("png", 600), ("pdf", 600)]:
        out_path = OUT_DIR / f"{out_stem}.{ext}"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    # Also copy PNG into manuscript figures folder with a clean non-destructive filename
    fig.savefig(MANUSCRIPT_FIG_DIR / f"{out_stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {OUT_DIR / out_stem}.png & .pdf")


def main():
    mat = load_matrix("log_EBGM")
    draw_heatmap(mat, lang="zh", annotated=True, out_stem="fig2_clustered_heatmap_logEBGM_zh_annotated")
    draw_heatmap(mat, lang="zh", annotated=False, out_stem="fig2_clustered_heatmap_logEBGM_zh_clean")
    draw_heatmap(mat, lang="en", annotated=True, out_stem="fig2_clustered_heatmap_logEBGM_en_annotated")
    draw_heatmap(mat, lang="en", annotated=False, out_stem="fig2_clustered_heatmap_logEBGM_en_clean")


if __name__ == "__main__":
    main()
