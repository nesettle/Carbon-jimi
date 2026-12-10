# -*- coding: utf-8 -*-
"""
Publication-grade 2-panel figure for Joint Literature-Topology & Physical-Metallurgy /
Cost-Pareto Diagnostics (Chinese & English editions, 600 DPI PNG + editable Type-42 PDF).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = ROOT / "results/joint_diagnostics"
FIG_DIR = ROOT / "assets/figures_publication"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df5 = pd.read_csv(DIAG_DIR / "joint_diagnostics_5M_all_15504.csv")
fut = pd.read_csv(DIAG_DIR / "future_2025plus_5M_validation.csv")

# Strictly pure 2025+ novel 5M metallic alloys (k_X=0, excluding O and C in OOV)
def is_strict_metallic_hea(row):
    if not (row["pure_metallic_no_OX"] and row["novel_vs_all_train5M"]):
        return False
    oov = str(row["OOV"]) if pd.notna(row["OOV"]) else ""
    tokens = {t.strip() for t in oov.split(";") if t.strip() and t.strip() != "nan"}
    return ("O" not in tokens) and ("C" not in tokens)

nov11 = fut[fut.apply(is_strict_metallic_hea, axis=1)].drop_duplicates("metal_elements").copy()
print(f"Strict 2025-2026 novel metallic 5M HEAs plotted: {len(nov11)} (in SS window: {(nov11['delta_pct']<=6.6).sum()})")

# Colorblind-safe Okabe-Ito-inspired palette for the 4 Joint Archetypes
PALETTE = {
    "I_Dual_SS": "#0072B2",                # Deep sapphire blue
    "II_Segregation_SS": "#6A3D9A",        # Royal purple (rescued solid solutions)
    "III_Intermetallic_Hetero": "#D97706", # Warm amber-ochre (intermetallic / heterostructure)
    "IV_Immiscible_Warn": "#C0392B",       # Brick crimson (immiscibility / phase separation)
}

def render_figure(lang="zh"):
    if lang == "zh":
        mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
    else:
        mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.7), dpi=300)
    fig.subplots_adjust(left=0.058, right=0.985, bottom=0.145, top=0.865, wspace=0.19)

    arch_labels = {
        "zh": {
            "I_Dual_SS": "I. 文献协同 + 物理固溶双优型 (Dual-SS)",
            "II_Segregation_SS": "II. 路线分流掩蔽 + 物理固溶救回型 (Rescued-SS)",
            "III_Intermetallic_Hetero": "III. 强放热金属间 / 大尺寸差多相界面型",
            "IV_Immiscible_Warn": "IV. 正混合焓不互溶 / 相分离预警型",
        },
        "en": {
            "I_Dual_SS": "I. Dual-Validated Solid Solution (Dual-SS)",
            "II_Segregation_SS": "II. Segregation-Masked Solid Solution (Rescued-SS)",
            "III_Intermetallic_Hetero": "III. Exothermic Intermetallic / Heterostructure",
            "IV_Immiscible_Warn": "IV. Positive-Enthalpy Immiscibility Warning",
        },
    }[lang]

    # =========================================================================
    # PANEL (a): Yang-Zhang Physical Metallurgy Plane (delta vs H_mix)
    # =========================================================================
    # Shaded Yang-Zhang solid-solution window: delta in [0, 6.6], Hmix in [-15, 5]
    ss_rect = Rectangle((0.0, -15.0), 6.6, 20.0, facecolor="#EBF5FB", edgecolor="#1B4F72",
                        linewidth=1.3, linestyle="--", alpha=0.65, zorder=1)
    ax1.add_patch(ss_rect)

    # Background scatter of all 15,504 5M candidates
    plot_order = ["III_Intermetallic_Hetero", "IV_Immiscible_Warn", "II_Segregation_SS", "I_Dual_SS"]
    for arch in plot_order:
        sub = df5[df5["archetype"] == arch]
        alpha = 0.28 if arch == "I_Dual_SS" else 0.14
        sz = 11 if arch == "I_Dual_SS" else 7
        ax1.scatter(sub["delta_pct"], sub["Hmix_kJ_mol"], s=sz, c=PALETTE[arch],
                    alpha=alpha, edgecolors="none", rasterized=True, zorder=2)

    # Threshold reference lines
    ax1.axvline(6.6, color="#2C3E50", linestyle="--", linewidth=1.0, alpha=0.75, zorder=3)
    ax1.axhline(-15.0, color="#2C3E50", linestyle=":", linewidth=0.95, alpha=0.7, zorder=3)
    ax1.axhline(5.0, color="#922B21", linestyle=":", linewidth=0.95, alpha=0.7, zorder=3)

    # Region labels inside Panel (a)
    if lang == "zh":
        ax1.text(0.22, -14.5, "Yang–Zhang 固溶窗口\nδ ≤ 6.6%\n−15 ≤ ΔHmix ≤ +5",
                 fontsize=7.9, fontweight="bold", color="#154360", va="bottom", ha="left",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#AED6F1", alpha=0.92), zorder=6)
        ax1.text(16.9, 19.5, "正混合焓相分离区\n(ΔHmix > +5 kJ/mol)",
                 fontsize=8.3, color="#922B21", fontweight="bold", ha="right", va="top", zorder=6)
        ax1.text(0.35, -48.3, "强放热有序金属间化合物 / 氧化物载体强相互作用区 (ΔHmix < −15 kJ/mol 或 δ > 6.6%)",
                 fontsize=8.1, color="#9A4D00", fontweight="bold", ha="left", va="bottom", zorder=6)
    else:
        ax1.text(0.22, -14.5, "Yang–Zhang SS Window\nδ ≤ 6.6%\n−15 ≤ ΔHmix ≤ +5",
                 fontsize=7.8, fontweight="bold", color="#154360", va="bottom", ha="left",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#AED6F1", alpha=0.92), zorder=6)
        ax1.text(16.9, 19.5, "Immiscible / Spinodal Zone\n(ΔHmix > +5 kJ/mol)",
                 fontsize=8.3, color="#922B21", fontweight="bold", ha="right", va="top", zorder=6)
        ax1.text(0.35, -48.3, "Ordered Intermetallic / SMSI Heterostructure Zone (ΔHmix < −15 kJ/mol or δ > 6.6%)",
                 fontsize=8.0, color="#9A4D00", fontweight="bold", ha="left", va="bottom", zorder=6)

    # Highlight 2025-2026 novel experimental 5M HEAs as gold stars
    ax1.scatter(nov11["delta_pct"], nov11["Hmix_kJ_mol"], marker="*", s=165,
                facecolor="#FFD700", edgecolor="#1C1C1C", linewidth=0.9, zorder=8)

    # Highlight key flagship candidates from Table 3
    key_a = [
        # (formula, dx, dy, ha, va)
        ("Pt-Pd-Rh-Au-Ag",   -0.35, 1.4,  "right", "bottom"),
        ("Ni-Co-Fe-Mn-Cr",   -0.45, -1.5, "right", "top"),
        ("Ni-Fe-Pt-Mn-Cr",    2.6,  -2.4, "left",  "center"),
        ("Pt-Ti-Pd-Au-Ag",    1.8,  -4.5, "left",  "top"),
        ("Ni-Fe-Pt-Ti-Cr",    2.2,  -1.8, "left",  "center"),
        ("Pt-Pd-Au-Ce-Ag",    0.9,   4.8, "left",  "bottom"),
        ("Pt-Pd-Rh-Au-Ir",    1.8,   5.4, "left",  "bottom"),
        ("Ni-Fe-Cu-Ag-Cr",    1.8,   2.4, "left",  "bottom"),
    ]
    df5_idx = df5.set_index("metal_elements")
    for form, dx, dy, ha, va in key_a:
        r = df5_idx.loc[form]
        c = PALETTE[r["archetype"]]
        ax1.scatter([r["delta_pct"]], [r["Hmix_kJ_mol"]], marker="D", s=54,
                    facecolor=c, edgecolor="white", linewidth=1.0, zorder=9)
        ax1.annotate(
            form,
            xy=(r["delta_pct"], r["Hmix_kJ_mol"]),
            xytext=(r["delta_pct"] + dx, r["Hmix_kJ_mol"] + dy),
            fontsize=7.8, fontweight="bold", color=c, ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color=c, lw=0.85, shrinkA=0, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=10,
        )

    # Callout for the 10/11 2025-2026 stars cluster
    star_note = ("2025–2026 新报道五元高熵合金\n(10/11 落入类型 II 固溶区, p = 2.0e-4)"
                 if lang == "zh" else
                 "2025–2026 Novel 5M HEAs\n(10/11 in Archetype II SS, p = 2.0e-4)")
    ax1.annotate(
        star_note,
        xy=(4.58, -5.60), xytext=(8.0, -7.8),
        fontsize=8.0, fontweight="bold", color="#5B2C6F", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#5B2C6F", lw=1.1, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFDE7", edgecolor="#D4AC0D", lw=0.9, alpha=0.95),
        zorder=11,
    )

    ax1.set_xlim(0.0, 17.3)
    ax1.set_ylim(-50.0, 21.8)
    if lang == "zh":
        ax1.set_xlabel("原子尺寸失配度 δ (%)", fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Miedema 混合焓 ΔHmix (kJ/mol)", fontsize=10.5, fontweight="bold")
        ax1.set_title("(a) 物理冶金相态路由平面与 2025–2026 新报道高熵合金验证", fontsize=11.3, fontweight="bold", pad=10)
    else:
        ax1.set_xlabel("Atomic Size Mismatch δ (%)", fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Miedema Mixing Enthalpy ΔHmix (kJ/mol)", fontsize=10.5, fontweight="bold")
        ax1.set_title("(a) Physical-Metallurgy Phase Routing & 2025–2026 Novel HEA Validation", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)

    # =========================================================================
    # PANEL (b): Literature Synergy vs Raw-Material Cost & Exact Pareto Frontier
    # =========================================================================
    for arch in plot_order:
        sub = df5[df5["archetype"] == arch]
        alpha = 0.30 if arch == "I_Dual_SS" else 0.14
        sz = 11 if arch == "I_Dual_SS" else 7
        ax2.scatter(sub["cost_usd_kg"], sub["score_log_EBGM"], s=sz, c=PALETTE[arch],
                    alpha=alpha, edgecolors="none", rasterized=True, zorder=2)

    # Background vertical bands showing the 3 economic regimes
    ax2.axvspan(3.0, 45.0, color="#EAFAF1", alpha=0.45, zorder=0)
    ax2.axvspan(140.0, 1100.0, color="#FEF9E7", alpha=0.45, zorder=0)
    ax2.axvspan(2800.0, 160000.0, color="#FDEDEC", alpha=0.30, zorder=0)
    ax2.axhline(0.0, color="#566573", linestyle="--", linewidth=0.9, alpha=0.7, zorder=3)

    if lang == "zh":
        ax2.text(12.5, -0.86, "纯非贵金属区\n(0PM, $4–35/kg)", fontsize=8.0, color="#1E8449",
                 fontweight="bold", ha="center", va="bottom")
        ax2.text(390.0, -0.86, "含 Ag 低贵区\n($160–900/kg)", fontsize=8.0, color="#9A7D0A",
                 fontweight="bold", ha="center", va="bottom")
        ax2.text(28000.0, -0.86, "含 PGM/Au 贵金属区\n($3,000–135,000/kg)", fontsize=8.0, color="#922B21",
                 fontweight="bold", ha="center", va="bottom")
    else:
        ax2.text(12.5, -0.86, "Earth-Abundant\n(0PM, $4–35/kg)", fontsize=8.0, color="#1E8449",
                 fontweight="bold", ha="center", va="bottom")
        ax2.text(390.0, -0.86, "Ag-Containing\n($160–900/kg)", fontsize=8.0, color="#9A7D0A",
                 fontweight="bold", ha="center", va="bottom")
        ax2.text(28000.0, -0.86, "PGM/Au-Containing\n($3k–135k/kg)", fontsize=8.0, color="#922B21",
                 fontweight="bold", ha="center", va="bottom")

    # Plot exact 5M Pareto frontier staircase + vertices
    p5 = df5[df5["is_pareto_5M"]].sort_values("cost_usd_kg").reset_index(drop=True)
    ax2.step(p5["cost_usd_kg"], p5["score_log_EBGM"], where="post", color="#1C2833",
             linewidth=1.55, linestyle="-", alpha=0.88, zorder=7)
    for _, pr in p5.iterrows():
        ax2.scatter([pr["cost_usd_kg"]], [pr["score_log_EBGM"]], marker="o", s=52,
                    facecolor=PALETTE[pr["archetype"]], edgecolor="#1C2833", linewidth=1.1, zorder=8)

    # Also plot 2025-2026 novel experimental 5M HEAs on Cost-Synergy plane
    ax2.scatter(nov11["cost_usd_kg"], nov11["score_log_EBGM"], marker="*", s=140,
                facecolor="#FFD700", edgecolor="#1C1C1C", linewidth=0.85, zorder=7)

    # Annotate key Pareto knees & flagship 4NPt/4N1P candidates cleanly
    key_b = [
        # (formula, x_mult, dy, ha, va, extra_tag)
        ("Ni-Co-Fe-Mn-Cr",  1.65,  0.075, "left",  "bottom", " (#1 0PM, $14.2/kg)"),
        ("Ni-Fe-Mn-V-Cr",   2.25, -0.010, "left",  "center", " ($11.8/kg)"),
        ("Ni-Fe-Mn-Zn-Cr",  1.85, -0.075, "left",  "top",    " ($6.8/kg)"),
        ("Ni-Fe-Cu-Mn-Zn",  1.85, -0.085, "left",  "top",    " ($6.4/kg)"),
        ("Ni-Cu-Zn-Ag-Sn",  1.15,  0.045, "left",   "bottom", " ($245/kg)"),
        ("Ni-Fe-Pt-Mn-Cr",  0.65,  0.140, "right",  "bottom", " (#1 4NPt, Rescued-SS)"),
        ("Ni-Fe-Pt-Ti-Cr",  0.52, -0.095, "right", "top",    " (#2 4NPt, Pt–Ti Bridge)"),
        ("Pt-Cu-Pd-Au-Ag",  0.52,  0.015, "right", "center", ""),
        ("Pt-Ti-Pd-Au-Ag",  0.48,  0.055, "right", "bottom", ""),
        ("Pt-Pd-Rh-Au-Ag",  0.58,  0.055, "right", "bottom", " (#1 5M, $56.2k/kg)"),
    ]
    for form, x_mult, dy, ha, va, tag in key_b:
        r = df5_idx.loc[form]
        c = PALETTE[r["archetype"]]
        if not r["is_pareto_5M"]:
            ax2.scatter([r["cost_usd_kg"]], [r["score_log_EBGM"]], marker="D", s=50,
                        facecolor=c, edgecolor="white", linewidth=0.95, zorder=9)
        ax2.annotate(
            f"{form}{tag}",
            xy=(r["cost_usd_kg"], r["score_log_EBGM"]),
            xytext=(r["cost_usd_kg"] * x_mult, r["score_log_EBGM"] + dy),
            fontsize=7.6, fontweight="bold", color=c, ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color=c, lw=0.85, shrinkA=0, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="none", alpha=0.84),
            zorder=10,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(2.8, 175000.0)
    ax2.set_ylim(-0.92, 0.66)
    if lang == "zh":
        ax2.set_xlabel("等摩尔质量加权原料成本 Cost (USD/kg, 对数坐标)", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel("文献十边平均超额协同得分 mean log EBGM", fontsize=10.5, fontweight="bold")
        ax2.set_title("(b) 文献协同得分—原料成本帕累托前沿与四类机制分布", fontsize=11.3, fontweight="bold", pad=10)
    else:
        ax2.set_xlabel("Mass-Weighted Raw-Material Cost (USD/kg, log scale)", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel("10-Pair Mean Excess Synergy Score (mean log EBGM)", fontsize=10.5, fontweight="bold")
        ax2.set_title("(b) Synergy–Cost Pareto Frontier & Four Joint Archetypes", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.45)

    # Shared figure-level legend at top/bottom
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["I_Dual_SS"], markersize=8, label=arch_labels["I_Dual_SS"]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["II_Segregation_SS"], markersize=8, label=arch_labels["II_Segregation_SS"]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["III_Intermetallic_Hetero"], markersize=8, label=arch_labels["III_Intermetallic_Hetero"]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["IV_Immiscible_Warn"], markersize=8, label=arch_labels["IV_Immiscible_Warn"]),
        Line2D([0], [0], color="#1C2833", lw=1.6, marker="o", markerfacecolor="white", markeredgecolor="#1C2833", markersize=6.5,
               label="5M 成本—协同帕累托前沿 (11 个非支配解)" if lang == "zh" else "5M Cost–Synergy Pareto Frontier (11 optima)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FFD700", markeredgecolor="#1C1C1C", markersize=11.5,
               label="2025–2026 新报道纯金属五元高熵合金 (N=11)" if lang == "zh" else "2025–2026 Novel Experimental 5M HEAs (N=11)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=3, frameon=True, facecolor="#F8F9F9", edgecolor="#D5D8DC", fontsize=8.8)

    out_png = FIG_DIR / f"fig4_joint_diagnostics_pareto_{lang}.png"
    out_pdf = FIG_DIR / f"fig4_joint_diagnostics_pareto_{lang}.pdf"
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[OK] Saved {out_png} and {out_pdf}")

if __name__ == "__main__":
    render_figure("zh")
    render_figure("en")
