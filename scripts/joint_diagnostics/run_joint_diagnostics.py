# -*- coding: utf-8 -*-
"""
Joint Literature-Topology & Physical-Metallurgy / Economic Diagnostics
for Multi-Element HER Electrocatalyst Candidate Prioritization.

- Zero modification to SHA256-protected files under archive/
- Uses authoritative Miedema binary mixing enthalpies from Takeuchi & Inoue,
  Mater. Trans. 2005, 46 (12), 2817-2829 (Tables 1 & 2, verified cell-by-cell).
- Uses 12-coordinated metallic atomic radii from Miracle & Senkov, Acta Mater. 2017,
  122, 448-511 / Kittel, and VEC definitions from Guo et al., J. Appl. Phys. 2011,
  109, 103505.
- Uses 2024 annual average elemental commodity prices from U.S. Geological Survey
  (USGS), Mineral Commodity Summaries 2025 (doi:10.3133/mcs2025), strictly aligned
  with the training literature cutoff (<= 2024).
"""

import json
import math
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import gamma as sp_gamma

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
RAW_CSV = ROOT / "data/raw/元素分析数据表_含摘要.csv"
CONST_DIR = ROOT / "data/constants"
OUT_DIR = ROOT / "results/joint_diagnostics"
CONST_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

NOBLE_METALS = {"Ru", "Ir", "Rh", "Pd", "Pt", "Au", "Ag"}
NON_NOBLE_METALS = {"Ti", "Ce", "Mo", "W", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Sn"}
ALL_METALS = NOBLE_METALS | NON_NOBLE_METALS
NONMETALS = {"B", "N", "P", "S", "Se", "Te", "F"}

# ---------------------------------------------------------------------------
# 1. Elemental Physical & Economic Constants (20 Metals + 7 Nonmetals)
#    - r_A: 12-coordinated metallic radius in Angstrom (Miracle & Senkov 2017 / Kittel)
#    - r_takeuchi_A: Takeuchi & Inoue (2005) Fig. 1 atomic radius in Angstrom (for sensitivity check)
#    - VEC: Valence electron concentration (Guo et al., J. Appl. Phys. 2011, 109, 103505)
#    - molar_mass: IUPAC standard atomic weight (g/mol)
#    - price_usd_kg: USGS Mineral Commodity Summaries 2025 (2024 annual average, USD/kg elemental)
# ---------------------------------------------------------------------------
METAL_PROPS = {
    # Non-noble metals (13)
    "Ti": {"Z": 22, "noble": 0, "r_A": 1.462, "r_tk_A": 1.470, "VEC": 4,  "M": 47.867,  "price": 13.00,     "price_note": "USGS MCS 2025 Ti sponge ($13/kg)"},
    "V":  {"Z": 23, "noble": 0, "r_A": 1.316, "r_tk_A": 1.320, "VEC": 5,  "M": 50.942,  "price": 28.31,     "price_note": "USGS MCS 2025 US FeV ($12.84/lb V)"},
    "Cr": {"Z": 24, "noble": 0, "r_A": 1.249, "r_tk_A": 1.250, "VEC": 6,  "M": 51.996,  "price": 12.35,     "price_note": "USGS MCS 2025 Cr metal ($5.60/lb)"},
    "Mn": {"Z": 25, "noble": 0, "r_A": 1.350, "r_tk_A": 1.350, "VEC": 7,  "M": 54.938,  "price": 2.10,      "price_note": "Electrolytic Mn metal benchmark (~$2.10/kg; USGS ore $0.58/kg Mn)"},
    "Fe": {"Z": 26, "noble": 0, "r_A": 1.241, "r_tk_A": 1.240, "VEC": 8,  "M": 55.845,  "price": 0.45,      "price_note": "USGS MCS 2025 pig iron / melting steel benchmark ($0.45/kg)"},
    "Co": {"Z": 27, "noble": 0, "r_A": 1.251, "r_tk_A": 1.250, "VEC": 9,  "M": 58.933,  "price": 37.48,     "price_note": "USGS MCS 2025 US spot cathode ($17.00/lb)"},
    "Ni": {"Z": 28, "noble": 0, "r_A": 1.246, "r_tk_A": 1.250, "VEC": 10, "M": 58.693,  "price": 17.00,     "price_note": "USGS MCS 2025 LME cash ($17,000/t)"},
    "Cu": {"Z": 29, "noble": 0, "r_A": 1.278, "r_tk_A": 1.280, "VEC": 11, "M": 63.546,  "price": 9.26,      "price_note": "USGS MCS 2025 COMEX high-grade ($4.20/lb)"},
    "Zn": {"Z": 30, "noble": 0, "r_A": 1.395, "r_tk_A": 1.330, "VEC": 12, "M": 65.380,  "price": 2.78,      "price_note": "USGS MCS 2025 LME cash SHG ($1.26/lb)"},
    "Mo": {"Z": 42, "noble": 0, "r_A": 1.363, "r_tk_A": 1.360, "VEC": 6,  "M": 95.950,  "price": 47.00,     "price_note": "USGS MCS 2025 Mo content in MoO3 ($47/kg)"},
    "Sn": {"Z": 50, "noble": 0, "r_A": 1.545, "r_tk_A": 1.510, "VEC": 4,  "M": 118.710, "price": 30.86,     "price_note": "USGS MCS 2025 LME cash refined ($14.00/lb)"},
    "Ce": {"Z": 58, "noble": 0, "r_A": 1.825, "r_tk_A": 1.830, "VEC": 3,  "M": 140.116, "price": 5.00,      "price_note": "USGS MCS 2025 Ce/La mischmetal ($5.00/kg)"},
    "W":  {"Z": 74, "noble": 0, "r_A": 1.371, "r_tk_A": 1.370, "VEC": 6,  "M": 183.840, "price": 31.53,     "price_note": "USGS MCS 2025 WO3 Rotterdam ($250/mtu / 7.93 kg W)"},
    # Noble metals (7) - 1 troy oz = 0.0311034768 kg
    "Ru": {"Z": 44, "noble": 1, "r_A": 1.338, "r_tk_A": 1.330, "VEC": 8,  "M": 101.070, "price": 14146.33,  "price_note": "USGS MCS 2025 Engelhard ($440/troy oz)"},
    "Rh": {"Z": 45, "noble": 1, "r_A": 1.345, "r_tk_A": 1.340, "VEC": 9,  "M": 102.906, "price": 147893.44, "price_note": "USGS MCS 2025 Engelhard ($4,600/troy oz)"},
    "Pd": {"Z": 46, "noble": 1, "r_A": 1.375, "r_tk_A": 1.370, "VEC": 10, "M": 106.420, "price": 31507.73,  "price_note": "USGS MCS 2025 Engelhard ($980/troy oz)"},
    "Ag": {"Z": 47, "noble": 1, "r_A": 1.445, "r_tk_A": 1.440, "VEC": 11, "M": 107.868, "price": 890.58,    "price_note": "USGS MCS 2025 bullion ($27.70/troy oz)"},
    "Ir": {"Z": 77, "noble": 1, "r_A": 1.357, "r_tk_A": 1.350, "VEC": 9,  "M": 192.217, "price": 154323.62, "price_note": "USGS MCS 2025 Engelhard ($4,800/troy oz)"},
    "Pt": {"Z": 78, "noble": 1, "r_A": 1.387, "r_tk_A": 1.390, "VEC": 10, "M": 195.084, "price": 30543.21,  "price_note": "USGS MCS 2025 Engelhard ($950/troy oz)"},
    "Au": {"Z": 79, "noble": 1, "r_A": 1.442, "r_tk_A": 1.440, "VEC": 11, "M": 196.967, "price": 77161.81,  "price_note": "USGS MCS 2025 Engelhard ($2,400/troy oz)"},
}

NONMETAL_PROPS = {
    "B":  {"Z": 5,  "M": 10.810,  "price": 5.00,  "price_note": "USGS MCS 2025 borates/boric precursor eq."},
    "N":  {"Z": 7,  "M": 14.007,  "price": 0.59,  "price_note": "USGS MCS 2025 fixed N in NH3 ($440/short ton)"},
    "F":  {"Z": 9,  "M": 18.998,  "price": 1.80,  "price_note": "USGS MCS 2025 anhydrous HF / acid-grade CaF2 eq."},
    "P":  {"Z": 15, "M": 30.974,  "price": 3.80,  "price_note": "Industrial yellow phosphorus benchmark"},
    "S":  {"Z": 16, "M": 32.060,  "price": 0.05,  "price_note": "USGS MCS 2025 elemental sulfur ($50/t)"},
    "Se": {"Z": 34, "M": 78.971,  "price": 24.00, "price_note": "USGS MCS 2025 refined Se ($24/kg)"},
    "Te": {"Z": 52, "M": 127.600, "price": 75.00, "price_note": "USGS MCS 2025 refined Te ($75/kg)"},
}

# ---------------------------------------------------------------------------
# 2. Complete 190-pair Miedema Binary Mixing Enthalpy Matrix (kJ/mol)
#    Directly transcribed & verified from Takeuchi & Inoue (2005) Tables 1 & 2.
# ---------------------------------------------------------------------------
HMIX_RAW = {
    # Block A: Upper-right triangle of Table 2 (Z = 22..45: Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Mo, Ru, Rh)
    ("Ti", "V"): -2,   ("Ti", "Cr"): -7,  ("Ti", "Mn"): -8,  ("Ti", "Fe"): -17, ("Ti", "Co"): -28,
    ("Ti", "Ni"): -35, ("Ti", "Cu"): -9,  ("Ti", "Zn"): -15, ("Ti", "Mo"): -4,  ("Ti", "Ru"): -43, ("Ti", "Rh"): -52,

    ("V", "Cr"): -2,   ("V", "Mn"): -1,   ("V", "Fe"): -7,   ("V", "Co"): -14,  ("V", "Ni"): -18,
    ("V", "Cu"): 5,    ("V", "Zn"): -2,   ("V", "Mo"): 0,    ("V", "Ru"): -25,  ("V", "Rh"): -29,

    ("Cr", "Mn"): 2,   ("Cr", "Fe"): -1,  ("Cr", "Co"): -4,  ("Cr", "Ni"): -7,  ("Cr", "Cu"): 12,
    ("Cr", "Zn"): 5,   ("Cr", "Mo"): 0,   ("Cr", "Ru"): -12, ("Cr", "Rh"): -13,

    ("Mn", "Fe"): 0,   ("Mn", "Co"): -5,  ("Mn", "Ni"): -8,  ("Mn", "Cu"): 4,   ("Mn", "Zn"): -6,
    ("Mn", "Mo"): 5,   ("Mn", "Ru"): -11, ("Mn", "Rh"): -16,

    ("Fe", "Co"): -1,  ("Fe", "Ni"): -2,  ("Fe", "Cu"): 13,  ("Fe", "Zn"): 4,   ("Fe", "Mo"): -2,
    ("Fe", "Ru"): -5,  ("Fe", "Rh"): -5,

    ("Co", "Ni"): 0,   ("Co", "Cu"): 6,   ("Co", "Zn"): -5,  ("Co", "Mo"): -5,  ("Co", "Ru"): -1,  ("Co", "Rh"): -2,

    ("Ni", "Cu"): 4,   ("Ni", "Zn"): -9,  ("Ni", "Mo"): -7,  ("Ni", "Ru"): 0,   ("Ni", "Rh"): -1,

    ("Cu", "Zn"): 1,   ("Cu", "Mo"): 19,  ("Cu", "Ru"): 7,   ("Cu", "Rh"): -2,

    ("Zn", "Mo"): 12,  ("Zn", "Ru"): -5,  ("Zn", "Rh"): -17,

    ("Mo", "Ru"): -14, ("Mo", "Rh"): -15,

    ("Ru", "Rh"): 1,

    # Block B: Table 1 (rows Z = 46..79 vs cols Z = 22..46)
    # Row 46 Pd
    ("Pd", "Ti"): -65, ("Pd", "V"): -35,  ("Pd", "Cr"): -15, ("Pd", "Mn"): -23, ("Pd", "Fe"): -4,
    ("Pd", "Co"): -1,  ("Pd", "Ni"): 0,   ("Pd", "Cu"): -14, ("Pd", "Zn"): -33, ("Pd", "Mo"): -15,
    ("Pd", "Ru"): 6,   ("Pd", "Rh"): 2,

    # Row 47 Ag
    ("Ag", "Ti"): -2,  ("Ag", "V"): 17,   ("Ag", "Cr"): 27,  ("Ag", "Mn"): 13,  ("Ag", "Fe"): 28,
    ("Ag", "Co"): 19,  ("Ag", "Ni"): 15,  ("Ag", "Cu"): 2,   ("Ag", "Zn"): -4,  ("Ag", "Mo"): 37,
    ("Ag", "Ru"): 23,  ("Ag", "Rh"): 10,  ("Ag", "Pd"): -7,

    # Row 50 Sn
    ("Sn", "Ti"): -21, ("Sn", "V"): -1,   ("Sn", "Cr"): 10,  ("Sn", "Mn"): -7,  ("Sn", "Fe"): 11,
    ("Sn", "Co"): 0,   ("Sn", "Ni"): -4,  ("Sn", "Cu"): 7,   ("Sn", "Zn"): 1,   ("Sn", "Mo"): 20,
    ("Sn", "Ru"): 4,   ("Sn", "Rh"): -13, ("Sn", "Pd"): -34,

    # Row 58 Ce
    ("Ce", "Ti"): 18,  ("Ce", "V"): 20,   ("Ce", "Cr"): 15,  ("Ce", "Mn"): 1,   ("Ce", "Fe"): 3,
    ("Ce", "Co"): -18, ("Ce", "Ni"): -28, ("Ce", "Cu"): -21, ("Ce", "Zn"): -31, ("Ce", "Mo"): 29,
    ("Ce", "Ru"): -30, ("Ce", "Rh"): -52, ("Ce", "Pd"): -83,

    # Row 74 W
    ("W", "Ti"): -6,   ("W", "V"): -1,    ("W", "Cr"): 1,    ("W", "Mn"): 6,    ("W", "Fe"): 0,
    ("W", "Co"): -1,   ("W", "Ni"): -3,   ("W", "Cu"): 22,   ("W", "Zn"): 15,   ("W", "Mo"): 0,
    ("W", "Ru"): -10,  ("W", "Rh"): -9,   ("W", "Pd"): -6,

    # Row 77 Ir
    ("Ir", "Ti"): -57, ("Ir", "V"): -34,  ("Ir", "Cr"): -18, ("Ir", "Mn"): -18, ("Ir", "Fe"): -9,
    ("Ir", "Co"): -3,  ("Ir", "Ni"): -2,  ("Ir", "Cu"): 0,   ("Ir", "Zn"): -13, ("Ir", "Mo"): -21,
    ("Ir", "Ru"): -1,  ("Ir", "Rh"): 1,   ("Ir", "Pd"): 6,

    # Row 78 Pt
    ("Pt", "Ti"): -74, ("Pt", "V"): -45,  ("Pt", "Cr"): -24, ("Pt", "Mn"): -28, ("Pt", "Fe"): -13,
    ("Pt", "Co"): -7,  ("Pt", "Ni"): -5,  ("Pt", "Cu"): -12, ("Pt", "Zn"): -29, ("Pt", "Mo"): -28,
    ("Pt", "Ru"): -1,  ("Pt", "Rh"): -2,  ("Pt", "Pd"): 2,

    # Row 79 Au
    ("Au", "Ti"): -47, ("Au", "V"): -19,  ("Au", "Cr"): 0,   ("Au", "Mn"): -11, ("Au", "Fe"): 8,
    ("Au", "Co"): 7,   ("Au", "Ni"): 7,   ("Au", "Cu"): -9,  ("Au", "Zn"): -16, ("Au", "Mo"): 3,
    ("Au", "Ru"): 15,  ("Au", "Rh"): 7,   ("Au", "Pd"): 0,

    # Block C: Lower-left triangle of Table 2 (among Z = 47, 50, 58, 74, 77, 78, 79)
    ("Sn", "Ag"): -3,
    ("Ce", "Ag"): -30, ("Ce", "Sn"): -52,
    ("W",  "Ag"): 43,  ("W",  "Sn"): 27,  ("W",  "Ce"): 29,
    ("Ir", "Ag"): 16,  ("Ir", "Sn"): -5,  ("Ir", "Ce"): -50, ("Ir", "W"): -16,
    ("Pt", "Ag"): -1,  ("Pt", "Sn"): -25, ("Pt", "Ce"): -81, ("Pt", "W"): -20, ("Pt", "Ir"): 0,
    ("Au", "Ag"): -6,  ("Au", "Sn"): -10, ("Au", "Ce"): -73, ("Au", "W"): 12,  ("Au", "Ir"): 13, ("Au", "Pt"): 4,
}

# Build symmetric lookup & assert all 190 pairs exist
HMIX = {}
for (u, v), val in HMIX_RAW.items():
    assert (u, v) not in HMIX and (v, u) not in HMIX, f"Duplicate pair: {u}-{v}"
    HMIX[(u, v)] = float(val)
    HMIX[(v, u)] = float(val)

metals_sorted_Z = [m for m, _ in sorted(METAL_PROPS.items(), key=lambda kv: kv[1]["Z"])]
assert len(metals_sorted_Z) == 20
for u, v in combinations(metals_sorted_Z, 2):
    assert (u, v) in HMIX, f"Missing Miedema Hmix for ({u}, {v})"
assert len(HMIX) == 380, f"Expected 380 directed entries (190 pairs), got {len(HMIX)}"
print(f"[OK] Verified complete 190-pair Miedema H_mix matrix across 20 metals: {metals_sorted_Z}")

# Save elemental constants table & 20x20 Miedema matrix for SI
elem_rows = []
for m in metals_sorted_Z:
    d = METAL_PROPS[m]
    elem_rows.append({
        "element": m, "Z": d["Z"], "group_kind": "noble_metal" if d["noble"] else "non_noble_metal",
        "r_metallic_A": d["r_A"], "r_takeuchi_A": d["r_tk_A"], "VEC": d["VEC"],
        "molar_mass_g_mol": d["M"], "price_usd_kg": d["price"], "price_source": d["price_note"],
    })
for x, d in sorted(NONMETAL_PROPS.items(), key=lambda kv: kv[1]["Z"]):
    elem_rows.append({
        "element": x, "Z": d["Z"], "group_kind": "nonmetal",
        "r_metallic_A": np.nan, "r_takeuchi_A": np.nan, "VEC": np.nan,
        "molar_mass_g_mol": d["M"], "price_usd_kg": d["price"], "price_source": d["price_note"],
    })
pd.DataFrame(elem_rows).to_csv(CONST_DIR / "element_physical_economic_constants.csv", index=False, encoding="utf-8-sig")

hmix_mat = pd.DataFrame(0.0, index=metals_sorted_Z, columns=metals_sorted_Z)
for u, v in combinations(metals_sorted_Z, 2):
    hmix_mat.loc[u, v] = HMIX[(u, v)]
    hmix_mat.loc[v, u] = HMIX[(u, v)]
hmix_mat.to_csv(CONST_DIR / "miedema_hmix_20metals_takeuchi2005.csv", encoding="utf-8-sig")

# Sanity check on Cantor alloy CrMnFeCoNi
def calc_5m_descriptors(metals):
    c = 0.2
    rs = np.array([METAL_PROPS[m]["r_A"] for m in metals])
    r_bar = rs.mean()
    delta_pct = 100.0 * np.sqrt(np.mean((1.0 - rs / r_bar) ** 2))

    rs_tk = np.array([METAL_PROPS[m]["r_tk_A"] for m in metals])
    delta_tk_pct = 100.0 * np.sqrt(np.mean((1.0 - rs_tk / rs_tk.mean()) ** 2))

    pair_h = [HMIX[(u, v)] for u, v in combinations(metals, 2)]
    hmix = 0.16 * sum(pair_h)  # 4 * (1/5)*(1/5) = 4/25 = 0.16
    hmix_max_pair = max(pair_h)
    hmix_min_pair = min(pair_h)

    vec = np.mean([METAL_PROPS[m]["VEC"] for m in metals])
    masses = np.array([METAL_PROPS[m]["M"] for m in metals])
    prices = np.array([METAL_PROPS[m]["price"] for m in metals])
    weights = masses / masses.sum()
    cost_usd_kg = float(np.sum(weights * prices))
    return {
        "delta_pct": delta_pct,
        "delta_tk_pct": delta_tk_pct,
        "Hmix_kJ_mol": hmix,
        "Hmix_min_pair": hmix_min_pair,
        "Hmix_max_pair": hmix_max_pair,
        "VEC": vec,
        "cost_usd_kg": cost_usd_kg,
        "log10_cost": math.log10(cost_usd_kg),
    }

cantor = calc_5m_descriptors(["Cr", "Mn", "Fe", "Co", "Ni"])
print(f"[Sanity Check] Cantor alloy CrMnFeCoNi: delta={cantor['delta_pct']:.2f}%, "
      f"Hmix={cantor['Hmix_kJ_mol']:.2f} kJ/mol, VEC={cantor['VEC']:.2f}, Cost=${cantor['cost_usd_kg']:.2f}/kg")

# ---------------------------------------------------------------------------
# 3. Load Literature Pairwise Scores & Compute Exact Posterior Quantiles
# ---------------------------------------------------------------------------
fit_df = pd.read_csv(RES_DIR / "fit_summary_train.csv")
# Row for A_BiCM_SG at amax=150 (first block of single/double is BiCM, let's check prior_ref in pair_scores)
ps_all = pd.read_csv(RES_DIR / "pair_scores_train_long.csv")
ps = ps_all[(ps_all["method_id"] == "A_BiCM_SG") & (ps_all["shape_cap"] == 150)].copy()
assert len(ps) == 351, f"Expected 351 pairs, got {len(ps)}"

# Verify exact a0, b0 from fit_summary_train against ps log_EB05
a0 = float(fit_df.iloc[1]["a"])
b0 = float(fit_df.iloc[1]["b"])
check_eb05 = np.log(sp_gamma.ppf(0.05, a=a0 + ps["C_train"].values, scale=1.0 / (b0 + ps["E_train"].values)))
max_diff_eb05 = float(np.max(np.abs(check_eb05 - ps["log_EB05"].values)))
print(f"[OK] Verified prior a0={a0:.6f}, b0={b0:.6f}; max |recomputed log_EB05 - stored| = {max_diff_eb05:.2e}")
assert max_diff_eb05 < 1e-9

ps["log_EB95"] = np.log(sp_gamma.ppf(0.95, a=a0 + ps["C_train"].values, scale=1.0 / (b0 + ps["E_train"].values)))

pair_lookup = {}
for row in ps.itertuples(index=False):
    u, v = row.element_i, row.element_j
    info = {
        "pair_id": int(row.pair_id),
        "pair_label": f"{u}-{v}",
        "C_train": int(row.C_train),
        "E_train": float(row.E_train),
        "log_EBGM": float(row.log_EBGM),
        "log_EB05": float(row.log_EB05),
        "log_EB95": float(row.log_EB95),
    }
    pair_lookup[(u, v)] = info
    pair_lookup[(v, u)] = info

# ---------------------------------------------------------------------------
# 4. Graph Connectivity Helper on 5-Node Positive-Synergy Subgraph G+(S)
# ---------------------------------------------------------------------------
def analyze_lit_topology(elems):
    """Analyze 10-pair literature statistics and positive-edge graph topology."""
    n = len(elems)
    adj = {e: [] for e in elems}
    ebgms, eb05s, eb95s, c_vals = [], [], [], []
    weakest_ebgm = (1e9, "")
    weakest_eb95 = (1e9, "")

    for u, v in combinations(elems, 2):
        info = pair_lookup[(u, v)]
        g, q05, q95, c = info["log_EBGM"], info["log_EB05"], info["log_EB95"], info["C_train"]
        ebgms.append(g)
        eb05s.append(q05)
        eb95s.append(q95)
        c_vals.append(c)
        if g < weakest_ebgm[0]:
            weakest_ebgm = (g, f"{u}-{v}")
        if q95 < weakest_eb95[0]:
            weakest_eb95 = (q95, f"{u}-{v}")
        if g > 0.0:
            adj[u].append(v)
            adj[v].append(u)

    pos_degrees = {e: len(adj[e]) for e in elems}
    min_pos_deg = min(pos_degrees.values())
    isolated_nodes = [e for e, d in pos_degrees.items() if d == 0]

    # Connected components of G+
    visited = set()
    n_comp = 0
    for e in elems:
        if e not in visited:
            n_comp += 1
            stack = [e]
            visited.add(e)
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)

    return {
        "score_log_EBGM": float(np.mean(ebgms)),
        "score_log_EB05": float(np.mean(eb05s)),
        "min_log_EBGM": weakest_ebgm[0],
        "weakest_pair_EBGM": weakest_ebgm[1],
        "min_log_EB95": weakest_eb95[0],
        "weakest_pair_EB95": weakest_eb95[1],
        "n_pos_edges": int(sum(x > 0.0 for x in ebgms)),
        "n_repulse_EB95": int(sum(x < 0.0 for x in eb95s)),
        "n_zero_C": int(sum(c == 0 for c in c_vals)),
        "min_C_train": int(min(c_vals)),
        "min_pos_deg": int(min_pos_deg),
        "n_pos_components": int(n_comp),
        "isolated_elements": ";".join(isolated_nodes) if isolated_nodes else "",
    }

# ---------------------------------------------------------------------------
# 5. Evaluate All 15,504 5M Candidates & Sub-tasks (0PM, 4N1P, 4NPt)
# ---------------------------------------------------------------------------
r5_orig = pd.read_csv(RES_DIR / "rankings/5M/A_BiCM_SG_cap150_logEBGM.csv")

rows_5m = []
for row in r5_orig.itertuples(index=False):
    metals = [m.strip() for m in str(row.metal_elements).replace(";", "-").split("-") if m.strip()]
    assert len(metals) == 5
    metal_label = "-".join(metals)
    n_noble = sum(m in NOBLE_METALS for m in metals)
    has_pt = "Pt" in metals

    lit = analyze_lit_topology(metals)
    # Cross-check against stored score_log_mean
    assert abs(lit["score_log_EBGM"] - row.score_log_mean) < 1e-9

    phys = calc_5m_descriptors(metals)

    # Solid-solution thermodynamic window (Yang & Zhang 2012):
    # delta <= 6.6% AND -15 <= Hmix <= +5 kJ/mol
    is_ss = (phys["delta_pct"] <= 6.6) and (-15.0 <= phys["Hmix_kJ_mol"] <= 5.0)
    is_ss_tk = (phys["delta_tk_pct"] <= 6.6) and (-15.0 <= phys["Hmix_kJ_mol"] <= 5.0)

    # Crystal lattice tendency (Guo et al. 2011) when in SS window (or nominal VEC class)
    if phys["VEC"] >= 8.0:
        vec_class = "FCC"
    elif phys["VEC"] >= 6.87:
        vec_class = "FCC+BCC"
    else:
        vec_class = "BCC"

    # Four mutually exclusive, exhaustive joint archetypes:
    if is_ss:
        if lit["n_pos_components"] == 1 and lit["n_repulse_EB95"] == 0:
            archetype = "I_Dual_SS"
        else:
            archetype = "II_Segregation_SS"
    else:
        if phys["Hmix_kJ_mol"] > 5.0 or (phys["Hmix_kJ_mol"] > 0.0 and phys["Hmix_max_pair"] >= 15.0):
            archetype = "IV_Immiscible_Warn"
        else:
            archetype = "III_Intermetallic_Hetero"

    iii_sub = ""
    if archetype == "III_Intermetallic_Hetero":
        iii_sub = "IIIa_Bridge_Anchored" if lit["n_pos_components"] == 1 else "IIIb_Unbridged_Multiphase"

    rows_5m.append({
        "candidate_id": str(row.candidate_id),
        "metal_elements": metal_label,
        "metal_key": ";".join(sorted(metals)),
        "n_noble": n_noble,
        "is_0PM": (n_noble == 0),
        "is_4N1P": (n_noble == 1),
        "is_4NPt": (n_noble == 1 and has_pt),
        "rank_5M_EBGM": int(row.display_order),
        **lit,
        **phys,
        "is_YangZhang_SS": is_ss,
        "is_YangZhang_SS_tk": is_ss_tk,
        "VEC_structure": vec_class,
        "archetype": archetype,
        "archetype_detail": iii_sub if iii_sub else archetype,
    })

df5 = pd.DataFrame(rows_5m).sort_values("rank_5M_EBGM").reset_index(drop=True)

# Add sub-task ranks (both EBGM and EB05)
df5["rank_5M_EB05"] = df5["score_log_EB05"].rank(ascending=False, method="min").astype(int)
for col_flag, rk_ebgm, rk_eb05 in [
    ("is_0PM", "rank_0PM_EBGM", "rank_0PM_EB05"),
    ("is_4N1P", "rank_4N1P_EBGM", "rank_4N1P_EB05"),
    ("is_4NPt", "rank_4NPt_EBGM", "rank_4NPt_EB05"),
]:
    sub_idx = df5[df5[col_flag]].index
    df5[rk_ebgm] = np.nan
    df5.loc[sub_idx, rk_ebgm] = np.arange(1, len(sub_idx) + 1)
    df5[rk_eb05] = np.nan
    df5.loc[sub_idx, rk_eb05] = df5.loc[sub_idx, "score_log_EB05"].rank(ascending=False, method="min")

# Compute Pareto frontier flag on (maximize score_log_EBGM, minimize cost_usd_kg)
def compute_pareto_mask(df_sub, score_col="score_log_EBGM", cost_col="cost_usd_kg"):
    # Sort by cost ascending, then score descending
    order = df_sub.sort_values([cost_col, score_col], ascending=[True, False]).index
    best_score = -1e18
    pareto_idx = []
    for idx in order:
        sc = df_sub.loc[idx, score_col]
        if sc > best_score + 1e-12:
            pareto_idx.append(idx)
            best_score = sc
    mask = pd.Series(False, index=df_sub.index)
    mask.loc[pareto_idx] = True
    return mask

df5["is_pareto_5M"] = compute_pareto_mask(df5)
df5.to_csv(OUT_DIR / "joint_diagnostics_5M_all_15504.csv", index=False, encoding="utf-8-sig")
print(f"[OK] Saved full 15,504 5M joint diagnostics table (Pareto points={df5['is_pareto_5M'].sum()}).")

# ---------------------------------------------------------------------------
# 6. Evaluate All 33,915 4M1X Candidates (Literature Topology + Raw-Material Cost)
# ---------------------------------------------------------------------------
r4_orig = pd.read_csv(RES_DIR / "rankings/4M1X/A_BiCM_SG_cap150_logEBGM.csv")
rows_4m1x = []
for row in r4_orig.itertuples(index=False):
    metals = [m.strip() for m in str(row.metal_elements).replace(";", "-").split("-") if m.strip()]
    x_elem = str(row.nonmetal_element).strip()
    elems = metals + [x_elem]
    n_noble = sum(m in NOBLE_METALS for m in metals)

    lit = analyze_lit_topology(elems)
    assert abs(lit["score_log_EBGM"] - row.score_log_mean) < 1e-9

    masses = np.array([METAL_PROPS[m]["M"] for m in metals] + [NONMETAL_PROPS[x_elem]["M"]])
    prices = np.array([METAL_PROPS[m]["price"] for m in metals] + [NONMETAL_PROPS[x_elem]["price"]])
    cost_usd_kg = float(np.sum((masses / masses.sum()) * prices))

    rows_4m1x.append({
        "candidate_id": str(row.candidate_id),
        "formula_label": f"{'-'.join(metals)} + {x_elem}",
        "metal_elements": "-".join(metals),
        "nonmetal_element": x_elem,
        "m4x_key": ";".join(sorted(metals)) + "+" + x_elem,
        "n_noble": n_noble,
        "is_0PM_4M1X": (n_noble == 0),
        "rank_4M1X_EBGM": int(row.display_order),
        **lit,
        "cost_usd_kg": cost_usd_kg,
        "log10_cost": math.log10(cost_usd_kg),
    })

df4 = pd.DataFrame(rows_4m1x).sort_values("rank_4M1X_EBGM").reset_index(drop=True)
df4["is_pareto_4M1X"] = compute_pareto_mask(df4)
df4.to_csv(OUT_DIR / "joint_diagnostics_4M1X_all_33915.csv", index=False, encoding="utf-8-sig")
print(f"[OK] Saved full 33,915 4M1X joint diagnostics table (Pareto points={df4['is_pareto_4M1X'].sum()}).")

# ---------------------------------------------------------------------------
# 7. Print Comprehensive Summary Statistics Across Tasks & Top-100 Lists
# ---------------------------------------------------------------------------
tasks = [
    ("5M (All 5-Metal)", df5),
    ("0PM (Earth-Abundant 5M)", df5[df5["is_0PM"]].copy()),
    ("4N1P (4 Non-noble + 1 Noble)", df5[df5["is_4N1P"]].copy()),
    ("4NPt (4 Non-noble + Pt)", df5[df5["is_4NPt"]].copy()),
]

print("\n================ ARCHETYPE DISTRIBUTION (FULL SPACE vs TOP-100) ================")
summary_rows = []
for name, sub in tasks:
    sub = sub.sort_values("score_log_EBGM", ascending=False).reset_index(drop=True)
    top100 = sub.head(100)
    print(f"\n--- {name} (N={len(sub)}) ---")
    for arch in ["I_Dual_SS", "II_Segregation_SS", "III_Intermetallic_Hetero", "IV_Immiscible_Warn"]:
        c_all = int((sub["archetype"] == arch).sum())
        c_top = int((top100["archetype"] == arch).sum())
        print(f"  {arch:26s}: Full = {c_all:5d} ({100*c_all/len(sub):5.1f}%) | Top-100 = {c_top:3d}%")
        summary_rows.append({
            "task": name, "N_total": len(sub), "archetype": arch,
            "count_full": c_all, "pct_full": 100 * c_all / len(sub),
            "count_top100": c_top, "pct_top100": float(c_top),
        })
    # Compare naive hard filters vs our joint diagnostics in Top-100
    n_naive_pos = int((top100["min_log_EBGM"] >= 0).sum())
    n_c_ge_1 = int((top100["min_C_train"] >= 1).sum())
    n_eb95_pos = int((top100["n_repulse_EB95"] == 0).sum())
    n_span = int((top100["n_pos_components"] == 1).sum())
    print(f"  [Top-100 Filter Comparison] min_logEBGM>=0: {n_naive_pos}/100 | min_C>=1: {n_c_ge_1}/100 | "
          f"min_logEB95>=0: {n_eb95_pos}/100 | G+ connected (no 4+1 hitchhiker): {n_span}/100")

pd.DataFrame(summary_rows).to_csv(OUT_DIR / "archetype_distribution_summary.csv", index=False, encoding="utf-8-sig")

print("\n================ TOP CANDIDATES & ARCHETYPE REPRESENTATIVES BY TASK ================")
for name, sub in tasks:
    sub = sub.sort_values("score_log_EBGM", ascending=False).reset_index(drop=True)
    print(f"\n*** {name} — Top 8 Overall ***")
    cols = ["metal_elements", "score_log_EBGM", "weakest_pair_EBGM", "min_log_EBGM", "min_log_EB95",
            "n_pos_components", "delta_pct", "Hmix_kJ_mol", "VEC", "VEC_structure", "cost_usd_kg", "archetype_detail"]
    print(sub[cols].head(8).to_string(index=True))
    print(f"*** {name} — #1 Representative of Each Archetype ***")
    for arch in ["I_Dual_SS", "II_Segregation_SS", "III_Intermetallic_Hetero", "IV_Immiscible_Warn"]:
        m_sub = sub[sub["archetype"] == arch]
        if len(m_sub) > 0:
            r0 = m_sub.iloc[0]
            rk = int(m_sub.index[0]) + 1
            print(f"  [{arch}] Rank #{rk}: {r0['metal_elements']} | logEBGM={r0['score_log_EBGM']:.3f} "
                  f"| weak={r0['weakest_pair_EBGM']}({r0['min_log_EBGM']:.3f}, EB95={r0['min_log_EB95']:.3f}) "
                  f"| comp={r0['n_pos_components']} | delta={r0['delta_pct']:.2f}% | Hmix={r0['Hmix_kJ_mol']:.2f} "
                  f"| VEC={r0['VEC']:.2f}({r0['VEC_structure']}) | Cost=${r0['cost_usd_kg']:.1f}/kg")
        else:
            print(f"  [{arch}] None in {name}")

# ---------------------------------------------------------------------------
# 8. Check 2025+ Newly Reported 5-Metal Combinations in Future Test Window
#    and Print 5M & 4M1X Cost-Synergy Pareto Frontiers!
# ---------------------------------------------------------------------------
print("\n================ 5M PARETO FRONTIER (MAX log_EBGM vs MIN Cost) ================")
p5 = df5[df5["is_pareto_5M"]].sort_values("cost_usd_kg").reset_index(drop=True)
p_cols = ["rank_5M_EBGM", "metal_elements", "n_noble", "score_log_EBGM", "weakest_pair_EBGM",
          "min_log_EBGM", "min_log_EB95", "delta_pct", "Hmix_kJ_mol", "VEC", "VEC_structure",
          "cost_usd_kg", "archetype_detail"]
print(p5[p_cols].to_string(index=True))
p5.to_csv(OUT_DIR / "pareto_frontier_5M.csv", index=False, encoding="utf-8-sig")

print("\n================ 4M1X PARETO FRONTIER (MAX log_EBGM vs MIN Cost) ================")
p4 = df4[df4["is_pareto_4M1X"]].sort_values("cost_usd_kg").reset_index(drop=True)
p4_cols = ["rank_4M1X_EBGM", "formula_label", "n_noble", "score_log_EBGM", "weakest_pair_EBGM",
           "min_log_EBGM", "min_log_EB95", "n_pos_components", "cost_usd_kg"]
print(p4[p4_cols].to_string(index=True))
p4.to_csv(OUT_DIR / "pareto_frontier_4M1X.csv", index=False, encoding="utf-8-sig")

# Match 2025+ newly reported pure 5M alloy records (k_M == 5, k_X == 0, no O in out-of-vocab)
raw_df = pd.read_csv(RAW_CSV)
metal_cols = [f"元素_{m}" for m in metals_sorted_Z]

def get_5m_key(r):
    ms = [m for m in metals_sorted_Z if int(r[f"元素_{m}"]) == 1]
    return ";".join(sorted(ms)) if len(ms) == 5 else ""

train_5m_records = raw_df[(raw_df["数据分组"] == "训练_≤2024") & (raw_df["建模金属数"] == 5)].copy()
train_5m_keys_all = set(train_5m_records.apply(get_5m_key, axis=1))
train_5m_pure_keys = set(
    train_5m_records[train_5m_records["建模非金属数"] == 0].apply(get_5m_key, axis=1)
)

fut_5m = raw_df[(raw_df["数据分组"] == "评价_2025+") & (raw_df["建模金属数"] == 5)].copy()
fut_5m["metal_key"] = fut_5m.apply(get_5m_key, axis=1)

df5_by_key = df5.set_index("metal_key")
fut_rows = []
for _, r in fut_5m.iterrows():
    mk = r["metal_key"]
    d5 = df5_by_key.loc[mk]
    oov = str(r["词表外元素_不入X"]) if pd.notna(r["词表外元素_不入X"]) else ""
    kx = int(r["建模非金属数"])
    is_pure_metallic = (kx == 0) and ("O" not in oov.split(";"))
    novel_all = (mk not in train_5m_keys_all)
    novel_pure = (mk not in train_5m_pure_keys)
    fut_rows.append({
        "年份": int(r["年份"]),
        "DOI": r["DOI"],
        "metal_elements": d5["metal_elements"],
        "n_noble": int(d5["n_noble"]),
        "k_X": kx,
        "OOV": oov,
        "pure_metallic_no_OX": is_pure_metallic,
        "novel_vs_all_train5M": novel_all,
        "rank_5M_EBGM": int(d5["rank_5M_EBGM"]),
        "pct_5M_EBGM": 100.0 * int(d5["rank_5M_EBGM"]) / len(df5),
        "rank_5M_EB05": int(d5["rank_5M_EB05"]),
        "pct_5M_EB05": 100.0 * int(d5["rank_5M_EB05"]) / len(df5),
        "rank_subtask_EBGM": float(d5["rank_4N1P_EBGM"]) if d5["is_4N1P"] else (float(d5["rank_0PM_EBGM"]) if d5["is_0PM"] else np.nan),
        "score_log_EBGM": float(d5["score_log_EBGM"]),
        "min_log_EBGM": float(d5["min_log_EBGM"]),
        "min_log_EB95": float(d5["min_log_EB95"]),
        "min_C_train": int(d5["min_C_train"]),
        "n_pos_components": int(d5["n_pos_components"]),
        "delta_pct": float(d5["delta_pct"]),
        "Hmix_kJ_mol": float(d5["Hmix_kJ_mol"]),
        "VEC": float(d5["VEC"]),
        "VEC_structure": d5["VEC_structure"],
        "cost_usd_kg": float(d5["cost_usd_kg"]),
        "archetype_detail": d5["archetype_detail"],
        "title": str(r["文献标题"])[:95],
    })

fut_diag_df = pd.DataFrame(fut_rows)
fut_diag_df.to_csv(OUT_DIR / "future_2025plus_5M_validation.csv", index=False, encoding="utf-8-sig")

print("\n================ 2025+ NOVEL PURE METALLIC 5M COMBINATIONS (k_X=0, no OOV Oxygen) ================")
novel_pure_df = fut_diag_df[fut_diag_df["pure_metallic_no_OX"] & fut_diag_df["novel_vs_all_train5M"]].drop_duplicates("metal_elements")
v_cols = ["年份", "metal_elements", "n_noble", "rank_5M_EBGM", "pct_5M_EBGM", "rank_5M_EB05", "pct_5M_EB05",
          "min_C_train", "min_log_EBGM", "min_log_EB95", "delta_pct", "Hmix_kJ_mol", "VEC", "VEC_structure",
          "cost_usd_kg", "archetype_detail"]
print(novel_pure_df[v_cols].to_string(index=False))

