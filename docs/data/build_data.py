"""Build the small JSON files that the interactive page reads.

Run from anywhere:  python docs/data/build_data.py

Inputs (all already in this repository, nothing else is read):
  tables/neural_efficiency.csv         per-participant derived summaries (NOT copied to docs/)
  camera_ready/cr02_results.json       12 graph constructions, permutation nulls, ridge regression
  camera_ready/cr03_results.json       precise-activation ROI count, per-ROI group effect sizes
Values that exist only in the camera-ready PDF (Tables II to IV, behaviour, leakage audit)
are typed into PAPER below and, where a repository file holds the same quantity, asserted against it.

Outputs (group-level aggregates only, no participant rows):
  docs/data/stage.json, constructions.json, paper.json
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "tables/neural_efficiency.csv")
cr02 = json.load(open(ROOT / "camera_ready/cr02_results.json"))
cr03 = json.load(open(ROOT / "camera_ready/cr03_results.json"))
grp = {"high": df[df.efficiency_group == "High_Efficiency"], "low": df[df.efficiency_group == "Low_Efficiency"]}
assert len(grp["high"]) == 100 and len(grp["low"]) == 100

# ------------------------------------------------------------------ 1. the six networks and 30 parcels
# Order and counts follow the paper (Methods III-E): FPN 8, DMN 8, SAL 6, DAN 4, somatomotor 2, visual 2.
# `roi` links a parcel to one of the 14 working-memory ROIs of Table I (mPFC and PCC merge left+right).
NETS = [
    ("FPN", "Frontoparietal control", "Cont", [
        ("Cont_PFCl_L", "Cont PFCl L", "DLPFC_L"), ("Cont_PFCl_R", "Cont PFCl R", "DLPFC_R"),
        ("Cont_Par_L", "Cont Par L", "PPC_L"), ("Cont_Par_R", "Cont Par R", "PPC_R"),
        ("Cont_PFCmp_L", "Cont PFCmp L", None), ("Cont_PFCmp_R", "Cont PFCmp R", None),
        ("Cont_pCun_L", "Cont pCun L", None), ("Cont_pCun_R", "Cont pCun R", None)]),
    ("DMN", "Default mode", "Default", [
        ("Default_PFC_L", "Default PFC L", "mPFC"), ("Default_PFC_R", "Default PFC R", "mPFC"),
        ("Default_pCunPCC_L", "Default pCunPCC L", "PCC"), ("Default_pCunPCC_R", "Default pCunPCC R", "PCC"),
        ("Default_Par_L", "Default Par L", "Angular_L"), ("Default_Par_R", "Default Par R", "Angular_R"),
        ("Default_Temp_L", "Default Temp L", None), ("Default_Temp_R", "Default Temp R", None)]),
    ("SAL", "Salience / ventral attention", "SalVentAttn", [
        ("SalVentAttn_FrOper_L", "SalVentAttn FrOper L", "VLPFC_L"), ("SalVentAttn_FrOper_R", "SalVentAttn FrOper R", "VLPFC_R"),
        ("SalVentAttn_Med_L", "SalVentAttn Med L", "ACC_L"), ("SalVentAttn_Med_R", "SalVentAttn Med R", "ACC_R"),
        ("SalVentAttn_ParOper_L", "SalVentAttn ParOper L", None), ("SalVentAttn_ParOper_R", "SalVentAttn ParOper R", None)]),
    ("DAN", "Dorsal attention", "DorsAttn", [
        ("DorsAttn_FEF_L", "DorsAttn FEF L", "Premotor_L"), ("DorsAttn_FEF_R", "DorsAttn FEF R", "Premotor_R"),
        ("DorsAttn_PostPar_L", "DorsAttn PostPar L", None), ("DorsAttn_PostPar_R", "DorsAttn PostPar R", None)]),
    ("Motor", "Somatomotor", "SomMot", [("SomMot_L", "SomMot L", None), ("SomMot_R", "SomMot R", None)]),
    ("Visual", "Visual", "Vis", [("Vis_L", "Vis L", None), ("Vis_R", "Vis R", None)]),
]
assert sum(len(n[3]) for n in NETS) == 30
ROI_LABEL = {"DLPFC_L": "DLPFC-L", "DLPFC_R": "DLPFC-R", "VLPFC_L": "VLPFC-L", "VLPFC_R": "VLPFC-R", "PPC_L": "PPC-L",
             "PPC_R": "PPC-R", "ACC_L": "ACC-L", "ACC_R": "ACC-R", "Premotor_L": "Premotor-L", "Premotor_R": "Premotor-R",
             "mPFC": "mPFC", "PCC": "PCC", "Angular_L": "Angular-L", "Angular_R": "Angular-R"}
ids = [n[0] for n in NETS]

# Table II of the camera-ready PDF, printed values (two decimals), used for display and as a check on cr03.
TABLE2 = {  # roi: (d0bk, d2bk) as printed
    "DLPFC_L": ("-0.17", "-0.08"), "DLPFC_R": ("-0.21", "-0.05"), "VLPFC_L": ("-0.33", "+0.06"), "VLPFC_R": ("-0.21", "+0.10"),
    "PPC_L": ("-0.21", "+0.00"), "PPC_R": ("-0.10", "+0.06"), "ACC_L": ("-0.23", "+0.02"), "ACC_R": ("-0.19", "+0.06"),
    "Premotor_L": ("-0.24", "-0.06"), "Premotor_R": ("-0.22", "+0.04"), "mPFC": ("-0.19", "-0.00"), "PCC": ("-0.12", "-0.06"),
    "Angular_L": ("-0.28", "-0.04"), "Angular_R": ("-0.18", "-0.01")}

# The repository table holds 6 within-network values and 9 between-network pairs (FPN-x and DMN-x only).
PAIRS = [("FPN", "DMN"), ("FPN", "SAL"), ("FPN", "DAN"), ("FPN", "Motor"), ("FPN", "Visual"),
         ("DMN", "SAL"), ("DMN", "DAN"), ("DMN", "Motor"), ("DMN", "Visual")]
CONDS = {"0bk": "_0bk", "2bk": "_2bk", "run": ""}


def cell(col, g):
    x = grp[g][col].astype(float)
    return {"m": round(float(x.mean()), 5), "sd": round(float(x.std(ddof=1)), 5)}


z = {}
for g in grp:
    z[g] = {}
    for c, suf in CONDS.items():
        z[g][c] = {"within": {n: cell(f"within_{n}{suf}", g) for n in ids},
                   "between": {f"{a}_{b}": cell(f"{a}_{b}{suf}", g) for a, b in PAIRS}}
graph = {}
for key, col in {"Q": "modularity", "Eglob": "global_efficiency", "Eloc": "local_efficiency"}.items():
    graph[key] = {g: {c: cell(col + suf, g) for c, suf in CONDS.items()} for g in grp}
dq = {g: round(float((grp[g]["modularity_2bk"] - grp[g]["modularity_0bk"]).mean()), 5) for g in grp}
assert abs(dq["high"] - cr02["robustness"]["abs|z|>0.15 binary, a priori (original)"]["dQ_mean_high"]) < 1e-4
assert abs(dq["low"] - cr02["robustness"]["abs|z|>0.15 binary, a priori (original)"]["dQ_mean_low"]) < 1e-4

# the whole-run modularity gap reproduces the paper's d = 0.31, p = 0.030 from the repository table
h, l = grp["high"].modularity, grp["low"].modularity
sp = math.sqrt((99 * h.var(ddof=1) + 99 * l.var(ddof=1)) / 198)
assert abs((h.mean() - l.mean()) / sp - 0.31) < 0.005 and abs(stats.ttest_ind(h, l, equal_var=False).pvalue - 0.030) < 0.001

rois = []
for key, (d0, d2) in cr03["d"].items():
    assert abs(float(TABLE2[key][0]) - d0) <= 0.0061 and abs(float(TABLE2[key][1]) - d2) <= 0.0061, key
    rois.append({"id": key, "label": ROI_LABEL[key], "d0": d0, "d2": d2, "d0s": TABLE2[key][0], "d2s": TABLE2[key][1],
                 "pattern": bool(d0 < 0 and d2 >= 0)})
assert sum(r["pattern"] for r in rois) == cr03["n_pattern"] == 7

stage = {
    "n": {"high": 100, "low": 100},
    "networks": [{"id": i, "name": nm, "schaefer": sc,
                  "parcels": [{"id": p, "label": lb, "roi": roi} for p, lb, roi in ps]} for i, nm, sc, ps in NETS],
    "pairs": [list(p) for p in PAIRS],
    "z": z, "graph": graph, "dQ": dq, "rois": rois,
    "source": "tables/neural_efficiency.csv (group means and SD over 100 participants per group; Fisher-z network connectivity, "
              "graph metrics at |z| > 0.15 with the a priori Schaefer partition); ROI effect sizes: camera_ready/cr03_results.json",
}
json.dump(stage, open(OUT / "stage.json", "w"), separators=(",", ":"))

# ------------------------------------------------------------------ 2. twelve graph constructions (Table III)
FAMILY = [  # (cr02 key, short label, family, plain description, printed Table III row)
    ("abs|z|>0.05 binary, a priori", "|z| > 0.05", "Absolute threshold", "Keep every connection with |z| above 0.05 (almost all of them).", ("0.13 (0.38)", "0.21 (0.14)", "0.41")),
    ("abs|z|>0.10 binary, a priori", "|z| > 0.10", "Absolute threshold", "Keep every connection with |z| above 0.10.", ("0.20 (0.16)", "0.26 (0.07)", "0.37")),
    ("abs|z|>0.15 binary, a priori (original)", "|z| > 0.15", "Absolute threshold", "The construction of the original analysis. Strong negative correlations count as edges too. Mean density 0.91.", ("0.31 (0.030)", "0.23 (0.11)", "0.99")),
    ("abs|z|>0.20 binary, a priori", "|z| > 0.20", "Absolute threshold", "Keep every connection with |z| above 0.20.", ("0.28 (0.049)", "0.17 (0.22)", "0.50")),
    ("abs|z|>0.25 binary, a priori", "|z| > 0.25", "Absolute threshold", "Keep every connection with |z| above 0.25.", ("0.25 (0.08)", "0.20 (0.16)", "0.53")),
    ("z>0.15 positive-only binary, a priori", "z > 0.15, positive only", "Sign", "Same threshold as the original, but only positive correlations count as edges.", ("0.31 (0.029)", "0.21 (0.14)", "0.78")),
    ("density 20% binary, a priori", "Density 20%", "Matched density", "Keep the strongest 20% of connections in every graph, so all graphs are equally dense.", ("0.03 (0.86)", "0.13 (0.36)", "0.12")),
    ("density 30% binary, a priori", "Density 30%", "Matched density", "Keep the strongest 30% of connections in every graph.", ("0.12 (0.39)", "0.16 (0.26)", "0.01")),
    ("density 40% binary, a priori", "Density 40%", "Matched density", "Keep the strongest 40% of connections in every graph.", ("0.09 (0.51)", "0.13 (0.37)", "0.43")),
    ("weighted positive, a priori", "Weighted", "Weighted", "No threshold: positive correlations are edge weights.", ("0.17 (0.22)", "0.15 (0.28)", "0.21")),
    ("abs|z|>0.15 binary, Louvain (20 seeds)", "|z| > 0.15, Louvain", "Data-driven partition", "Original graph, but the modules are found from the data (Louvain, average of 20 seeds) instead of the canonical networks.", ("0.25 (0.08)", "0.18 (0.21)", "0.08")),
    ("weighted positive, Louvain (20 seeds)", "Weighted, Louvain", "Data-driven partition", "Weighted graph with data-driven modules (Louvain, average of 20 seeds).", ("0.18 (0.20)", "0.20 (0.16)", "0.18")),
]
N1 = N2 = 100


def ci(d):
    se = math.sqrt((N1 + N2) / (N1 * N2) + d * d / (2 * (N1 + N2)))
    return [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)]


cons = []
for key, label, fam, desc, printed in FAMILY:
    r = cr02["robustness"][key]
    row = {"id": key, "label": label, "family": fam, "desc": desc,
           "qrun": {"d": round(r["Q_run"]["d"], 4), "p": round(r["Q_run"]["p"], 4), "ci": ci(r["Q_run"]["d"])},
           "qcond": {"d": round(r["Q_condavg"]["d"], 4), "p": round(r["Q_condavg"]["p"], 4), "ci": ci(r["Q_condavg"]["d"])},
           "dq": {"d": round(r["dQ"]["d"], 4), "p": round(r["dQ"]["p"], 4), "ci": ci(r["dQ"]["d"]),
                  "mean_high": r["dQ_mean_high"], "mean_low": r["dQ_mean_low"]},
           "printed": {"qrun": printed[0], "qcond": printed[1], "dq_p": printed[2]},
           "original": "original" in key}
    # check against what the PDF prints in Table III
    pd_, pp = printed[0].split(" (")
    assert abs(float(pd_) - row["qrun"]["d"]) <= 0.0051 and abs(float(pp[:-1]) - row["qrun"]["p"]) <= 0.0051, key
    assert abs(float(printed[2]) - row["dq"]["p"]) <= 0.0051, key
    cons.append(row)
assert len(cons) == 12
json.dump({"n_per_group": 100, "ci_note": "approximate 95% interval from d and the group sizes (large-sample formula); not reported in the paper",
           "rows": cons, "source": "camera_ready/cr02_results.json; printed values: Table III of the camera-ready PDF"},
          open(OUT / "constructions.json", "w"), separators=(",", ":"))

# ------------------------------------------------------------------ 3. numbers that exist only in the PDF, or are repository tests
perm = cr02["permutation_null"]
ridge = cr02["ridge_regression"]
AUC = {"Random Forest": 0.586, "SVM (RBF)": 0.527, "Gradient Boosting": 0.548, "Logistic Regression": 0.502, "MLP (64-32-16)": 0.538}
PAPER_ACC = {"Random Forest": 0.580, "SVM (RBF)": 0.535, "Gradient Boosting": 0.525, "Logistic Regression": 0.515, "MLP (64-32-16)": 0.510}
clf = []
for name in ["Random Forest", "SVM (RBF)", "Gradient Boosting", "Logistic Regression", "MLP (64-32-16)"]:
    r = perm[name]
    assert abs(r["acc"] - PAPER_ACC[name]) < 1e-9
    clf.append({"name": name, "acc": PAPER_ACC[name], "auc": AUC[name], "null_mean": round(r["null_mean"], 3),
                "null_sd": round(r["null_sd"], 3), "p": round(r["p"], 3)})
# Benjamini-Hochberg across the five classifiers (paper: Random Forest pFDR = 0.15)
ps = np.array([c["p"] for c in clf]); order = np.argsort(ps)
adj = np.minimum.accumulate((ps[order] * len(ps) / (np.arange(len(ps)) + 1))[::-1])[::-1]
for k, i in enumerate(order):
    clf[i]["p_fdr"] = round(float(min(adj[k], 1)), 3)
assert abs(clf[0]["p_fdr"] - 0.15) < 0.005

k, n = cr03["n_pattern"], 14
binom_p = float(sum(math.comb(n, i) * 0.25 ** i * 0.75 ** (n - i) for i in range(k, n + 1)))
assert abs(binom_p - 0.038) < 0.0006

d = df.dropna(subset=["acc_2bk"])
beh = {"n": int(len(d)),
       "acc": [round(float(d.acc_0bk.mean()), 4), round(float(d.acc_2bk.mean()), 4)],
       "rt": [round(float(d.rt_0bk.mean()), 1), round(float(d.rt_2bk.mean()), 1)],
       "acc_stats": {"t": 10.43, "df": 198, "p": "< 1e-20", "d": 0.74}, "rt_stats": {"t": -26.63, "df": 198, "p": "< 1e-67", "d": 1.89}}
assert [round(beh["acc"][0] * 100, 1), round(beh["acc"][1] * 100, 1)] == [91.9, 85.5] and [round(beh["rt"][0]), round(beh["rt"][1])] == [753, 975]

paper = {
    "behaviour": beh,
    "activation": {"n_pattern": k, "of": n, "binom_p": round(binom_p, 3), "perm_p": round(cr03["perm_p"], 3),
                   "null_mean": round(cr03["null_mean"], 2), "null_sd": round(cr03["null_sd"], 2),
                   "fdr_min": 0.49, "largest": {"roi": "VLPFC-L", "cond": "0-back", "d": -0.33, "p": 0.02}},
    "classifiers": clf,
    "other_models": [{"name": "Attention-based MLP", "acc": 0.355}, {"name": "Graph Attention Network (14 x 14 FC)", "acc": 0.50}],
    "leakage": [  # accuracy of Logistic Regression and Gradient Boosting under three feature sets (Table IV, bottom)
        {"id": "brain", "label": "Brain features only (90)", "lr": 0.515, "gbm": 0.525},
        {"id": "ies", "label": "IES2bk alone (label proxy)", "lr": 0.830, "gbm": 0.810},
        {"id": "all", "label": "All 98 features (brain + 8 behavioural)", "lr": 0.875, "gbm": 0.890}],
    "agreement_ies": round(cr02["labels"]["agreement_with_IES2bk_median_split"], 3),
    "ridge": {"E": {"r2": round(ridge["composite_efficiency"]["cv_r2_mean"], 3), "sd": round(ridge["composite_efficiency"]["cv_r2_sd"], 3), "p": round(ridge["composite_efficiency"]["perm_p"], 2)},
              "IES": {"r2": round(ridge["ies_2bk"]["cv_r2_mean"], 3), "sd": round(ridge["ies_2bk"]["cv_r2_sd"], 3), "p": round(ridge["ies_2bk"]["perm_p"], 2)}},
    "density": {"corr_Q_density": -0.58, "high": 0.905, "low": 0.920, "p": 0.11, "original": 0.91},
    "source": "camera-ready PDF (Tables II to IV and text) and camera_ready/cr02_results.json, cr03_results.json",
}
json.dump(paper, open(OUT / "paper.json", "w"), separators=(",", ":"))
print("ok", {f: (OUT / f).stat().st_size for f in ["stage.json", "constructions.json", "paper.json"]})
