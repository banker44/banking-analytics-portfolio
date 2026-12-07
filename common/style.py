"""Shared chart style and model-evaluation helpers for every project in this repository."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, brier_score_loss

NAVY, TEAL, AMBER, GREY, INK = "#1D3461", "#2A9D8F", "#E9A23B", "#9AA3AF", "#1F2733"


def use_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": GREY, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.titlecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.labelcolor": INK, "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "savefig.facecolor": "white", "legend.frameon": False,
    })


def ks_stat(y, p):
    """Kolmogorov-Smirnov separation and the score at which it occurs."""
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(tpr - fpr))
    return float(tpr[i] - fpr[i]), float(thr[i])


def rank_metrics(y, p):
    """Rank-ordering and calibration metrics used across the projects."""
    auc = roc_auc_score(y, p)
    ks, ks_thr = ks_stat(y, p)
    return {"n": int(len(y)), "event_rate": float(np.mean(y)), "auc": float(auc),
            "gini": float(2 * auc - 1), "ks": ks, "ks_threshold": ks_thr,
            "pr_auc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p))}


def gains_table(y, p, bins=10):
    """Decile table sorted from riskiest (1) to safest (10)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decile"] = bins - pd.qcut(d.p.rank(method="first"), bins, labels=False)
    g = d.groupby("decile").agg(accounts=("y", "size"), events=("y", "sum"),
                                min_score=("p", "min"), max_score=("p", "max"))
    g["event_rate"] = g.events / g.accounts
    g["cum_capture"] = g.events.cumsum() / g.events.sum()
    g["lift"] = g.event_rate / d.y.mean()
    return g


def psi(expected, actual, bins=10):
    """Population Stability Index between two score distributions."""
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    cuts[0], cuts[-1] = -np.inf, np.inf
    e = np.histogram(expected, cuts)[0] / len(expected)
    a = np.histogram(actual, cuts)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
