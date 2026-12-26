"""Calibration and conformal risk control for LLM clinical extraction.

For each model:
  1. Discrimination - can P(Yes) separate present conditions from the traps? (AUROC)
  2. Calibration    - when the model says 80%, is it right 80% of the time? (ECE)
                      plus temperature scaling (temperature and bias), a two-parameter fix
  3. Error anatomy  - at the default 0.5 threshold, which contexts cause false diagnoses?
  4. Conformal risk control - choose the threshold on a calibration set so that the
                      expected per-note false-positive rate is provably <= alpha,
                      then check it on held-out notes over many random splits.

Run:  python src/analyze.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
MODELS = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct"]
TRAPS = ["negated", "family", "possible"]
# log-spaced so very confident models (P(Yes) ~ 1e-5) still get usable thresholds
LAMBDAS = np.unique(np.concatenate([[0.0], np.logspace(-8, 0, 1600)]))


def load(model, prompt="v2"):
    f = ROOT / "results" / prompt / f"scores_{model}.jsonl"
    if not f.exists():
        return None
    d = pd.read_json(f, lines=True)
    d["y"] = (d["context"] == "present").astype(int)
    d["p"] = d["p_yes"].clip(1e-6, 1 - 1e-6)
    return d


# ------------------------------------------------------------------ calibration
def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum(np.mean(idx == b) * abs(y[idx == b].mean() - p[idx == b].mean())
               for b in range(bins) if np.any(idx == b))


def fit_temperature(p, y):
    """Temperature scaling on the Yes/No logit: p' = sigmoid(logit(p) / T + b)."""
    z = np.log(p / (1 - p))

    def nll(params):
        T, b = params
        q = 1 / (1 + np.exp(-(z / T + b)))
        q = np.clip(q, 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    from scipy.optimize import minimize
    res = minimize(nll, x0=[1.0, 0.0], bounds=[(0.05, 20), (-10, 10)])
    T, b = res.x
    return lambda pp: 1 / (1 + np.exp(-(np.log(pp / (1 - pp)) / T + b)))


# ------------------------------------------------------------------ risk control
def per_note_loss(df, lam):
    """Fraction of a note's non-present mentions that the model wrongly calls present."""
    neg = df[df["y"] == 0]
    fp = (neg["p"].values[:, None] >= lam[None, :])
    g = pd.DataFrame(fp).groupby(neg["note_id"].values).mean()
    return g  # rows: notes with at least one trap mention; cols: lambdas


def note_matrix(d):
    """Loss matrix [n_notes, n_lambdas] (0 for notes with no trap mentions) and recall matrix."""
    notes = np.sort(d["note_id"].unique())
    L = per_note_loss(d, LAMBDAS).reindex(notes).fillna(0.0).values
    pos = d[d["y"] == 1]
    tp = (pos["p"].values[:, None] >= LAMBDAS[None, :])
    R = pd.DataFrame(tp).groupby(pos["note_id"].values).sum().reindex(notes).fillna(0).values
    npos = pos.groupby("note_id").size().reindex(notes).fillna(0).values
    return notes, L, R, npos


def crc_threshold(L_cal, alpha, B=1.0):
    """Conformal risk control (Angelopoulos et al. 2022):
    smallest lambda with (n * mean_loss + B) / (n + 1) <= alpha."""
    n = L_cal.shape[0]
    ok = (n * L_cal.mean(0) + B) / (n + 1) <= alpha
    return int(np.argmax(ok)) if ok.any() else len(LAMBDAS) - 1


def run_crc(d, alpha, n_splits=500, seed=0):
    notes, L, R, npos = note_matrix(d)
    rng = np.random.default_rng(seed)
    risks, recalls, lams = [], [], []
    for _ in range(n_splits):
        perm = rng.permutation(len(notes))
        cal, test = perm[: len(notes) // 2], perm[len(notes) // 2:]
        j = crc_threshold(L[cal], alpha)
        risks.append(L[test, j].mean())
        recalls.append(R[test, j].sum() / npos[test].sum())
        lams.append(LAMBDAS[j])
    return np.mean(risks), np.std(risks), np.mean(recalls), np.mean(lams)


# ------------------------------------------------------------------ main
def compare_prompts():
    """Same models, same notes: ambiguous question (v1) vs precise question (v2)."""
    print("Effect of the question wording (v1 'currently have?' vs v2 precise definition)")
    for m in MODELS:
        d1, d2 = load(m, "v1"), load(m, "v2")
        if d1 is None or d2 is None:
            continue
        out = []
        for d in (d1, d2):
            _, _, rec, _ = run_crc(d, 0.10, n_splits=200)
            out.append((roc_auc_score(d.y, d.p), rec))
        print(f"  {m.replace('-Instruct', ''):<14} AUROC {out[0][0]:.3f} -> {out[1][0]:.3f}   "
              f"recall at guaranteed 10% false-dx {out[0][1]:.1%} -> {out[1][1]:.1%}")
    print()


def main():
    compare_prompts()
    data = {m: load(m) for m in MODELS}
    data = {m: d for m, d in data.items() if d is not None}
    d0 = next(iter(data.values()))
    print(f"{d0.note_id.nunique()} notes, {len(d0)} condition mentions "
          f"({(d0.y == 1).mean():.0%} truly present, rest are negated / family / possible)\n")

    rows = []
    for m, d in data.items():
        p, y = d["p"].values, d["y"].values
        pred = p >= 0.5
        r = {"model": m.replace("-Instruct", ""), "AUROC": roc_auc_score(y, p),
             "accuracy@0.5": np.mean(pred == y), "recall@0.5": pred[y == 1].mean(),
             "ECE": ece(p, y)}
        # temperature scaling: fit on half the notes, evaluate on the other half
        ids = d["note_id"].unique()
        rng = np.random.default_rng(0)
        cal_ids = set(rng.choice(ids, len(ids) // 2, replace=False))
        cal = d["note_id"].isin(cal_ids).values
        f = fit_temperature(p[cal], y[cal])
        r["ECE after temp. scaling"] = ece(f(p[~cal]), y[~cal])
        for c in TRAPS:
            r[f"false-dx rate: {c}"] = pred[d["context"].values == c].mean()
        rows.append(r)
    res = pd.DataFrame(rows).set_index("model")
    with pd.option_context("display.width", 250, "display.precision", 3):
        print("Default decision rule: say 'present' if P(Yes) >= 0.5")
        print(res.T.to_string(), "\n")

    print("Conformal risk control: guarantee E[per-note false-diagnosis rate] <= alpha")
    print("(500 random 50/50 calibration/test splits of the notes)\n")
    crc_rows = []
    for alpha in (0.20, 0.10, 0.05):
        for m, d in data.items():
            risk, sd, rec, lam = run_crc(d, alpha)
            crc_rows.append({"alpha": alpha, "model": m.replace("-Instruct", ""),
                             "test false-dx rate": risk, "sd": sd,
                             "recall of true diagnoses": rec, "threshold": lam})
    crc = pd.DataFrame(crc_rows)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(crc.to_string(index=False), "\n")

    print("Where the remaining false diagnoses come from, at the alpha = 0.10 threshold")
    print("(threshold chosen on all notes; rate = share of that context's mentions called 'present')")
    for m, d in data.items():
        _, L, _, _ = note_matrix(d)
        lam = LAMBDAS[crc_threshold(L, 0.10)]
        pred = d["p"].values >= lam
        parts = ", ".join(f"{c} {pred[d['context'].values == c].mean():.1%}" for c in TRAPS)
        print(f"  {m.replace('-Instruct', ''):<14} threshold {lam:.3f}: {parts}")
    print()

    # ---------------- figures
    colors = dict(zip(data, ["tab:gray", "tab:blue", "tab:purple"]))
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (m, d) in zip(axes, data.items()):
        bins = np.linspace(0, 1, 26)
        for c, col in [("present", "tab:green"), ("negated", "tab:red"),
                       ("family", "tab:orange"), ("possible", "tab:brown")]:
            ax.hist(d.loc[d.context == c, "p"], bins=bins, histtype="step", lw=1.6,
                    color=col, label=c, density=True)
        ax.set_title(m.replace("-Instruct", ""), fontsize=10)
        ax.set_xlabel("model's P(Yes, patient has it)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("density")
    axes[-1].legend(fontsize=8, title="true context", title_fontsize=8)
    fig.suptitle("Does the model separate real diagnoses from negations, family history and maybes?")
    fig.tight_layout()
    fig.savefig(FIG / "score_distributions.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for m, d in data.items():
        edges = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(d.p, edges) - 1, 0, 9)
        xs = [d.p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        ys = [d.y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        ax.plot(xs, ys, "o-", color=colors[m], label=m.replace("-Instruct", ""))
    ax.set_xlabel("model's stated confidence P(Yes)")
    ax.set_ylabel("fraction actually present")
    ax.set_title("Reliability diagram")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "reliability.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    alphas = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3])
    for m, d in data.items():
        out = [run_crc(d, a, n_splits=200) for a in alphas]
        axes[0].plot(alphas, [o[0] for o in out], "o-", color=colors[m], label=m.replace("-Instruct", ""))
        axes[1].plot(alphas, [o[2] for o in out], "o-", color=colors[m], label=m.replace("-Instruct", ""))
    axes[0].plot(alphas, alphas, "k--", lw=1, label="guaranteed bound α")
    axes[0].set_xlabel("target false-diagnosis rate α")
    axes[0].set_ylabel("observed rate on held-out notes")
    axes[0].set_title("The guarantee holds for every model")
    axes[1].set_xlabel("target false-diagnosis rate α")
    axes[1].set_ylabel("recall of true diagnoses")
    axes[1].set_title("A better model buys more recall at the same risk")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "risk_control.png", dpi=150)


if __name__ == "__main__":
    main()
