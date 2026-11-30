"""Figures, feature importance and the Markdown results report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

from config import LABEL, RANDOM_STATE  # noqa: E402
from preprocess import to_xy  # noqa: E402

# Fixed categorical order, one colour per model, never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SEPTIC, STABLE = "#ec4647", "#257de0"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def permutation_importance_table(model, imputer, test, features, n_rows=60000, repeats=3):
    """Drop in test AUPRC when each feature is shuffled. Larger = more useful."""
    sample = test.sample(min(n_rows, len(test)), random_state=RANDOM_STATE)
    X, y = to_xy(sample, features)
    X = imputer.transform(X).reset_index(drop=True)
    if y.sum() == 0:
        return pd.DataFrame({"feature": features, "importance": 0.0})
    base = average_precision_score(y, model.predict_proba(X)[:, 1])
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for f in features:
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].values)
            drops.append(base - average_precision_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append((f, float(np.mean(drops))))
    return pd.DataFrame(rows, columns=["feature", "importance"]).sort_values(
        "importance", ascending=False, ignore_index=True
    )


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(preds, metrics, best_name, importance, out_dir: Path):
    out_dir = Path(out_dir)
    names = list(preds)

    # ROC and precision-recall, all models
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for color, name in zip(SERIES, names):
        y, p = preds[name][LABEL], preds[name]["prob"]
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        ax1.plot(fpr, tpr, color=color, label=f"{name} ({metrics[name]['auroc']:.3f})")
        ax2.plot(rec, prec, color=color, label=f"{name} ({metrics[name]['auprc']:.3f})")
    ax1.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--")
    prevalence = preds[names[0]][LABEL].mean()
    ax2.axhline(prevalence, color=TEXT_2, lw=1, ls="--")
    ax2.annotate(f"chance = {prevalence:.3f}", (0.98, prevalence), xytext=(0, 4),
                 textcoords="offset points", ha="right", color=TEXT_2, fontsize=8)
    ax1.set(title="ROC curve (held-out patients)", xlabel="False positive rate", ylabel="True positive rate")
    ax2.set(title="Precision-recall curve", xlabel="Recall (sensitivity)", ylabel="Precision (PPV)")
    ax1.legend(title="AUROC", loc="lower right", fontsize=8, title_fontsize=8)
    ax2.legend(title="AUPRC", loc="upper right", fontsize=8, title_fontsize=8)
    _save(fig, out_dir / "roc_pr_curves.png")

    # Model comparison: utility score
    fig, ax = plt.subplots(figsize=(7, 3.2))
    util = [metrics[n]["utility"] for n in names]
    bars = ax.barh(names, util, color=SERIES[: len(names)], height=0.55)
    for bar, u in zip(bars, util):
        ax.annotate(f"{u:.3f}", (max(u, 0), bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(title="PhysioNet 2019 utility score (1 = perfect, 0 = never alert)", xlabel="Normalized utility")
    _save(fig, out_dir / "utility_by_model.png")

    # Calibration of the selected model
    best = preds[best_name]
    frac_pos, mean_pred = calibration_curve(best[LABEL], best["prob"], n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--")
    ax.plot(mean_pred, frac_pos, color=SERIES[0], marker="o", ms=5)
    ax.set(title=f"Calibration: {best_name}", xlabel="Predicted risk", ylabel="Observed sepsis rate")
    ax.text(0.02, 0.95, "Class weighting inflates predicted risk,\nso scores rank patients; they are not\nprobabilities.",
            transform=ax.transAxes, va="top", fontsize=8, color=TEXT_2)
    _save(fig, out_dir / "calibration.png")

    # Feature importance (top 15)
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"], color=SERIES[0], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set(title=f"Top features: {best_name}", xlabel="Drop in AUPRC when the feature is shuffled")
    _save(fig, out_dir / "feature_importance.png")

    # Lead time before onset for detected septic patients (excluding those
    # already septic on arrival, whose onset precedes any possible warning)
    per_patient = metrics[best_name]["_per_patient"]
    leads = per_patient.loc[
        per_patient.septic & per_patient.alerted & ~per_patient.septic_on_arrival, "lead_hours"
    ].dropna()
    if len(leads):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.hist(leads, bins=np.arange(-3.5, 13.5, 1), color=SERIES[0], edgecolor="white", linewidth=2)
        ax.axvline(5.5, color=TEXT_2, lw=1, ls="--")
        ax.annotate("6+ h warning", (5.5, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                    textcoords="offset points", color=TEXT_2, fontsize=8)
        ax.annotate("12 = alert already on\nwhen the window opened", (11.4, ax.get_ylim()[1] * 0.75),
                    xytext=(-4, 0), textcoords="offset points", ha="right", color=TEXT_2, fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set(title="When the first alert fired (detected septic patients)",
               xlabel="Hours before sepsis onset (negative = after onset)", ylabel="Patients")
        _save(fig, out_dir / "lead_time.png")

    # Example risk trajectory for one detected septic patient
    detected = per_patient[per_patient.septic & per_patient.alerted]
    if len(detected):
        pid = detected.sort_values("lead_hours", ascending=False).iloc[len(detected) // 2]["patient_id"]
        g = best[best.patient_id == pid]
        onset = g.loc[g[LABEL] == 1, "hour_idx"].min() + 6
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.plot(g["hour_idx"], g["prob"], color=SERIES[0])
        ax.axhline(metrics[best_name]["threshold"], color=SEPTIC, lw=1, ls="--")
        ax.annotate("alert threshold", (g["hour_idx"].min(), metrics[best_name]["threshold"]),
                    xytext=(2, 4), textcoords="offset points", color=TEXT_2, fontsize=8)
        ax.axvline(onset, color=TEXT_2, lw=1)
        ax.annotate("sepsis onset", (onset, 1.0), xytext=(4, -10), textcoords="offset points",
                    color=TEXT_2, fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set(title=f"Hourly risk score for one held-out patient ({pid})", xlabel="Hour in ICU", ylabel="Risk score")
        _save(fig, out_dir / "example_patient.png")


def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:.3f}"


def write_results_markdown(summary: dict, path: Path):
    d = summary["dataset"]
    lines = [
        "# Results",
        "",
        "_Generated by `src/train_models.py`. Re-running the pipeline overwrites this file._",
        "",
        f"**Data:** {d['patients']:,} ICU stays ({d['septic_patients']:,} develop sepsis), "
        f"{d['patient_hours']:,} patient-hours, {d['septic_hour_rate']:.1%} of hours labelled septic. "
        f"Hospitals: " + ", ".join(f"cohort {k} = {v:,} stays" for k, v in d["cohorts"].items()) + ". "
        f"Split by patient: {d['split_patients']['train']:,} train / {d['split_patients']['val']:,} validation / "
        f"{d['split_patients']['test']:,} test. {d['features']} features.",
        "",
        "## Held-out test patients",
        "",
        "| Model | AUROC | AUPRC | Utility | Septic patients warned in time | Warned 6+ h ahead | Non-septic patients with no alert |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in summary["test_metrics"].items():
        mark = " (selected)" if name == summary["selected_model"] else ""
        lines.append(
            f"| {name}{mark} | {_fmt(m['auroc'])} | {_fmt(m['auprc'])} | {_fmt(m['utility'])} | "
            f"{_fmt(m['patient_sensitivity'], True)} | {_fmt(m['detected_6h_early_pct'], True)} | "
            f"{_fmt(m['patient_specificity'], True)} |"
        )
    lines += [
        "",
        "Alert thresholds were chosen on validation patients to maximise the utility score, "
        "then applied unchanged to the test patients. \"Warned in time\" means an alert fired between "
        "12 h before and 3 h after onset.",
        "",
    ]
    if summary["selected_model_by_cohort"]:
        lines += ["## Selected model by hospital", "", "| Cohort | AUROC | AUPRC | Utility |", "|---|---|---|---|"]
        for c, m in summary["selected_model_by_cohort"].items():
            lines.append(f"| {c} | {_fmt(m['auroc'])} | {_fmt(m['auprc'])} | {_fmt(m['utility'])} |")
        lines.append("")
    if summary["cross_hospital"]:
        lines += [
            "## Cross-hospital generalisation",
            "",
            "Trained on one hospital, tested on every patient from the other.",
            "",
            "| Train -> test | AUROC | AUPRC | Utility |",
            "|---|---|---|---|",
        ]
        for k, m in summary["cross_hospital"].items():
            lines.append(f"| {k} | {_fmt(m['auroc'])} | {_fmt(m['auprc'])} | {_fmt(m['utility'])} |")
        lines.append("")
    lines += ["## Most useful features", "", "| Feature | Drop in AUPRC when shuffled |", "|---|---|"]
    for row in summary["top_features"][:10]:
        lines.append(f"| `{row['feature']}` | {row['importance']:.4f} |")
    lines += [
        "",
        "## Figures",
        "",
        "![ROC and PR curves](figures/roc_pr_curves.png)",
        "![Utility by model](figures/utility_by_model.png)",
        "![Feature importance](figures/feature_importance.png)",
        "![Lead time](figures/lead_time.png)",
        "![Example patient](figures/example_patient.png)",
        "![Calibration](figures/calibration.png)",
        "",
    ]
    Path(path).write_text("\n".join(lines))
