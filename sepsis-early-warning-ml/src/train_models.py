"""Train, compare and evaluate the sepsis early-warning models.

Steps
1. Load the SQL feature view and carry readings forward per patient.
2. Split ICU stays into train / validation / test by patient.
3. Fill remaining gaps with medians learned from training patients only.
4. Fit four models; choose each model's alert threshold on validation
   patients by maximising the PhysioNet utility score.
5. Score every model once on the held-out test patients.
6. Cross-hospital check: train on one hospital, test on the other.
7. Save the best model, metrics and figures.

Usage:
    python src/train_models.py                 # default: class weighting
    python src/train_models.py --resample smoteenn
    python src/train_models.py --fast          # smaller models, for a quick run
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURE_DIR, LABEL, MODEL_DIR, RANDOM_STATE, REPORT_DIR  # noqa: E402
from evaluate import choose_threshold, evaluate  # noqa: E402
from models import MODEL_BUILDERS  # noqa: E402
from preprocess import (  # noqa: E402
    MedianImputer,
    forward_fill,
    load_feature_view,
    split_patients,
    split_train_val,
    to_xy,
)
import report  # noqa: E402

HEADLINE_METRICS = [
    "auroc", "auprc", "utility", "patient_sensitivity", "patient_specificity",
    "median_lead_hours", "hour_ppv", "threshold",
]


def resample(X, y, method: str):
    if method == "none":
        return X, y
    try:
        from imblearn.combine import SMOTEENN
    except ImportError as exc:
        raise SystemExit("--resample smoteenn needs imbalanced-learn: pip install imbalanced-learn") from exc
    print("  resampling training rows with SMOTE-ENN (can be slow on the full dataset)...")
    X_res, y_res = SMOTEENN(random_state=RANDOM_STATE).fit_resample(X, y)
    print(f"  resampled to {len(y_res):,} rows ({int(y_res.sum()):,} positive)")
    return X_res, y_res


def fit_and_score(name, builder, train, val, test, features, imputer, method="none", fast=False):
    X_tr, y_tr = to_xy(train, features)
    X_tr, y_tr = resample(imputer.transform(X_tr), y_tr, method)
    model = builder()
    if fast and hasattr(model, "n_estimators"):
        model.set_params(n_estimators=60)
    t0 = time.time()
    model.fit(X_tr, y_tr)
    seconds = time.time() - t0

    def predict(frame):
        X, _ = to_xy(frame, features)
        return frame[["patient_id", "cohort", "hour_idx", LABEL]].assign(
            prob=model.predict_proba(imputer.transform(X))[:, 1]
        )

    val_pred = predict(val)
    threshold = choose_threshold(val_pred)
    test_pred = predict(test)
    metrics = evaluate(test_pred, threshold)
    metrics["train_seconds"] = round(seconds, 1)
    backend = getattr(model, "backend", None)
    if backend:
        metrics["backend"] = backend
    print(
        f"  {name:<22} AUROC {metrics['auroc']:.3f} | AUPRC {metrics['auprc']:.3f} | "
        f"utility {metrics['utility']:.3f} | patient sens {metrics['patient_sensitivity']:.2f} "
        f"spec {metrics['patient_specificity']:.2f} | {seconds:.0f}s"
    )
    return model, test_pred, metrics


def cross_hospital(df, builder, features, fast=False):
    """Train on one hospital's patients and test on the other hospital."""
    results = {}
    for src, dst in [("A", "B"), ("B", "A")]:
        source, target = df[df.cohort == src], df[df.cohort == dst]
        if source.groupby("patient_id")[LABEL].max().sum() < 5 or target[LABEL].sum() == 0:
            continue
        train, val = split_train_val(source, val_size=0.2)
        imputer = MedianImputer().fit(to_xy(train, features)[0])
        _, _, m = fit_and_score(
            f"Train {src} -> test {dst}", builder, train, val, target.reset_index(drop=True),
            features, imputer, fast=fast,
        )
        results[f"{src}->{dst}"] = {k: m[k] for k in HEADLINE_METRICS}
    return results


def main(args):
    MODEL_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading features")
    df = forward_fill(load_feature_view())

    print("2. Splitting by patient")
    split = split_patients(df)
    features = split.features
    imputer = MedianImputer().fit(to_xy(split.train, features)[0])

    print(f"3. Training models ({len(features)} features, resample={args.resample})")
    fitted, preds, metrics = {}, {}, {}
    for name, builder in MODEL_BUILDERS.items():
        fitted[name], preds[name], metrics[name] = fit_and_score(
            name, builder, split.train, split.val, split.test, features, imputer,
            method=args.resample, fast=args.fast,
        )

    # Choosing the model by its test score would leak test information into
    # the choice, so the deployed model is picked on validation AUPRC.
    val_auprc = {}
    for name, model in fitted.items():
        X_val, y_val = to_xy(split.val, features)
        val_auprc[name] = average_precision_score(y_val, model.predict_proba(imputer.transform(X_val))[:, 1])
    best_name = max(val_auprc, key=val_auprc.get)
    print(f"\n   Selected on validation AUPRC: {best_name}")

    print("4. Results by hospital for the selected model")
    by_cohort = {}
    for cohort, part in preds[best_name].groupby("cohort"):
        m = evaluate(part.reset_index(drop=True), metrics[best_name]["threshold"])
        by_cohort[cohort] = {k: m[k] for k in HEADLINE_METRICS}
        print(f"   cohort {cohort}: AUROC {m['auroc']:.3f} | AUPRC {m['auprc']:.3f} | utility {m['utility']:.3f}")

    cross = {}
    if not args.skip_cross_site and df.cohort.nunique() == 2:
        print("5. Cross-hospital validation")
        cross = cross_hospital(df, MODEL_BUILDERS[best_name], features, fast=args.fast)

    print("6. Feature importance")
    importance = report.permutation_importance_table(
        fitted[best_name], imputer, split.test, features
    )
    print(importance.head(10).to_string(index=False))

    print("7. Saving model, metrics and figures")
    joblib.dump(
        {
            "model": fitted[best_name],
            "model_name": best_name,
            "imputer": imputer,
            "features": features,
            "threshold": metrics[best_name]["threshold"],
        },
        MODEL_DIR / "sepsis_model.joblib",
    )
    summary = {
        "dataset": {
            "patients": int(df.patient_id.nunique()),
            "patient_hours": int(len(df)),
            "septic_patients": int(df.groupby("patient_id")[LABEL].max().sum()),
            "septic_hour_rate": float(df[LABEL].mean()),
            "cohorts": df.groupby("cohort").patient_id.nunique().to_dict(),
            "features": len(features),
            "split_patients": {
                "train": int(split.train.patient_id.nunique()),
                "val": int(split.val.patient_id.nunique()),
                "test": int(split.test.patient_id.nunique()),
            },
        },
        "resampling": args.resample,
        "selected_model": best_name,
        "validation_auprc": val_auprc,
        "test_metrics": {
            n: {k: v for k, v in m.items() if not k.startswith("_")} for n, m in metrics.items()
        },
        "selected_model_by_cohort": by_cohort,
        "cross_hospital": cross,
        "top_features": importance.head(15).to_dict(orient="records"),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    pd.concat([p.assign(model=n) for n, p in preds.items()]).to_csv(
        MODEL_DIR / "test_predictions.csv.gz", index=False
    )
    report.make_figures(preds, metrics, best_name, importance, FIGURE_DIR)
    report.write_results_markdown(summary, REPORT_DIR / "RESULTS.md")
    print(f"\nDone. Model -> {MODEL_DIR / 'sepsis_model.joblib'} | report -> {REPORT_DIR / 'RESULTS.md'}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resample", choices=["none", "smoteenn"], default="none")
    p.add_argument("--fast", action="store_true", help="fewer trees, for a quick run")
    p.add_argument("--skip-cross-site", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
