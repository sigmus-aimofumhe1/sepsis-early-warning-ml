"""Evaluation metrics for an hourly sepsis early-warning model.

Three views of performance:

* Hour level: every patient-hour is one prediction. AUROC and AUPRC
  (area under the precision-recall curve, which is more informative than
  AUROC when positives are rare).
* Patient level: does an alert fire at least once for patients who develop
  sepsis, and stay silent for those who don't? How many hours before onset
  does the first alert come?
* PhysioNet 2019 utility score: the official challenge metric. It rewards
  alerts 12 to 6 hours before onset, penalises late or missed detection
  heavily and false alarms lightly. 1.0 is a perfect score, 0.0 equals never
  alerting, and negative scores are worse than doing nothing.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import LABEL, LABEL_LEAD_HOURS

# Official PhysioNet 2019 utility parameters
DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def patient_utility(labels: np.ndarray, preds: np.ndarray) -> float:
    """Utility of one patient's binary hourly predictions (official formula)."""
    labels, preds = np.asarray(labels), np.asarray(preds).astype(bool)
    septic = labels.any()
    t_sepsis = np.argmax(labels) - DT_OPTIMAL if septic else np.inf

    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL

    u = np.zeros(len(labels))
    for t in range(len(labels)):
        if t > t_sepsis + DT_LATE:
            continue
        dt = t - t_sepsis
        if septic and preds[t]:
            u[t] = max(m1 * dt + b1, U_FP) if t <= t_sepsis + DT_OPTIMAL else m2 * dt + b2
        elif not septic and preds[t]:
            u[t] = U_FP
        elif septic and not preds[t]:
            u[t] = 0.0 if t <= t_sepsis + DT_OPTIMAL else m3 * dt + b3
        else:
            u[t] = U_TN
    return float(u.sum())


def _utility_context(df: pd.DataFrame) -> dict:
    """Per-row quantities the utility formula needs, computed once per frame.
    Rows must be sorted by patient and hour."""
    pos = df.groupby("patient_id", sort=False).cumcount().values
    labels = df[LABEL].values.astype(bool)
    first_pos = (
        df.assign(_pos=pos, _lab=labels)
        .loc[labels]
        .groupby("patient_id", sort=False)["_pos"]
        .min()
    )
    t_sepsis = df["patient_id"].map(first_pos - DT_OPTIMAL).values.astype(float)
    septic = ~np.isnan(t_sepsis)
    dt = np.where(septic, pos - np.nan_to_num(t_sepsis), 0.0)
    scored = ~septic | (dt <= DT_LATE)  # hours after onset + 3 h are ignored

    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL
    early_or_on_time = dt <= DT_OPTIMAL
    u_tp = np.where(early_or_on_time, np.maximum(m1 * dt + b1, U_FP), m2 * dt + b2)
    u_fn = np.where(early_or_on_time, 0.0, m3 * dt + b3)

    u_if_alert = np.where(septic, u_tp, U_FP) * scored
    u_if_silent = np.where(septic, u_fn, U_TN) * scored
    best_alert = septic & (dt >= DT_EARLY) & (dt <= DT_LATE)
    best = np.where(best_alert, u_if_alert, u_if_silent).sum()
    inaction = u_if_silent.sum()
    return {"alert": u_if_alert, "silent": u_if_silent, "best": best, "inaction": inaction}


def normalized_utility(df: pd.DataFrame, pred_col: str = "alert", ctx: dict = None) -> float:
    """Normalised utility over all patients: (model - none) / (best - none)."""
    ctx = ctx or _utility_context(df)
    preds = df[pred_col].values.astype(bool)
    observed = np.where(preds, ctx["alert"], ctx["silent"]).sum()
    denom = ctx["best"] - ctx["inaction"]
    return float((observed - ctx["inaction"]) / denom) if denom else float("nan")


def choose_threshold(df: pd.DataFrame, prob_col: str = "prob") -> float:
    """Pick the alert threshold that maximises utility on validation patients."""
    ctx = _utility_context(df)
    prob = df[prob_col].values
    best_t, best_u = 0.5, -np.inf
    for t in np.unique(np.quantile(prob, np.linspace(0.50, 0.995, 100))):
        u = normalized_utility(df.assign(alert=prob >= t), ctx=ctx)
        if u > best_u:
            best_t, best_u = float(t), u
    return best_t


def patient_level(df: pd.DataFrame) -> dict:
    """Patient-level alerting performance and lead time before onset.

    A septic patient counts as detected only if an alert fires in the
    clinically useful window: from 12 h before onset to 3 h after (the same
    window the PhysioNet score rewards). Alerts days earlier are not counted
    as detections, because they are indistinguishable from false alarms.
    """
    rows = []
    for pid, g in df.groupby("patient_id", sort=False):
        labels, alerts, hours = g[LABEL].values, g["alert"].values, g["hour_idx"].values
        septic = bool(labels.any())
        if septic:
            onset = hours[np.argmax(labels)] + LABEL_LEAD_HOURS
            window = (hours >= onset + DT_EARLY) & (hours <= onset + DT_LATE)
            fired = bool(alerts[window].any())
            lead = onset - hours[window][np.argmax(alerts[window])] if fired else np.nan
            septic_on_arrival = hours[np.argmax(labels)] == hours.min()
        else:
            fired, lead, septic_on_arrival = bool(alerts.any()), np.nan, False
        rows.append((pid, septic, fired, lead, septic_on_arrival))
    p = pd.DataFrame(rows, columns=["patient_id", "septic", "alerted", "lead_hours", "septic_on_arrival"])
    septic, healthy = p[p.septic], p[~p.septic]
    detected = septic[septic.alerted]
    return {
        "patients": len(p),
        "septic_patients": len(septic),
        "patient_sensitivity": float(septic.alerted.mean()) if len(septic) else float("nan"),
        "patient_specificity": float(1 - healthy.alerted.mean()) if len(healthy) else float("nan"),
        "median_lead_hours": float(detected.lead_hours.median()) if len(detected) else float("nan"),
        "detected_6h_early_pct": float((septic.lead_hours >= 6).mean()) if len(septic) else float("nan"),
        "_per_patient": p,
    }


def evaluate(df: pd.DataFrame, threshold: float) -> dict:
    """All metrics for a frame with columns patient_id, hour_idx, SepsisLabel, prob."""
    df = df.assign(alert=(df["prob"] >= threshold).astype(int))
    y, prob, alert = df[LABEL].values, df["prob"].values, df["alert"].values
    two_classes = len(np.unique(y)) == 2
    metrics = {
        "threshold": threshold,
        "auroc": float(roc_auc_score(y, prob)) if two_classes else float("nan"),
        "auprc": float(average_precision_score(y, prob)) if two_classes else float("nan"),
        "prevalence": float(y.mean()),
        "brier": float(brier_score_loss(y, prob)),
        "hour_sensitivity": float(recall_score(y, alert, zero_division=0)),
        "hour_ppv": float(precision_score(y, alert, zero_division=0)),
        "hour_f1": float(f1_score(y, alert, zero_division=0)),
        "hour_specificity": float(((alert == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
        "utility": normalized_utility(df),
    }
    metrics.update(patient_level(df))
    return metrics
