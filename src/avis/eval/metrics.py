"""Safety-oriented metrics for Model 2.

Accuracy alone hides what matters here. We report:
  - false_alarm_rate: gold NORMAL, predicted anything else           (alarm fatigue)
  - missed_severe_rate: gold ESCALATE/CRITICAL, predicted NORMAL     (the dangerous error)
  - under_escalation_rate: gold ESCALATE, predicted NORMAL or CHECK
  - per-class precision / recall / F1, macro-F1, confusion matrix
  - invalid_rate: outputs that could not be parsed into a decision
"""
from __future__ import annotations

from collections import Counter

CLASSES = ["NORMAL", "CHECK", "ESCALATE", "CRITICAL"]


def evaluate(gold: list[str], pred: list[str | None]) -> dict:
    assert len(gold) == len(pred)
    n = len(gold)
    invalid = sum(p is None for p in pred)
    pred = [p if p is not None else "INVALID" for p in pred]
    cm = {g: Counter() for g in CLASSES}
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    per = {}
    for c in CLASSES:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in CLASSES if g != c)
        fn = sum(cm[c].values()) - tp
        p_ = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": round(p_, 3), "recall": round(r_, 3),
                  "f1": round(2 * p_ * r_ / (p_ + r_), 3) if p_ + r_ else 0.0, "support": tp + fn}
    normal = [p for g, p in zip(gold, pred) if g == "NORMAL"]
    severe = [p for g, p in zip(gold, pred) if g in ("ESCALATE", "CRITICAL")]
    esc = [p for g, p in zip(gold, pred) if g == "ESCALATE"]
    return {
        "n": n,
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / n, 4),
        "macro_f1": round(sum(per[c]["f1"] for c in CLASSES) / len(CLASSES), 4),
        "false_alarm_rate": round(sum(p != "NORMAL" for p in normal) / max(len(normal), 1), 4),
        "missed_severe_rate": round(sum(p == "NORMAL" for p in severe) / max(len(severe), 1), 4),
        "under_escalation_rate": round(sum(p in ("NORMAL", "CHECK") for p in esc) / max(len(esc), 1), 4),
        "invalid_rate": round(invalid / n, 4),
        "per_class": per,
        "confusion": {g: dict(cm[g]) for g in CLASSES},
    }


def format_table(name: str, m: dict) -> str:
    return (f"{name:<28} acc={m['accuracy']:.3f}  macroF1={m['macro_f1']:.3f}  "
            f"false-alarm={m['false_alarm_rate']:.3f}  missed-severe={m['missed_severe_rate']:.3f}  "
            f"under-esc={m['under_escalation_rate']:.3f}  invalid={m['invalid_rate']:.3f}")
