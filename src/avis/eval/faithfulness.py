"""Is the generated Turkish report grounded in the event stream?

unsupported_number: a number in the report that does not appear in the input (invented time/duration).
decision_mismatch:  JSON decision differs from the scored decision (self-inconsistency).
"""
from __future__ import annotations

import re


def unsupported_numbers(report: str, input_text: str) -> list[str]:
    nums = re.findall(r"\d+", report.replace("Kişi#", "Kişi "))
    body = input_text
    return [n for n in nums if n not in body]


def report_stats(rows: list[dict]) -> dict:
    """rows: {"input", "output": parsed JSON or None, "scored": str}"""
    n = len(rows)
    valid = [r for r in rows if r["output"] and isinstance(r["output"].get("report"), str)]
    unsup = [r for r in valid if unsupported_numbers(r["output"]["report"], r["input"])]
    mism = [r for r in valid if r["output"]["decision"] != r["scored"]]
    return {"n": n, "valid_json_rate": round(len(valid) / max(n, 1), 4),
            "unsupported_number_rate": round(len(unsup) / max(len(valid), 1), 4),
            "decision_mismatch_rate": round(len(mism) / max(len(valid), 1), 4)}
