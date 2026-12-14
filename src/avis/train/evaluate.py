"""End-to-end evaluation of a Model 2 checkpoint: decision metrics + report grounding."""
from __future__ import annotations

import time
from collections import defaultdict

from avis.eval.faithfulness import report_stats
from avis.eval.metrics import evaluate
from avis.llm.prompt import parse_output
from avis.llm.score import build_prompt, predict_decision


def evaluate_model(model, tok, rows: list[dict], n_generate: int = 50, max_new_tokens: int = 160) -> dict:
    import torch

    model.eval()
    t0 = time.time()
    preds = [predict_decision(model, tok, build_prompt(r["input"])) for r in rows]
    sec = (time.time() - t0) / max(len(rows), 1)
    m = evaluate([r["gold"] for r in rows], preds)
    m["seconds_per_decision"] = round(sec, 3)

    by = defaultdict(lambda: [0, 0])
    for r, p in zip(rows, preds):
        by[r["scenario"]][0] += p == r["gold"]
        by[r["scenario"]][1] += 1
    m["by_scenario"] = {k: round(a / n, 3) for k, (a, n) in sorted(by.items())}

    gen_rows, t0 = [], time.time()
    for r, p in zip(rows[:n_generate], preds[:n_generate]):
        enc = tok(build_prompt(r["input"]), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        gen_rows.append({"id": r["id"], "scenario": r["scenario"], "gold": r["gold"], "input": r["input"],
                         "scored": p, "output": parse_output(text), "raw": text[:400]})
    m["report"] = report_stats(gen_rows)
    m["report"]["seconds_per_generation"] = round((time.time() - t0) / max(len(gen_rows), 1), 2)
    m["examples"] = [{k: g[k] for k in ("id", "scenario", "gold", "scored", "output")} for g in gen_rows[:8]]
    return m
