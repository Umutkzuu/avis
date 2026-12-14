"""Build Model 2 datasets (input text + JSON target) and score the rule baseline.

    python scripts/make_sft.py --out "$AVIS_DATA/sft" --n 5000
Same seeds -> identical data on Mac and on Colab.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avis.baselines.rules import decide                         # noqa: E402
from avis.eval.metrics import evaluate, format_table            # noqa: E402
from avis.llm.prompt import render_input, target_json          # noqa: E402
from avis.sim.simulator import generate, load_environments     # noqa: E402

SPLITS = {"train": (0.8, 1), "val": (0.1, 2), "test": (0.1, 3)}


def build(n_total: int):
    envs = load_environments()
    out = {}
    for split, (frac, seed) in SPLITS.items():
        rows = []
        for s in generate(int(n_total * frac), seed=seed, environments=envs):
            env = envs[s.environment]
            rows.append({"id": s.sample_id, "environment": s.environment, "scenario": s.scenario,
                         "gold": s.label.decision.value, "input": render_input(s, env),
                         "target": target_json(s, env),
                         "rule_pred": decide(s.events, env, s.window_s).decision.value})
        out[split] = rows
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    data = build(a.n)
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        with open(o / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        m = evaluate([r["gold"] for r in rows], [r["rule_pred"] for r in rows])
        print(format_table(f"rules / {split}", m))
    json.dump(evaluate([r["gold"] for r in data["test"]], [r["rule_pred"] for r in data["test"]]),
              open(o / "rules_test_metrics.json", "w"), indent=1)
