"""Generate train/val/test JSONL for Model 2 and report how the rule baseline does.

    python scripts/make_dataset.py --out data/events --n 5000
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avis.baselines.rules import decide                     # noqa: E402
from avis.sim.simulator import generate, load_environments  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/events")
ap.add_argument("--n", type=int, default=5000)
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
envs = load_environments()
splits = {"train": (int(args.n * 0.8), 1), "val": (int(args.n * 0.1), 2), "test": (int(args.n * 0.1), 3)}
for split, (n, seed) in splits.items():
    samples = generate(n, seed=seed, environments=envs)
    with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    gold = Counter(s.label.decision.value for s in samples)
    ok = sum(decide(s.events, envs[s.environment], s.window_s).decision == s.label.decision for s in samples)
    print(f"{split:5s} n={n:5d}  labels={dict(gold)}  rule-baseline acc={ok/n:.3f}")
