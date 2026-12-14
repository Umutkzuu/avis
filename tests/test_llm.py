import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avis.eval.metrics import evaluate  # noqa: E402
from avis.llm.prompt import parse_output, render_input, target_json  # noqa: E402
from avis.sim.simulator import generate, load_environments  # noqa: E402

ENVS = load_environments()


def test_targets_are_valid_json_and_parse_back():
    for s in generate(400, seed=11):
        env = ENVS[s.environment]
        t = target_json(s, env)
        obj = parse_output("bla bla " + t + " trailing")
        assert obj and obj["decision"] == s.label.decision.value
        assert obj["report"] and "{" not in obj["report"]
        assert "scenario" not in render_input(s, env) and s.scenario not in render_input(s, env)


def test_parse_rejects_garbage():
    assert parse_output("no json here") is None
    assert parse_output('{"decision": "MAYBE"}') is None
    assert parse_output('x {"a": {"b": 1}} {"decision": "CHECK"}')["decision"] == "CHECK"


def test_report_numbers_come_from_observed_events():
    """Every number in a reference report must appear in the rendered input (no invented facts)."""
    import re
    for s in generate(600, seed=12):
        env = ENVS[s.environment]
        rep = json.loads(target_json(s, env))["report"]
        inp = render_input(s, env)
        for num in re.findall(r"\d+", rep.replace("Kişi#", "")):
            assert num in inp, (num, rep)


def test_metrics_basic():
    m = evaluate(["NORMAL", "NORMAL", "ESCALATE", "CRITICAL"], ["CHECK", "NORMAL", "NORMAL", None])
    assert m["false_alarm_rate"] == 0.5 and m["missed_severe_rate"] == 0.5 and m["invalid_rate"] == 0.25
