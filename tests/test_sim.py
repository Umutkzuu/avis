import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avis.baselines.rules import decide  # noqa: E402
from avis.events.schema import Decision, SemanticEvent  # noqa: E402
from avis.sim.simulator import CLEAN, SCENARIOS, generate, load_environments  # noqa: E402

ENVS = load_environments()


def test_environments_load():
    assert len(ENVS) == 7 and "care_center_common" in ENVS


def test_deterministic():
    a = [s.to_dict() for s in generate(50, seed=7)]
    b = [s.to_dict() for s in generate(50, seed=7)]
    assert a == b


def test_roundtrip_and_ordering():
    for s in generate(200, seed=1):
        ts = [e.t for e in s.events]
        assert ts == sorted(ts) and all(0 <= t <= s.window_s for t in ts)
        for e in s.events:
            assert SemanticEvent.from_dict(e.to_dict()) == e


def test_all_scenarios_and_decisions_appear():
    ss = generate(3000, seed=2)
    assert set(Counter(s.scenario for s in ss)) == set(SCENARIOS)
    assert set(Counter(s.label.decision for s in ss)) == set(Decision)


def test_rules_perfect_on_clean_streams():
    """Without perception noise the rule engine must agree with ground truth; noise is what makes it hard."""
    ss = generate(2000, seed=3, noise=CLEAN)
    wrong = [s for s in ss if decide(s.events, ENVS[s.environment], s.window_s).decision != s.label.decision]
    assert not wrong, [(w.scenario, w.environment) for w in wrong[:5]]


def test_noise_makes_rules_imperfect():
    ss = generate(2000, seed=4)
    acc = sum(decide(s.events, ENVS[s.environment], s.window_s).decision == s.label.decision for s in ss) / len(ss)
    assert 0.6 < acc < 0.98, acc


def test_enter_precedes_person_events():
    for s in generate(500, seed=5):
        seen = set()
        for e in s.events:
            if e.type.value == "ENTER":
                seen.add(e.track)
            elif e.track is not None and e.type.value != "CRITICAL_OBJECT":
                assert e.track in seen, (s.sample_id, e)
