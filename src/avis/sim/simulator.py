"""Synthetic semantic-event generator for training and evaluating Model 2.

Each sample is built in two layers:
  1. A latent *scenario* (the true story, e.g. "fall, nobody comes") fixes the ground-truth label.
  2. An *observation* layer turns that story into the event stream Model 1 would emit,
     with realistic perception noise: dropped events, timing jitter, confidence jitter,
     short posture flickers and spurious low-confidence object detections.

The label always comes from layer 1, never from the noisy stream. This is what makes the task
non-trivial: a rule engine reading the noisy stream will make mistakes that a better reasoner
(Model 2) can avoid.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from avis.events.schema import (Decision, EventType as E, Label, Posture as P, Sample,
                                SemanticEvent, Surface as S)

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "environments"


@dataclass
class Environment:
    id: str
    name_tr: str
    rest_surfaces: list[str]
    seating: list[str]
    escalate_after_s: float
    critical_objects: list[str]


def load_environments(config_dir: Path = CONFIG_DIR) -> dict[str, Environment]:
    envs = {}
    for f in sorted(config_dir.glob("*.yaml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        envs[d["id"]] = Environment(**d)
    return envs


@dataclass
class NoiseConfig:
    p_drop: float = 0.08          # probability an event is lost (ENTER/EXIT never dropped)
    time_jitter_s: float = 0.4
    p_flicker: float = 0.15       # per sample: a short false posture change that reverts
    p_spurious_object: float = 0.10  # per sample: one low-confidence critical-object false positive


CLEAN = NoiseConfig(0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------- scenarios
# Each returns (events, label) in clean form, or None if the scenario does not fit the environment.

def _enter(t, tr, posture=P.STANDING, surface=S.FLOOR):
    return [SemanticEvent(t, E.ENTER, tr), SemanticEvent(t + 0.5, E.STATE, tr, posture, surface)]


def sc_empty(env, rng, W):
    return [], Label(Decision.NORMAL, "empty_scene")


def sc_walk_through(env, rng, W):
    t0 = rng.uniform(1, 15)
    ev = _enter(t0, 1)
    ev.append(SemanticEvent(t0 + rng.uniform(5, 25), E.EXIT, 1))
    return ev, Label(Decision.NORMAL, "routine_activity", 1)


def sc_sit_rest(env, rng, W):
    if not env.seating:
        return None
    seat = S(rng.choice(env.seating))
    t0 = rng.uniform(1, 10)
    ev = _enter(t0, 1)
    t1 = t0 + rng.uniform(3, 8)
    ev.append(SemanticEvent(t1, E.STATE, 1, P.SITTING, seat))
    ev.append(SemanticEvent(t1 + rng.uniform(15, 30), E.IMMOBILE, 1, duration_s=round(rng.uniform(15, 30), 1)))
    return ev, Label(Decision.NORMAL, "resting_expected_place", 1)


def sc_lie_rest(env, rng, W):
    if not env.rest_surfaces:
        return None
    surf = S(rng.choice(env.rest_surfaces))
    t0 = rng.uniform(1, 10)
    ev = _enter(t0, 1)
    t1 = t0 + rng.uniform(3, 8)
    ev.append(SemanticEvent(t1, E.STATE, 1, P.SITTING, surf))
    t2 = t1 + rng.uniform(2, 5)
    ev.append(SemanticEvent(t2, E.STATE, 1, P.LYING, surf))
    d = rng.uniform(env.escalate_after_s + 5, env.escalate_after_s + 25)
    if t2 + d < W:
        ev.append(SemanticEvent(t2 + d, E.IMMOBILE, 1, duration_s=round(d, 1)))
    return ev, Label(Decision.NORMAL, "lying_on_rest_surface", 1)


def _fall(env, rng, W):
    t0 = rng.uniform(1, 8)
    ev = _enter(t0, 1)
    tf = t0 + rng.uniform(3, 10)
    ev.append(SemanticEvent(tf, E.RAPID_DESCENT, 1))
    ev.append(SemanticEvent(tf + 0.8, E.STATE, 1, P.LYING, S.FLOOR))
    return ev, tf + 0.8


def sc_fall_recover(env, rng, W):
    ev, tl = _fall(env, rng, W)
    tu = tl + rng.uniform(3, min(10, env.escalate_after_s - 2))
    ev.append(SemanticEvent(tu, E.STATE, 1, P.SITTING, S.FLOOR))
    ev.append(SemanticEvent(tu + rng.uniform(2, 5), E.STATE, 1, P.STANDING, S.FLOOR))
    return ev, Label(Decision.CHECK, "fall_recovered", 1)


def sc_fall_assisted(env, rng, W):
    ev, tl = _fall(env, rng, W)
    ta = tl + rng.uniform(4, env.escalate_after_s - 2)
    ev += _enter(ta - 2, 2)
    ev.append(SemanticEvent(ta, E.PERSON_NEAR, 1, other_track=2))
    return ev, Label(Decision.CHECK, "fall_assisted", 1)


def sc_fall_unattended(env, rng, W):
    ev, tl = _fall(env, rng, W)
    if tl + env.escalate_after_s + 3 > W - 1:
        return None  # the window is too short to observe the escalation
    d = rng.uniform(env.escalate_after_s + 3, max(env.escalate_after_s + 4, W - tl - 1))
    ev.append(SemanticEvent(tl + d, E.IMMOBILE, 1, duration_s=round(d, 1)))
    return ev, Label(Decision.ESCALATE, "fall_no_assistance", 1)


def sc_slow_collapse_unattended(env, rng, W):
    """Person slides down (no RAPID_DESCENT) and stays on the floor: harder for fall-trigger rules."""
    t0 = rng.uniform(1, 8)
    ev = _enter(t0, 1)
    t1 = t0 + rng.uniform(3, 8)
    ev.append(SemanticEvent(t1, E.STATE, 1, P.SITTING, S.FLOOR))
    t2 = t1 + rng.uniform(2, 6)
    ev.append(SemanticEvent(t2, E.STATE, 1, P.LYING, S.FLOOR))
    if t2 + env.escalate_after_s + 3 > W - 1:
        return None
    d = rng.uniform(env.escalate_after_s + 3, max(env.escalate_after_s + 4, W - t2 - 1))
    ev.append(SemanticEvent(t2 + d, E.IMMOBILE, 1, duration_s=round(d, 1)))
    return ev, Label(Decision.ESCALATE, "collapse_no_assistance", 1)


def sc_repetitive_movement(env, rng, W):
    """Repeated sit/stand (e.g. stereotypic movement): must NOT be treated as danger."""
    if not env.seating:
        return None
    seat = S(rng.choice(env.seating))
    t = rng.uniform(1, 6)
    ev = _enter(t, 1)
    for _ in range(rng.randint(4, 8)):
        t += rng.uniform(2, 5)
        ev.append(SemanticEvent(t, E.STATE, 1, P.SITTING, seat))
        t += rng.uniform(2, 5)
        ev.append(SemanticEvent(t, E.STATE, 1, P.STANDING, S.FLOOR))
    return ev, Label(Decision.NORMAL, "repetitive_movement", 1)


def sc_critical_object(env, rng, W):
    obj = rng.choice(env.critical_objects)
    t0 = rng.uniform(1, 10)
    ev = _enter(t0, 1)
    t1 = t0 + rng.uniform(2, 15)
    for k in range(3):  # sustained, high-confidence detections
        ev.append(SemanticEvent(t1 + 0.3 * k, E.CRITICAL_OBJECT, 1, object_class=obj,
                                conf=round(rng.uniform(0.75, 0.97), 2)))
    return ev, Label(Decision.CRITICAL, f"critical_object_{obj}", 1)


def sc_camera_blocked(env, rng, W):
    t = rng.uniform(5, 40)
    return [SemanticEvent(t, E.CAMERA_HEALTH, object_class="blocked")], Label(Decision.CHECK, "camera_health")


SCENARIOS = {
    "empty": (sc_empty, 0.5),
    "walk_through": (sc_walk_through, 1.5),
    "sit_rest": (sc_sit_rest, 1.0),
    "lie_rest": (sc_lie_rest, 1.0),
    "repetitive_movement": (sc_repetitive_movement, 0.7),
    "fall_recover": (sc_fall_recover, 1.0),
    "fall_assisted": (sc_fall_assisted, 1.0),
    "fall_unattended": (sc_fall_unattended, 1.0),
    "slow_collapse_unattended": (sc_slow_collapse_unattended, 0.7),
    "critical_object": (sc_critical_object, 0.6),
    "camera_blocked": (sc_camera_blocked, 0.3),
}


# ---------------------------------------------------------------- observation noise

def _observe(events: list[SemanticEvent], env: Environment, rng: random.Random,
             noise: NoiseConfig, W: float) -> list[SemanticEvent]:
    out = []
    for e in events:
        if e.type not in (E.ENTER, E.EXIT, E.CRITICAL_OBJECT) and rng.random() < noise.p_drop:
            continue
        t = min(W, max(0.0, e.t + rng.gauss(0, noise.time_jitter_s)))
        conf = e.conf if e.type == E.CRITICAL_OBJECT else round(min(0.99, max(0.3, rng.gauss(0.88, 0.07))), 2)
        out.append(SemanticEvent(round(t, 1), e.type, e.track, e.posture, e.surface,
                                 e.duration_s, e.other_track, e.object_class, conf))
    persons = sorted({e.track for e in events if e.track is not None})
    if persons and rng.random() < noise.p_flicker:
        tr = rng.choice(persons)
        t = rng.uniform(2, W - 3)
        out.append(SemanticEvent(round(t, 1), E.STATE, tr, P.LYING, S.FLOOR, conf=round(rng.uniform(0.35, 0.6), 2)))
        out.append(SemanticEvent(round(t + rng.uniform(0.3, 1.2), 1), E.STATE, tr, P.STANDING, S.FLOOR,
                                 conf=round(rng.uniform(0.6, 0.9), 2)))
    if rng.random() < noise.p_spurious_object and env.critical_objects:
        out.append(SemanticEvent(round(rng.uniform(1, W - 1), 1), E.CRITICAL_OBJECT,
                                 persons[0] if persons else None,
                                 object_class=rng.choice(env.critical_objects),
                                 conf=round(rng.uniform(0.3, 0.55), 2)))
    # causality: nothing about a person may be reported before that person ENTERs
    enter_t = {e.track: e.t for e in out if e.type == E.ENTER}
    for e in out:
        if e.track in enter_t and e.type != E.ENTER and e.t < enter_t[e.track]:
            e.t = enter_t[e.track]
    out.sort(key=lambda e: (e.t, e.type != E.ENTER))
    return out


# ---------------------------------------------------------------- public API

def generate(n: int, seed: int = 0, window_s: float = 60.0, noise: NoiseConfig | None = None,
             environments: dict[str, Environment] | None = None,
             scenarios: list[str] | None = None) -> list[Sample]:
    rng = random.Random(seed)
    envs = environments or load_environments()
    noise = noise or NoiseConfig()
    names = scenarios or list(SCENARIOS)
    weights = [SCENARIOS[s][1] for s in names]
    samples: list[Sample] = []
    while len(samples) < n:
        env = envs[rng.choice(sorted(envs))]
        name = rng.choices(names, weights)[0]
        res = SCENARIOS[name][0](env, rng, window_s)
        if res is None:
            continue
        clean, label = res
        clean = [e for e in clean if e.t <= window_s]
        sid = f"s{seed:03d}-{len(samples):06d}"
        samples.append(Sample(sid, env.id, f"CAM-{rng.randint(1, 12):02d}", window_s, name,
                              _observe(clean, env, rng, noise, window_s), label))
    return samples
