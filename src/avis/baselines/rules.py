"""Rule-based Model 2 baseline: what a hand-written rule engine decides from the *observed* stream.

This is the bar Bilge has to beat. It is deliberately reasonable, not a straw man.
"""
from __future__ import annotations

from avis.events.schema import Decision, EventType as E, Label, Posture as P, SemanticEvent, Surface as S
from avis.sim.simulator import Environment

CRITICAL_CONF = 0.5


def decide(events: list[SemanticEvent], env: Environment, window_s: float = 60.0) -> Label:
    for e in events:
        if e.type == E.CRITICAL_OBJECT and e.object_class in env.critical_objects and e.conf >= CRITICAL_CONF:
            return Label(Decision.CRITICAL, f"critical_object_{e.object_class}", e.track)
    if any(e.type == E.CAMERA_HEALTH for e in events):
        return Label(Decision.CHECK, "camera_health")

    tracks = sorted({e.track for e in events if e.track is not None})
    for tr in tracks:
        mine = [e for e in events if e.track == tr]
        descent = next((e for e in mine if e.type == E.RAPID_DESCENT), None)
        floor = next((e for e in mine if e.type == E.STATE and e.posture == P.LYING and e.surface == S.FLOOR), None)
        start = descent or floor
        if start is None:
            continue
        after = [e for e in mine if e.t > start.t]
        if any(e.type == E.PERSON_NEAR for e in after):
            return Label(Decision.CHECK, "fall_assisted", tr)
        if any(e.type == E.IMMOBILE and (e.duration_s or 0) >= env.escalate_after_s for e in after):
            return Label(Decision.ESCALATE, "fall_no_assistance", tr)
        if any(e.type == E.STATE and e.posture in (P.SITTING, P.STANDING) for e in after):
            return Label(Decision.CHECK, "fall_recovered", tr)
        if window_s - start.t >= env.escalate_after_s:
            return Label(Decision.ESCALATE, "fall_no_assistance", tr)
        return Label(Decision.CHECK, "possible_fall", tr)
    return Label(Decision.NORMAL, "no_risk_observed")
