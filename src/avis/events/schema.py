"""Semantic event schema: the contract between Model 1 (perception) and Model 2 (reasoning).

Model 1 never sends raw frames to Model 2. It sends a sparse stream of *semantic deltas*:
an event is emitted only when something meaningful changes (Semantic Delta Encoding).
The same schema is produced by the simulator (for training/evaluating Model 2) and by the
real perception pipeline (camera), so Model 2 cannot tell them apart.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EventType(str, Enum):
    ENTER = "ENTER"                    # a tracked person appears
    EXIT = "EXIT"                      # a tracked person leaves the view
    STATE = "STATE"                    # posture and/or surface changed
    RAPID_DESCENT = "RAPID_DESCENT"    # fast downward motion of the body (fall-like)
    IMMOBILE = "IMMOBILE"              # no significant motion for `duration_s` seconds
    PERSON_NEAR = "PERSON_NEAR"        # another person came within reach of `track`
    CRITICAL_OBJECT = "CRITICAL_OBJECT"  # detector saw a critical object class
    CAMERA_HEALTH = "CAMERA_HEALTH"    # camera blocked / dark / frozen


class Posture(str, Enum):
    STANDING = "standing"
    SITTING = "sitting"
    LYING = "lying"
    UNKNOWN = "unknown"


class Surface(str, Enum):
    FLOOR = "floor"
    BED = "bed"
    CHAIR = "chair"
    WHEELCHAIR = "wheelchair"
    MAT = "mat"
    UNKNOWN = "unknown"


class Decision(str, Enum):
    NORMAL = "NORMAL"        # nothing to do
    CHECK = "CHECK"          # notify on-duty staff to check
    ESCALATE = "ESCALATE"    # no assistance observed: notify second responder / supervisor
    CRITICAL = "CRITICAL"    # fast path (interrupt), never waits for Model 2


@dataclass
class SemanticEvent:
    t: float                       # seconds since window start
    type: EventType
    track: int | None = None       # person track id (None for scene-level events)
    posture: Posture | None = None
    surface: Surface | None = None
    duration_s: float | None = None
    other_track: int | None = None
    object_class: str | None = None
    conf: float = 1.0              # detector / tracker confidence

    def to_dict(self) -> dict[str, Any]:
        d = {k: (v.value if isinstance(v, Enum) else v) for k, v in asdict(self).items()}
        return {k: v for k, v in d.items() if v is not None}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "SemanticEvent":
        d = dict(d)
        d["type"] = EventType(d["type"])
        if "posture" in d:
            d["posture"] = Posture(d["posture"])
        if "surface" in d:
            d["surface"] = Surface(d["surface"])
        return SemanticEvent(**d)


@dataclass
class Label:
    decision: Decision
    reason: str                    # short machine-readable reason code
    track: int | None = None       # person the decision is about

    def to_dict(self) -> dict[str, Any]:
        return {"decision": self.decision.value, "reason": self.reason, "track": self.track}


@dataclass
class Sample:
    """One training / evaluation example for Model 2."""
    sample_id: str
    environment: str
    camera_id: str
    window_s: float
    scenario: str                  # latent ground-truth story (hidden from Model 2)
    events: list[SemanticEvent] = field(default_factory=list)
    label: Label | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "environment": self.environment,
            "camera_id": self.camera_id,
            "window_s": self.window_s,
            "scenario": self.scenario,
            "events": [e.to_dict() for e in self.events],
            "label": self.label.to_dict() if self.label else None,
        }
