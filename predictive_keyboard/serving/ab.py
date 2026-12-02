"""A/B testing and shadow deployment control.

Modes
-----
``off``     every request is served by the control (active) model
``ab``      a hashed fraction of requests is served by the candidate model
``shadow``  every response comes from control, but the candidate also
            predicts on the same input and the agreement is recorded --
            the blueprint's "shadow mode: de-risk model updates"

Assignment is deterministic (md5 bucketing) so the same request_id always
lands in the same arm.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Experiment:
    name: str = "none"
    mode: str = "off"           # off | ab | shadow
    control_version: str | None = None
    candidate_version: str | None = None
    candidate_traffic: float = 0.3

    def assign(self, request_key: str) -> str:
        """Deterministic arm assignment for A/B traffic."""
        if self.mode != "ab" or not self.candidate_version:
            return "control"
        bucket = int(hashlib.md5(request_key.encode("utf-8")).hexdigest(), 16) % 100
        return "candidate" if bucket < int(self.candidate_traffic * 100) else "control"


def load_experiment(path: str | Path) -> Experiment:
    path = Path(path)
    if path.exists():
        return Experiment(**json.loads(path.read_text(encoding="utf-8")))
    return Experiment()


def save_experiment(experiment: Experiment, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(experiment), indent=2), encoding="utf-8")
