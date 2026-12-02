"""Model Registry: versioned artifact store with activation / candidate slots.

Mirrors the "Model Registry" component of the ML system design blueprint:
every trained run lands here as an immutable version with its metrics, and
serving only ever points at *activated* versions. Shadow/A-B candidates get
the separate ``candidate`` slot so a new model can be exercised without
affecting users until it is promoted.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from .model import PredictiveKeyboard, load_checkpoint, save_checkpoint

MANIFEST = "manifest.json"


class ModelRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._manifest = self._load_manifest()

    # ------------------------------------------------------------- manifest
    def _load_manifest(self) -> dict:
        path = self.root / MANIFEST
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {"active_version": None, "candidate_version": None, "versions": {}}

    def _save_manifest(self) -> None:
        (self.root / MANIFEST).write_text(json.dumps(self._manifest, indent=2), encoding="utf-8")

    def _sync(self) -> None:
        """Re-read the manifest from disk.

        Training jobs may run in another thread/process and register versions
        after this instance loaded its copy -- the on-disk manifest is the
        source of truth.
        """
        self._manifest = self._load_manifest()

    # ------------------------------------------------------------- write
    def next_version_name(self) -> str:
        existing = [int(v[1:]) for v in self._manifest["versions"] if v.startswith("v") and v[1:].isdigit()]
        return f"v{max(existing, default=0) + 1}"

    def save_version(self, model: PredictiveKeyboard, meta: dict, name: str | None = None) -> str:
        with self._lock:
            self._sync()
            name = name or self.next_version_name()
            vdir = self.root / name
            vdir.mkdir(parents=True, exist_ok=True)
            save_checkpoint(model, vdir / "model.pt")
            record = {
                "name": name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "model_config": model.config(),
                "parameters": model.count_parameters(),
                **meta,
            }
            (vdir / "meta.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            self._manifest["versions"][name] = {
                "created_at": record["created_at"],
                "metrics": meta.get("metrics", {}),
                "hyperparams": meta.get("hyperparams", {}),
                "history": meta.get("history", []),
                "parameters": record["parameters"],
            }
            if self._manifest["active_version"] is None:
                self._manifest["active_version"] = name
            self._save_manifest()
            return name

    # ------------------------------------------------------------- pointers
    def activate(self, name: str) -> None:
        with self._lock:
            self._sync()
            if name not in self._manifest["versions"]:
                raise KeyError(f"unknown model version: {name}")
            self._manifest["active_version"] = name
            if self._manifest.get("candidate_version") == name:
                self._manifest["candidate_version"] = None
            self._save_manifest()

    def set_candidate(self, name: str | None) -> None:
        with self._lock:
            self._sync()
            if name is not None and name not in self._manifest["versions"]:
                raise KeyError(f"unknown model version: {name}")
            self._manifest["candidate_version"] = name
            self._save_manifest()

    def get_active_version(self) -> str | None:
        with self._lock:
            self._sync()
            return self._manifest.get("active_version")

    def get_candidate_version(self) -> str | None:
        with self._lock:
            self._sync()
            return self._manifest.get("candidate_version")

    # ------------------------------------------------------------- read
    def list_versions(self) -> dict:
        with self._lock:
            self._sync()
            return dict(self._manifest["versions"])

    def status(self) -> dict:
        with self._lock:
            self._sync()
            out = {}
            for name in self._manifest["versions"]:
                role = "active" if name == self._manifest["active_version"] else (
                    "candidate" if name == self._manifest.get("candidate_version") else "archived"
                )
                out[name] = {**self._manifest["versions"][name], "role": role}
            return out

    def version_dir(self, name: str) -> Path:
        return self.root / name

    def load_model(self, name: str) -> PredictiveKeyboard:
        path = self.version_dir(name) / "model.pt"
        if not path.exists():
            raise FileNotFoundError(f"no artifact for version {name}")
        return load_checkpoint(path)

    def load_meta(self, name: str) -> dict:
        path = self.version_dir(name) / "meta.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
