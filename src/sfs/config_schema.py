"""Validation helpers for SfS configuration values.

These helpers purposefully avoid any third-party dependencies so they can run
in minimal environments while still surfacing obvious mistakes (e.g., wrong
step strings, missing mandatory identifiers, accidental absolute paths baked
into config files). The validators intentionally cover only the core fields
used by :class:`sfs.site.Site`; additional fields can be added incrementally as
we modularize the pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

from sfs.pipeline import STAGE_ORDER, parse_steps_to_bitmap


@dataclass
class SfsConfigModel:
    """Lightweight, dependency-free config container."""

    site: str
    tileid: str
    sel: int
    rootroot: Optional[str] = None
    steps_to_run: Optional[str] = None
    extras: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rootroot = self._validate_rootroot(self.rootroot)
        self.steps_to_run = self._validate_steps(self.steps_to_run)

    @staticmethod
    def _validate_rootroot(value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        cleaned = value.rstrip(os.sep)
        if os.path.isabs(cleaned):
            # Absolute paths are allowed only via environment/CLI to keep configs portable
            raise ValueError(
                "Absolute paths should not be baked into configuration; "
                "set SFS_WORKSPACE_ROOT or pass --rootroot instead."
            )
        return cleaned

    @staticmethod
    def _validate_steps(value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        bitmap, _ = parse_steps_to_bitmap(value)
        return bitmap


def validate_config(data: dict) -> SfsConfigModel:
    """Return a validated configuration model.

    Parameters
    ----------
    data: dict
        Raw configuration dictionary prior to being set on :class:`sfs.config.SfsOpt`.
    """

    required = {"site", "tileid", "sel"}
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing required configuration keys: {missing}")

    known_fields = {key: data.get(key) for key in required | {"rootroot", "steps_to_run"}}
    extras = {k: v for k, v in data.items() if k not in known_fields}

    model = SfsConfigModel(**known_fields, extras=extras)

    # Attach extras for parity with permissive pydantic model behaviour
    for key, value in extras.items():
        setattr(model, key, value)

    return model
