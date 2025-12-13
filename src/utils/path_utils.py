"""Helpers for resolving repository workspace paths.

These utilities centralize how pipeline paths are built so callers don't
need to sprinkle string concatenation or hard-coded separators.  They also
provide an opt-in environment variable (`SFS_WORKSPACE_ROOT`) for choosing a
workspace root without editing Python files.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


ENV_WORKSPACE_ROOT = "SFS_WORKSPACE_ROOT"


def resolve_workspace_root(config_root: Optional[str]) -> Path:
    """Return the workspace root path.

    Priority is environment variable -> config file value -> current working
    directory.  The path is expanded (to handle ``~``) and resolved.
    """

    candidate = os.environ.get(ENV_WORKSPACE_ROOT, config_root)
    if candidate:
        return Path(candidate).expanduser().resolve()
    return Path.cwd()


class WorkspacePaths:
    """Small helper for constructing and creating pipeline directories."""

    def __init__(self, workspace_root: Path, siteid: Optional[str], tileid: int, sel: int):
        self.workspace_root = workspace_root
        self.siteid = siteid
        self.tileid = tileid
        self.sel = sel

    @property
    def rootdir(self) -> Path:
        return self.workspace_root / "root"

    @property
    def procroot(self) -> Path:
        return self.workspace_root / "proc"

    @property
    def procdir(self) -> Path:
        return self.procroot / f"tile_{self.tileid}"

    @property
    def seldir(self) -> Path:
        return self.procdir / f"sel_{self.sel}"

    @staticmethod
    def _with_sep(path: Path) -> str:
        path_str = str(path)
        if not path_str.endswith(os.sep):
            return f"{path_str}{os.sep}"
        return path_str

    @property
    def rootdir_str(self) -> str:
        return self._with_sep(self.rootdir)

    @property
    def procdir_str(self) -> str:
        return self._with_sep(self.procdir)

    @property
    def procroot_str(self) -> str:
        return self._with_sep(self.procroot)

    @property
    def seldir_str(self) -> str:
        return self._with_sep(self.seldir)

    def ensure_directories(self) -> None:
        for path in (self.rootdir, self.procdir, self.seldir):
            path.mkdir(parents=True, exist_ok=True)

    def config_output_path(self, siteid: Optional[str]) -> Path:
        if siteid is None:
            return self.procdir / "final_config.yaml"
        return self.procdir / f"final_config_{siteid}.yaml"
