"""Unit tests for workspace path helpers."""

import os
from pathlib import Path

import pytest

from utils.path_utils import ENV_WORKSPACE_ROOT, WorkspacePaths, resolve_workspace_root


def test_resolve_workspace_root_prefers_environment(monkeypatch, tmp_path):
    env_root = tmp_path / "env_root"
    config_root = tmp_path / "config_root"
    env_root.mkdir()
    config_root.mkdir()

    monkeypatch.setenv(ENV_WORKSPACE_ROOT, str(env_root))

    resolved = resolve_workspace_root(str(config_root))

    assert resolved == env_root.resolve()


def test_resolve_workspace_root_uses_config_when_no_env(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_WORKSPACE_ROOT, raising=False)

    resolved = resolve_workspace_root(str(tmp_path))

    assert resolved == tmp_path.resolve()


def test_resolve_workspace_root_defaults_to_cwd(monkeypatch):
    monkeypatch.delenv(ENV_WORKSPACE_ROOT, raising=False)

    resolved = resolve_workspace_root(None)

    assert resolved == Path.cwd()


def test_workspace_paths_builds_directories(tmp_path):
    workspace = tmp_path / "workspace"
    workspace_paths = WorkspacePaths(workspace, "mysite", 5, 2)

    workspace_paths.ensure_directories()

    assert workspace_paths.rootdir == workspace / "root"
    assert workspace_paths.procroot == workspace / "proc"
    assert workspace_paths.procdir == workspace / "proc" / "tile_5"
    assert workspace_paths.seldir == workspace / "proc" / "tile_5" / "sel_2"

    assert workspace_paths.rootdir.is_dir()
    assert workspace_paths.procdir.is_dir()
    assert workspace_paths.seldir.is_dir()

    assert workspace_paths.rootdir_str.endswith(os.sep)
    assert workspace_paths.procroot_str.endswith(os.sep)
    assert workspace_paths.procdir_str.endswith(os.sep)
    assert workspace_paths.seldir_str.endswith(os.sep)


@pytest.mark.parametrize(
    "siteid, expected_name",
    [(None, "final_config.yaml"), ("site123", "final_config_site123.yaml")],
)
def test_config_output_path_suffix(siteid, expected_name, tmp_path):
    workspace_paths = WorkspacePaths(tmp_path, siteid, 1, 0)

    assert workspace_paths.config_output_path(siteid).name == expected_name
