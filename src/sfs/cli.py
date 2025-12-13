"""Thin CLI entrypoints to keep library and command-line usage in sync."""

import argparse
import logging
from pathlib import Path

from sfs.site import Site


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run an SfS pipeline")
    parser.add_argument("config", help="Path to the YAML configuration file")
    parser.add_argument(
        "--steps",
        default=None,
        help="Steps to run as bitmap (e.g., 111111111) or comma-separated list",
    )
    parser.add_argument(
        "--workspace-root",
        default=None,
        help="Override workspace root without modifying the config file",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    config_path = Path(args.config)
    if not config_path.exists():
        raise SystemExit(f"Configuration file {config_path} does not exist")

    overrides = {"config_file": str(config_path)}
    if args.steps:
        overrides["steps_to_run"] = args.steps
    if args.workspace_root:
        overrides["rootroot"] = args.workspace_root

    site = Site(**overrides)
    site.run_pipeline()


if __name__ == "__main__":
    main()
