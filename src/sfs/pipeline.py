"""Composable pipeline stage definitions.

The classic :class:`sfs.site.Site` implementation relies on an ordered bitmap
(`steps_to_run`) to toggle stages. This module centralizes the stage order and
provides a simple registry that can be swapped or extended in the future (e.g.,
alternate alignment strategies). For now we keep the existing default stage
functions and expose a thin wrapper that allows the orchestrator to iterate
over enabled stages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List

# The canonical order used by Site.configure_steps. This is imported by
# configuration validators to enforce consistent bitmap lengths.
STAGE_ORDER = [
    "rough_selection",
    "verify_download",
    "preprocess",
    "clean_dataset",
    "align_to_dem",
    "final_selection",
    "get_coverage",
    "sfs",
    "postpro",
]


def parse_steps_to_bitmap(steps_to_run: str):
    """Normalize legacy bitmap or comma-delimited step strings.

    Returns
    -------
    tuple[str, dict]
        The bitmap string and a mapping of stage name to enabled flag.
    """

    if isinstance(steps_to_run, str) and set(steps_to_run) <= {"0", "1"}:
        bitmap = steps_to_run
    elif isinstance(steps_to_run, str):
        enabled_set = {step.strip() for step in steps_to_run.split(",") if step.strip()}
        invalid = enabled_set.difference(STAGE_ORDER)
        if invalid:
            raise ValueError(f"Unknown stages requested: {sorted(invalid)}")
        bitmap = "".join("1" if step in enabled_set else "0" for step in STAGE_ORDER)
    else:
        raise ValueError("steps_to_run must be a bitmap string or comma-separated stage list")

    if len(bitmap) != len(STAGE_ORDER):
        raise ValueError(
            f"Input string {bitmap} does not match the expected length of {len(STAGE_ORDER)}."
        )

    steps_dict = dict(zip(STAGE_ORDER, [bool(int(s)) for s in bitmap]))
    return bitmap, steps_dict


@dataclass
class PipelineStage:
    name: str
    runner: Callable[[], None]
    description: str = ""
    enabled: bool = True

    def run(self) -> None:
        if self.enabled:
            self.runner()


def build_default_stages(site) -> List[PipelineStage]:
    """Construct the default pipeline bound to a :class:`sfs.site.Site` instance."""

    return [
        PipelineStage("rough_selection", site._rough_selection),
        PipelineStage("verify_download", lambda: site._verify_download(site.selout_path)),
        PipelineStage(
            "preprocess",
            lambda: site._preprocess(
                site._read_selection(site.selout_path),
                site._filtered_selection_path,
            ),
        ),
        PipelineStage(
            "clean_dataset",
            lambda: site._clean_dataset(
                mapproj_match_offset_stats_path=f"{site.procdir}ba_iter0/run-mapproj_match_offset_stats.txt",
                threshold_85p=site.sfs_opt.get("threshold_bad_image"),
                min_count=site.sfs_opt.min_count,
            ),
        ),
        PipelineStage("align_to_dem", lambda: site._align_to_dem(site._read_selection(site.selout_path))),
        PipelineStage(
            "final_selection",
            lambda: site._final_selection(
                not_aligned_images_path=site._not_aligned_images_path,
                filtered_selection_path=site._rough_selection_path,
                final_selection_path=site._final_selection_path,
                max_images_to_add=250,
            ),
        ),
        PipelineStage("get_coverage", lambda: site._get_coverage(use_rough_sel=False, use_priori_dem=True)),
        PipelineStage("sfs", site._run_sfs),
        PipelineStage("postpro", site._postpro),
    ]


def enable_stages_from_bitmap(stages: Iterable[PipelineStage], steps_bitmap: str) -> List[PipelineStage]:
    """Return a new list of stages with enabled flags derived from a bitmap string."""

    enabled_lookup = {name: bool(int(flag)) for name, flag in zip(STAGE_ORDER, steps_bitmap)}
    updated = []
    for stage in stages:
        stage.enabled = enabled_lookup.get(stage.name, False)
        updated.append(stage)
    return updated
