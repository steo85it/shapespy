# Codebase Survey and Script Census

This document summarizes the current repository layout, the relationships between the main scripts, and how the shape-from-shading (SfS) pipeline is orchestrated. It is intended as a reference point before refactoring for better modularity and configurability.

## Core Pipeline Objects

- **`sfs.config.SfsOpt`**: Singleton configuration holder that loads defaults, ingests YAML/CLI overrides, and persists settings back to disk. It also expands any `.wkt` references by reading the file contents into the configuration values.
- **`sfs.site.Site`**: High-level orchestrator for SfS runs. It wires together selection, preprocessing, alignment, SfS execution, and post-processing. The constructor loads configuration (default YAML → kwargs → CLI), sets up working directories, and writes the final resolved configuration to a YAML file inside the processing directory.
- **`sfs.site.Site.run_pipeline`**: Executes the staged workflow controlled by the `steps_to_run` bitmap string. It uses helper methods for each step (rough selection, download verification, preprocessing & bundle-adjust, dataset cleaning, DEM alignment, final selection/coverage, SfS solving, and post-processing).

## Pipeline Flow (per `Site`)

1. **Configuration & Workspace setup**: `Site.setup_config` merges default settings, keyword arguments, and CLI overrides, while `Site.setup_dirs` prepares `rootdir`, `procdir`, and `seldir` folders and materializes the final config YAML.
2. **Index import**: `Site.init_pipeline` converts the PDS index into a Parquet file the first time a tile is processed.
3. **Rough selection**: `_rough_selection` calls `sfs.preprocessing.get_lnac_single_cell.rough_imgsel_sites` to produce the initial CSV selection for the tile/selection ID pair.
4. **Download verification**: `_verify_download` checks image availability and downloads missing assets via `utils.download_img.verify_and_download`.
5. **Preprocessing & bundle adjust**: `_preprocess` invokes `sfs.preprocessing.preprocessing.preprocess`, then updates symlinks so the latest bundle-adjusted map-projected outputs become the default inputs for downstream steps.
6. **Dataset cleaning**: `_clean_dataset` removes images with poor alignment quality using `sfs.alignment.check_align_and_clean.find_bad_images` and logs the kept/removed sets.
7. **Alignment to DEM**: `_align_to_dem` runs camera calibration (`load_calibrate_project_img`), map-projects to the prior DEM, and prepares for subsequent fine alignment.
8. **Final selection & coverage**: `_final_selection` (from `sfs.selection.images_selection`) refines usable images, while `_get_coverage` (from `sfs.selection.selection_tools`) evaluates spatial coverage before SfS.
9. **SfS solve**: `_run_sfs` delegates to `sfs.processing.processing.sfs_on_tile` to run the solver with the current selection and DEMs.
10. **Post-processing**: `_postpro` calls `sfs.postprocessing.postpro` to generate deliverables, sanity checks, and visualizations.

The `steps_to_run` string (e.g., `"111111111"`) controls which stages execute, enabling partial runs for experimentation or recovery.

## Supporting Packages

- **ASP wrappers (`src/asp`)**: Thin Python interfaces around Ames Stereo Pipeline commands (`mapproject`, `bundle_adjust`, `dem_mosaic`, `point2dem`, `parallel_stereo`, etc.), handling argument assembly and subprocess calls.
- **ISIS wrappers (`src/isis`)**: Helpers for camera calibration and preprocessing (e.g., `calibrate_lrocnac`, `calibrate_mdis`, photometry helpers) with environment bootstrap via `set_isis`.
- **Utilities (`src/utils`)**: Shared helpers for coordinate transforms, gridding, geospatial I/O, YAML handling, SLURM job helpers, download utilities, and geometry operations. Many scripts here are referenced from the SfS pipeline modules.
- **Legacy utilities (`src/old_tools`)**: Older scripts for raster/shape conversions, DEM merging, and plotting. These are largely stand-alone and not wired into the current `Site` workflow.

## Ancillary Scripts and Examples

- **`tools/`**: Stand-alone scripts for alignment diagnostics, mosaic validation, sun-angle processing, stereo helpers, and SLURM wrappers. They typically operate on prepared datasets rather than orchestrating the full SfS pipeline.
- **`examples/`**: Scenario-specific drivers (e.g., Mercury NP/SP, Lunar SP, MSP) and SLURM scripts that demonstrate end-to-end usage. Many contain hardcoded absolute paths and grid definitions tailored to their target regions.
- **`tests/test_pipeline.py`**: Integration-style script that constructs a `Site` with specific absolute paths and runs the pipeline stages manually. It serves more as usage documentation than an automated test.

## Directory Hierarchy (census)

```
shapespy/
├─ src/
│  ├─ sfs/                  # Pipeline orchestration, selection, preprocessing, alignment, processing, postprocessing
│  ├─ asp/                  # Ames Stereo Pipeline wrappers and CSM helpers
│  ├─ isis/                 # ISIS camera processing wrappers
│  ├─ utils/                # Reusable utilities (I/O, geometry, projections, SLURM, downloads, YAML)
│  └─ old_tools/            # Legacy one-off geospatial scripts
├─ tools/                   # Ancillary scripts for alignment checks, mosaics, normals, SLURM helpers
├─ examples/                # Region-specific workflows and batch scripts (mix of Python and shell)
├─ tests/                   # Integration-style pipeline runner with hardcoded paths
├─ requirements.txt / setup.py / setup.cfg
└─ README.md
```

## Notes on Configuration and Paths

- Default options live in `src/sfs/default_config.yaml`, with bundle-adjust defaults in `src/sfs/preprocessing/default_config_ba.yaml`. The `Site` constructor merges these with user-supplied kwargs and CLI arguments.
- Several example scripts and the current `tests/test_pipeline.py` rely on absolute paths for data and configuration; refactoring should prioritize moving these into user-editable config files and relative path conventions.
- Workspace paths are now centralized in `utils.path_utils.WorkspacePaths`, which resolves directory roots from the environment variable `SFS_WORKSPACE_ROOT`, configuration values, or the current working directory, and materializes per-site folders.

## Recommended Next Steps for Modularity

- **Configuration-first interfaces**: Promote YAML-driven configuration for paths, grid definitions, and solver options. Provide lightweight schema validation (standard library where possible) so users can safely adjust values without editing Python files or installing extra dependencies.
- **Composable pipeline stages**: Wrap each `Site` step (selection, preprocessing, alignment, SfS, post-processing) in self-contained callable objects with clear inputs/outputs. Expose a simple registry or plugin hook so variants (e.g., alternate align-to-DEM strategy) can be swapped without modifying `Site`.
- **Path resolution utilities**: Centralize path handling in a small module that resolves relative paths against a user-defined workspace root. Deprecate inline `os.path.join` calls with absolute literals in favor of helper functions.
- **CLI + library parity**: Ensure the same options are available from both the Python API and a thin CLI wrapper. This enables scripted runs while keeping interactive usage simple.
- **Testable fixtures**: Replace hardcoded absolute test assets with fixtures parameterized by environment variables or downloadable sample datasets. Add smoke tests per pipeline stage to confirm contracts for new modular components.
- **Ancillary tool reorganization**: Group `tools/` scripts by concern (alignment diagnostics, stereo helpers, SLURM utilities) and add README snippets showing expected inputs/outputs. Flag truly legacy utilities for archival (`old_tools/`) to declutter the primary toolchain.

### Progress on the modularity plan

- Added a dependency-free configuration model (`sfs.config_schema.SfsConfigModel`) that validates required identifiers and enforces the canonical step bitmap length defined in `sfs.pipeline.STAGE_ORDER` while discouraging baked-in absolute paths.
- Centralized the stage ordering inside `sfs.pipeline` and allowed `Site.configure_steps` to accept either a bitmap string or a comma-separated list of stage names for easier CLI use.
- Introduced a thin CLI (`sfs.cli`, entry point `sfs-run`) that drives `Site` with YAML-first configuration, optional step overrides, and workspace root injection without modifying Python code.
