import logging
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
from sfs.config import SfsOpt
from sfs.preprocessing.preprocessing import clip_ldem
from sfs.site import Site


@pytest.fixture(autouse=True)
def reset_singleton(monkeypatch):
    """Ensure a clean configuration singleton between tests."""
    monkeypatch.setattr(SfsOpt, "_instance", None, raising=False)


@pytest.fixture(name="workspace_root")
def workspace_root_fixture(tmp_path):
    """Copy the terrain patch fixtures into an isolated workspace."""
    data_root = Path(os.environ.get("SFS_TEST_DATA_ROOT", "tests/data/pipeline"))
    source_region = data_root / "examples" / "Lunar_SP" / "test_region"
    if not source_region.exists():
        pytest.skip("Test data for pipeline integration is missing.")

    target_region = tmp_path / "test_region"
    shutil.copytree(source_region, target_region)
    return target_region


def test_pipeline_end_to_end(workspace_root):
    """Run the full pipeline on the provided test terrain patch."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    repo_root = Path(__file__).resolve().parents[1]
    config_ba_path = repo_root / "src" / "sfs" / "preprocessing" / "default_config_ba.yaml"

    data_root = Path(os.environ.get("SFS_TEST_DATA_ROOT", "tests/data/pipeline"))
    datadir = data_root / "RING" / "data" / "LROC"

    test_reg = Site(
        site="test_region",
        rootroot=str(workspace_root),
        datadir=str(datadir),
        prioridem_full=str(workspace_root / "Site20v2_final_adj_5mpp_surf.tif"),
        imgs_to_remove={
            "0": [
                "M1134119406RE",
                "M1129398695LE",
                "M1156128241LE",
                "M1156099752RE",
                "M1132598556RE",
                "M1096381399RE",
                "M194009213LE",
                "M1198408205LE",
                "M175113007RE",
                "M172759995RE",
                "M190249818RE",
                "M1125544489RE",
                "M1097310438RE",
                "M1102018785RE",
                "M176145539RE",
                "M1139650769LE",
                "M1160078961RE",
                "M1131759693LE",
                "M1101097181RE",
                "M1113785512LE",
                "M1317861059LE",
                "M1134133622LE",
                "M185553422RE",
                "M185546298LE",
                "M1259018640LE",
                "M1259018640RE",
                "M1146718551RE",
                "M157321873RE",
                "M187905200LE",
                "M1149059531RE",
                "M190256940LE",
                "M1120845745RE",
                "M192608755LE",
                "M1212523042LE",
                "M1212516007RE",
                "M1214872046LE",
                "M1214865008RE",
                "M1186669763LE",
                "M1132605665RE",
                "M1252470864LE",
                "M143217208RE",
                "M1341641403LE",
                "M176138791LE",
                "M1106726441LE",
                "M1372078480LE",
                "M1137311397RE",
                "M1188356318LE",
                "M1372057398RE",
                "M1198422276RE",
                "M1096374268RE",
                "M1198415251RE",
                "M178483980LE",
                "M1343714631LE",
                "M104285126LE",
                "M1172559348LE",
            ]
        },
        input_shp=str(workspace_root / "clip_te0.shp"),
        config_ba_path=str(config_ba_path),
        nodes_list=str(workspace_root / "default_nodes_list.txt"),
        nimg_to_select=60,
        crs_stereo_meters=str(data_root / "examples" / "aux" / "lunar_stereo_sp_meters.wkt"),
        pds_index_name="CUMINDEX",
        pds_index_path=str(data_root / "LRO" / "data" / "LROC"),
        source_url="https://pds.lroc.asu.edu/data/",
        calibrate="lrocnac",
        min_resolution=2.0,
        resolution_name="RESOLUTION",
        imglist_full="lnac_te.in",
        sfs_smoothness_weight=0.02,
        sfs_initial_dem_constraint_weight=1e-3,
    )

    filtered_selection_path = f"{test_reg.procdir}filtered_selection_{test_reg.siteid}_{test_reg.tileid}.csv"
    not_aligned_images_path = f"{test_reg.procdir}not_aligned_{test_reg.siteid}_{test_reg.tileid}.parquet"
    outstats = f"{test_reg.procdir}check_ba/stats_{test_reg.siteid}_{test_reg.tileid}_exp.parquet"
    final_selection_path = f"{test_reg.procdir}final_selection_{test_reg.tileid}_sel{test_reg.sel}.csv"

    test_reg.init_pipeline()

    if test_reg.steps_to_run["rough_selection"]:
        test_reg._rough_selection()
    else:
        test_reg.sfs_opt.get("imglist_full")

    if test_reg.steps_to_run["verify_download"]:
        test_reg._verify_download(test_reg.selout_path)

    tmp_selection = pd.read_csv(workspace_root / "down_selection_0_sel0.csv")

    if test_reg.steps_to_run["preprocess"]:
        filtered_tmp_selection = test_reg._preprocess(tmp_selection, filtered_selection_path)
    else:
        filtered_tmp_selection = pd.read_csv(filtered_selection_path)

    if test_reg.steps_to_run["clean_dataset"]:
        test_reg._clean_dataset(filtered_tmp_selection, not_aligned_images_path, outstats)

    if test_reg.steps_to_run["refine_align"]:
        test_reg._refine_align(filtered_tmp_selection, not_aligned_images_path, outstats)

    test_reg.sfs_opt.set("input_shp", str(workspace_root / "clip_0.1_te0.shp"))
    test_reg.sfs_opt.set("nimg_to_select", 3)
    clip_ldem(test_reg.tileid, rescale_by=True)

    if test_reg.steps_to_run["final_selection"]:
        final_selection = test_reg._final_selection(not_aligned_images_path, final_selection_path)
    else:
        final_selection = pd.read_csv(final_selection_path)

    test_reg.latest_selection = final_selection

    if test_reg.steps_to_run["align_to_dem"]:
        test_reg._align_to_dem(base_resolution=2, new_rendering=True)

    if test_reg.steps_to_run["sfs"]:
        test_reg._run_sfs()

    if test_reg.steps_to_run["postpro"]:
        test_reg._postpro()

    assert Path(test_reg.sfsdir).exists(), "SfS output directory should be created"
    assert Path(test_reg.procdir).exists(), "Processing directory should be created"
    assert Path(test_reg.procdir).joinpath("final_selection_0_sel0.csv").exists(), "Final selection should be saved"

    # Fixture hint: keep the terrain patch inputs under tests/data/pipeline/examples/Lunar_SP/test_region
