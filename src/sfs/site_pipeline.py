import glob
import logging
import os
import shutil
from functools import partial
from time import time

import pandas as pd
from p_tqdm import p_umap
from tqdm import tqdm

from asp.functions import bundle_adjust, dem_mosaic, mapproject, parallel_stereo, pc_align, point2dem, set_asp
from asp.resample_state_model import scale_json_parameters
from sfs.alignment.align_from_render import align_from_render
from sfs.alignment.analyze_matches import analyze_matches_plot_stats
from sfs.alignment.ba_align_res_stat import plot_img_alignments
from sfs.alignment.check_align_and_clean import find_bad_images
from sfs.postprocessing.check_alignment import check_alignment
from sfs.postprocessing.postpro import postpro
from sfs.preprocessing.get_lnac_single_cell import rough_imgsel_sites
from sfs.preprocessing.preprocessing import ba_and_mapproj, load_calibrate_project_img, mapproj_maxlit, preprocess
from sfs.processing.processing import sfs_on_tile
from sfs.selection.images_selection import select
from sfs.selection.improve_selection import improve_selection, improve_selection_sunlon
from sfs.selection.selection_tools import filter_imgsel
from tools.general_util import replace_with_symlink
from utils.download_img import verify_and_download


class SitePipelineMixin:
    def init_pipeline(self, **kwargs):
        save_index_to = f"{self.rootdir}{self.sfs_opt.get('pds_index_name')}.parquet"
        print(save_index_to)
        if not os.path.exists(save_index_to):
            from sfs.preprocessing.import_cumindex import pds3_to_df

            pds3_to_df(
                self.sfs_opt.get("pds_index_path"),
                self.sfs_opt.get("pds_index_name"),
                save_to=save_index_to,
            )
        else:
            assert os.path.exists(save_index_to)

    def run_pipeline(self):
        siteid = self.siteid
        tileid = self.tileid
        sel = self.sel

        self._rough_selection_path = f"{self.procdir}rough_selection_{tileid}.csv"
        self._filtered_selection_path = f"{self.procdir}filtered_selection_{siteid}_{tileid}.csv"
        self._all_aligned_images_path = f"{self.procdir}all_aligned_{siteid}_{tileid}.parquet"
        self._not_aligned_images_path = f"{self.procdir}not_aligned_{siteid}_{tileid}.parquet"
        self._final_selection_path = f"{self.procdir}final_selection_{tileid}_sel{sel}.csv"

        logging.info("- Running %s", self.steps_to_run)

        self.init_pipeline()

        if self.steps_to_run["rough_selection"]:
            self._rough_selection()
        else:
            self.selout_path = self._rough_selection_path

        if self.sfs_opt.get("input_shp") is None:
            self.sfs_opt.set("input_shp", self.rootdir + f"clip_{self.siteid[:2]}{self.tileid}.shp")

        if self.steps_to_run["verify_download"]:
            self._verify_download(self.selout_path)

        tmp_selection = self._read_selection(self.selout_path)
        if self.steps_to_run["preprocess"]:
            filtered_tmp_selection = self._preprocess(
                tmp_selection, self._filtered_selection_path, with_ba=True
            )
        else:
            filtered_tmp_selection = self._read_selection(self._rough_selection_path)
            mapproj_orig = glob.glob(f"{self.procdir}prj/orig/*_map.tif")
            print(
                f"- Reading rough selection with {len(filtered_tmp_selection)} out of {len(mapproj_orig)} mapproj images."
            )

        if self.steps_to_run["clean_dataset"]:
            prefix = "ba_iter0"

            bad_images, all_images = self._clean_dataset(
                mapproj_match_offset_stats_path=f"{self.procdir}{prefix}/run-mapproj_match_offset_stats.txt",
                threshold_85p=self.sfs_opt.get("threshold_bad_image"),
                min_count=self.sfs_opt.min_count,
            )
            if os.path.islink(self._not_aligned_images_path):
                os.remove(self._not_aligned_images_path)

            if len(bad_images) > 0:
                bad_images.to_parquet(self._not_aligned_images_path)
            all_images.to_parquet(self._all_aligned_images_path)

        if self.steps_to_run["align_to_dem"]:
            self._align_to_dem(filtered_tmp_selection)

        if self.steps_to_run["final_selection"]:
            final_selection = self._final_selection(
                not_aligned_images_path=self._not_aligned_images_path,
                filtered_selection_path=self._rough_selection_path,
                final_selection_path=self._final_selection_path,
                max_images_to_add=250,
            )

        if self.steps_to_run["get_coverage"] or self.steps_to_run["sfs"] or self.steps_to_run["postpro"]:
            try:
                final_selection = pd.read_csv(self._rough_selection_path)
            except Exception:
                print("* No final selection found. Using rough selection instead.")
                final_selection = pd.read_csv(self._rough_selection_path)

            os.chdir(self.seldir)
            self.latest_selection = final_selection

        if self.steps_to_run["get_coverage"]:
            self._get_coverage(use_rough_sel=False, use_priori_dem=True)

        if self.steps_to_run["sfs"]:
            self._run_sfs()

        if self.steps_to_run["postpro"]:
            self._postpro()

    def _rough_selection(self):
        start = time()
        self.selout_path = rough_imgsel_sites(
            self.tileid,
            boxcentersfil=self.sfs_opt.get("boxcentersfil"),
            lonlat=self.sfs_opt.get("lonlat"),
            input_shp=self.sfs_opt.get("input_shp"),
            input_tif=self.sfs_opt.get("input_tif"),
            latrange=self.sfs_opt.get("latrange"),
            lonrange=self.sfs_opt.get("lonrange"),
        )[0]

        logging.info("- Rough selection completed after %s seconds.", time() - start)
        logging.info("- Rough selection saved to %s.", self.selout_path)

    def _verify_download(self, selout_path):
        start = time()
        tmp_selection = pd.read_csv(f"{selout_path}")
        print(self.sfs_opt.get("source_url"))
        verify_and_download(
            self.tileid,
            tmp_selection,
            exist_replace=False,
            source_url=self.sfs_opt.get("source_url"),
        )
        logging.info("- Downloaded after %s seconds.", time() - start)

    def _read_selection(self, path):
        return pd.read_csv(path)

    def _preprocess(self, tmp_selection, filtered_selection_path, with_ba=True, parallel=True):
        start = time()

        filtered_tmp_selection = preprocess(
            self.tileid,
            tmp_selection,
            with_ba=with_ba,
            parallel=parallel,
        )

        os.chdir(self.cwd)

        for img in filtered_tmp_selection.img_name.values:
            if os.path.islink(f"{self.procdir}prj/{img}_map.tif"):
                os.remove(f"{self.procdir}prj/{img}_map.tif")
            os.symlink(f"{self.procdir}prj/ba_iter0/{img}_map.tif", f"{self.procdir}prj/{img}_map.tif")

        filtered_tmp_selection.to_csv(filtered_selection_path)

        dirs_to_move = {
            f"{self.procdir}ba_iter0": f"{self.procdir}ba",
            f"{self.procdir}prj/ba_iter0": f"{self.procdir}prj/ba",
        }
        for dir_from, dir_to in dirs_to_move.items():
            if os.path.islink(dir_to):
                os.remove(dir_to)
            elif os.path.exists(dir_to):
                logging.warning("## %s dir exists and is not link. Maybe move it to %s?", dir_to, dir_from)
                shutil.rmtree(dir_to)
            os.symlink(dir_from, dir_to, target_is_directory=True)

        logging.info("- Preprocessing finalized after %s seconds.", time() - start)

        return filtered_tmp_selection

    def _clean_dataset(self, mapproj_match_offset_stats_path, threshold_85p, min_count):
        start = time()

        bad_images, all_images = find_bad_images(
            mapproj_match_offset_stats_path, threshold_85p, min_count
        )
        if len(bad_images) > 0:
            logging.info("- Removed %s bad images after %s seconds.", len(bad_images), time() - start)
            return bad_images, all_images

        logging.info("- Removed 0 bad images after %s seconds.", time() - start)
        return [], all_images

    def _update_symlinks(self, filtered_tmp_selection, prefix):
        for img in filtered_tmp_selection.img_name.values:
            symlink_path = f"{self.procdir}prj/{img}_map.tif"
            new_symlink_target = f"{self.procdir}prj/{prefix}/{img}_map.tif"
            if os.path.islink(symlink_path):
                os.remove(symlink_path)
            os.symlink(new_symlink_target, symlink_path)

    def _align_to_dem(self, filtered_tmp_selection):
        start = time()

        set_asp(self.sfs_opt.aspdir)

        iteration = 0
        final_prefix = f"ba_iter{iteration}"

        img_sel = filtered_tmp_selection.img_name.values
        img_sel = [x for x in img_sel if os.path.exists(f"{self.procdir}ba_align/run-{x}.adjust")]
        filtered_tmp_selection = filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(img_sel)]

        all_cub_links = glob.glob(f"{self.procdir}M*E.cub")
        all_csm_links = glob.glob(f"{self.procdir}M*E.json")
        for link in tqdm(all_cub_links + all_csm_links, desc="removing cameras symlinks"):
            os.remove(link)

        p_umap(
            partial(
                load_calibrate_project_img,
                tileid=self.tileid,
                prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
                project_imgs=False,
            ),
            filtered_tmp_selection.iterrows(),
            total=len(filtered_tmp_selection),
            desc="load_calibrate_project_img",
            num_cpus=12,
        )

        mapproj_maxlit(
            self.tileid,
            cumindex=filtered_tmp_selection,
            prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
            bundle_adjust_prefix="ba_align",
            parallel=True,
            target_resolution=self.sfs_opt.get("targetmpp"),
        )

        bad_images = []
        os.makedirs(f"{self.procdir}ba_iter{iteration}/adjust_csm", exist_ok=True)
        for idx, row in tqdm(
            filtered_tmp_selection.iterrows(), desc="rescale adjusted", total=len(filtered_tmp_selection)
        ):
            MPP = row["RESOLUTION"]
            img = row["img_name"]
            redfact = max(1, self.sfs_opt.targetmpp // MPP + 1)

            try:
                if self.sfs_opt.get("use_csm"):
                    assert os.path.exists(f"{self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json")
                assert os.path.exists(f"{self.procdir}ba_iter{iteration}/run-{img}.adjust")
            except Exception:
                if self.sfs_opt.get("use_csm"):
                    print(
                        f"* Issue with {self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json or .adjust"
                    )
                else:
                    print(f"* Issue with {self.procdir}ba_iter{iteration}/run-{img}.adjust")

                bad_images.append(img)
                continue

            if self.sfs_opt.get("targetmpp") > 1 and self.sfs_opt.get("use_csm"):
                print(f"rescaling {self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json")
                scale_json_parameters(
                    input_path=f"{self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json",
                    output_path=f"{self.procdir}ba_iter{iteration}/adjust_csm/run-{img}.adjusted_state_red{self.sfs_opt.targetmpp}.json",
                    scale_factor=redfact,
                )
            elif self.sfs_opt.get("use_csm"):
                replace_with_symlink(
                    f"{self.procdir}ba_iter{iteration}/adjust_csm/run-{img}.adjusted_state_red{self.sfs_opt.targetmpp}.json",
                    f"{self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json",
                )

        print(f"Removing {len(bad_images)} after resampling CSM.")
        filtered_tmp_selection = filtered_tmp_selection.loc[~filtered_tmp_selection["img_name"].isin(bad_images)]
        img_sel = filtered_tmp_selection.img_name.values

        mapproj_maxlit(
            self.tileid,
            cumindex=filtered_tmp_selection,
            prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
            bundle_adjust_prefix=f"ba_iter{iteration}",
            parallel=True,
            target_resolution=self.sfs_opt.get("targetmpp"),
        )

        mapproject(
            [f"{self.procdir}ba_iter{iteration}/run-{x}.adjust" for x in img_sel],
            [f"{self.procdir}M{x}.cub" for x in img_sel],
            f"{self.procdir}ldem_{self.tileid}.tif",
            mapproj_prefix=f"{self.procdir}prj/{final_prefix}",
            tr=self.sfs_opt.get("targetmpp"),
        )

        to_align = glob.glob(f"{self.procdir}prj/ba_align/*_map.tif")
        mapproject(
            [f"{self.procdir}ba_align/run-{x}.adjust" for x in img_sel],
            [f"{self.procdir}M{x}.cub" for x in img_sel],
            f"{self.procdir}ldem_{self.tileid}.tif",
            mapproj_prefix=f"{self.procdir}prj/ba_align_ref",
            tr=self.sfs_opt.get("targetmpp"),
        )

        os.chdir(self.procdir)
        pc_align(self.sfs_opt.get("align_params"))

        for f in to_align:
            try:
                os.remove(f)
            except Exception:
                pass

        os.chdir(self.cwd)

        p_umap(
            partial(
                load_calibrate_project_img,
                tileid=self.tileid,
                prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
                project_imgs=False,
                input_adjustments_prefix="ba_align_ref",
            ),
            filtered_tmp_selection.iterrows(),
            total=len(filtered_tmp_selection),
            desc="load_calibrate_project_img",
            num_cpus=12,
        )

        mapproj_maxlit(
            self.tileid,
            cumindex=filtered_tmp_selection,
            prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
            bundle_adjust_prefix="ba_align_ref",
            input_adjustments_prefix="ba_align_ref",
            parallel=True,
            target_resolution=self.sfs_opt.get("targetmpp"),
        )

        logging.info("- Alignment to DEM finalized after %s seconds.", time() - start)

    def _final_selection(self, final_selection_path, filtered_selection_path, max_images_to_add=35, **kwargs):
        start = time()

        preliminary_selection_path = f"{self.procdir}final_selection_{self.tileid}_sel0.csv"
        list_selection_path = f"{self.procdir}final_selection_list_{self.tileid}_sel0.csv"
        print(f"retrieving {preliminary_selection_path}")

        if not os.path.exists(preliminary_selection_path):
            preliminary_selection_paths = select(
                self.tileid,
                num_sel=1,
                frac_diff=0.3,
                exclude=self.sfs_opt.get("imgs_to_remove")[f"{self.tileid}"],
                **kwargs,
            )
        else:
            shutil.copy(preliminary_selection_path, f"{self.procdir}final_selection_{self.tileid}_sel0.csv.bak")
            preliminary_selection_paths = [f"{self.procdir}final_selection_{self.tileid}_sel{x}.csv" for x in range(1)]

        print("- Enhancing the preliminary selection to fill gaps.")
        enhanced_selection_path = f"{self.procdir}enhanced_selection_{self.tileid}_sel0.csv"

        all_merged = pd.read_parquet(f"{self.procdir}all_merged_{self.tileid}.parquet")
        selection = pd.read_csv(preliminary_selection_paths[self.sel], sep=",")
        rough_selection = pd.read_csv(filtered_selection_path, sep=",")

        aligned_selection = filter_imgsel(self.procdir, rough_selection, **kwargs)
        selection = selection.loc[selection.img_name.isin(aligned_selection.img_name.values)]

        additional_selection = improve_selection(
            selection=selection,
            all_merged=all_merged,
            rough_selection=aligned_selection,
        )
        additional_selection.to_csv(enhanced_selection_path)

        print("- Adding images to get multiple illuminations per pixel.")
        final_selection = improve_selection_sunlon(
            selection=additional_selection,
            all_merged=all_merged,
            rough_selection=aligned_selection,
            max_images_to_add=max_images_to_add,
        )
        pd.DataFrame(final_selection).to_csv(list_selection_path)
        final_selection = aligned_selection.loc[aligned_selection.img_name.isin(final_selection)]

        final_selection.to_csv(enhanced_selection_path)
        final_selection.to_csv(final_selection_path)

        logging.info("- Final selection completed after %s seconds.", time() - start)

        return final_selection

    def _get_coverage(self, **kwargs):
        start = time()
        postpro(self.tileid, self.sel, self.latest_selection, **kwargs)
        logging.info("- Alignment to DEM finalized after %s seconds.", time() - start)

    def _run_sfs(self):
        start = time()
        sfs_on_tile(self.tileid, self.sel, self.latest_selection)
        logging.info("- Sfs finalized after %s seconds.", time() - start)

    def _postpro(self):
        start = time()

        print("pre", len(self.latest_selection))

        fil = (
            f"{self.procdir}sfs{self.sfs_opt.get('targetmpp')}_sel0_{self.sfs_opt.get('sfs_smoothness_weight')}_"
            f"{self.sfs_opt.get('sfs_initial_dem_constraint_weight')}/run-exposures-full.txt"
        )

        df = pd.read_csv(fil, sep="\s+", header=None)
        df.columns = ["img", "exp"]

        print("len exp pre", len(df))
        df.drop_duplicates(inplace=True, subset=["img"])
        print("len exp post", len(df))

        img_in_exposures = [f.split(".cub")[0] for f, e in df.values if e > 0.]
        sfs_selection = self.latest_selection.loc[self.latest_selection.img_name.isin(img_in_exposures)]
        assert len(sfs_selection) == len(img_in_exposures), (
            "Not all images in exposures"
            f" ({len(img_in_exposures)}) are in the sfs selection ({len(sfs_selection)}) ."
        )

        postpro(self.tileid, self.sel, sfs_selection, use_rough_sel=False, use_priori_dem=False)

        xyzi = f"{self.procdir}{os.path.basename(self.sfs_opt.xyzi_full).split('.XYZI')[0]}_XYZI_crop.parquet"
        prodsdir = f"{self.seldir}products/"
        siteid = f"{self.sfs_opt.get('site')[:2]}{self.tileid:02d}"

        check_alignment(
            self.tileid,
            self.sel,
            self.sfs_opt.xyzi_full,
            xyzi,
            self.sfs_opt.input_shp,
            priormap=f"{self.procdir}ldem_{self.tileid}.tif",
            sfsmap=f"{prodsdir}{siteid}_GLDELEV_001.tif",
            mask_shadows=f"{prodsdir}{siteid}_GLDOMOS_001.tif",
            shadow_threshold=0.002,
            target_resolution=self.sfs_opt.get('targetmpp'),
            default_smoothing_resol=5,
        )
        logging.info("- Postpro finalized after %s seconds.", time() - start)

    
