import logging

import numpy as np

from asp.resample_state_model import scale_json_parameters
from sfs.selection.selection_tools import filter_imgsel
from tools.general_util import replace_with_symlink

logging.basicConfig(level=logging.INFO)

import argparse
import os, fnmatch
import shutil
import sys
import glob
from importlib import resources
from time import time
import pandas as pd
import yaml
from p_tqdm import p_umap
from functools import partial
from tqdm import tqdm

from sfs.preprocessing.import_cumindex import pds3_to_df
from sfs.config import SfsOpt

from sfs.alignment.align_from_render import align_from_render
from sfs.alignment.analyze_matches import analyze_matches_plot_stats
from sfs.alignment.ba_align_res_stat import plot_img_alignments
from sfs.postprocessing.postpro import postpro
from sfs.postprocessing.check_alignment import check_alignment
from sfs.preprocessing.get_lnac_single_cell import rough_imgsel_sites
from sfs.preprocessing.preprocessing import preprocess, ba_and_mapproj, mapproj_maxlit, load_calibrate_project_img
from sfs.processing.processing import sfs_on_tile
from sfs.selection.images_selection import select
from sfs.selection.improve_selection import improve_selection, improve_selection_sunlon
from utils.download_img import verify_and_download
from utils.yaml_utils import load_config_yaml, load_config_yaml_with_tileid
from asp.functions import dem_mosaic, set_asp, mapproject, parallel_stereo, point2dem, bundle_adjust, pc_align
from sfs.alignment.check_align_and_clean import find_bad_images


class Site:
    def __init__(self, **kwargs):

        self.siteid = None
        self.tileid = None
        self.sel = None
        self.steps_to_run = None

        self.sfs_opt = None

        self.procdir = None
        self.seldir = None

        self.config_file = None

        self.procdir = None
        self.rootdir = None
        self.steps_to_run = None

        self.latest_selection = pd.DataFrame()  # TODO update at every selection step

        self.sfs_opt = SfsOpt.get_instance()

        self.setup_config(**kwargs)
        self.setup_dirs(**kwargs)

        if self.sfs_opt.steps_to_run is None:
            self.steps_to_run = '111111111'
        else:
            self.steps_to_run = self.sfs_opt.steps_to_run
        self.configure_steps(self.steps_to_run)

    def setup_config(self, **kwargs):

        # Load default configuration
        with resources.open_text('sfs', 'default_config.yaml') as f:
            default_config = yaml.safe_load(f)
        # Initialize or update the singleton instance
        self.sfs_opt.update_config(**default_config)

        # Update configuration with kwargs from object initialization
        kwargs_config = {k: v for k, v in kwargs.items() if v is not None}
        self.sfs_opt.update_config(**kwargs_config)

        # Handling command-line arguments to override
        parser = argparse.ArgumentParser(description="Dynamic Configuration for SfsOpt")
        for key in self.sfs_opt.__dict__.keys():
            parser.add_argument(f"--{key}", type=type(getattr(self.sfs_opt, key)), help=f"Set {key}")
        parser.add_argument("-f", "--fff", help="a dummy argument to fool ipython",
                            default="1")  # added to make jupyter notebook run
        args = parser.parse_args()

        # Optionally load user configuration if specified
        if args.config_file is not None:
            self.config_file = args.config_file

            if args.tileid is not None:
                user_config = load_config_yaml_with_tileid(self.config_file, args)
            else:
                user_config = load_config_yaml(self.config_file)
            self.sfs_opt.update_config(**user_config)

        # Update configuration with command-line arguments
        cli_config = {k: v for k, v in vars(args).items() if v is not None}
        self.sfs_opt.update_config(**cli_config)

        # Display final configuration
        self.sfs_opt.display()

    def setup_dirs(self, **kwargs):

        if self.sfs_opt.rootroot is not None:
            self.rootroot = self.sfs_opt.rootroot
        else:
            logging.warning('No rootroot specified, using current directory')
            self.rootroot = f"{os.getcwd()}/"

        self.cwd = os.getcwd()
        self.siteid = self.sfs_opt.site
        self.tileid = self.sfs_opt.tileid
        self.sel = self.sfs_opt.sel
        self.rootdir = f"{self.rootroot}root/"
        self.sfs_opt.set('rootdir', self.rootdir)
        self.procroot = f"{self.rootroot}proc/"
        self.sfs_opt.set('procroot', self.procroot)

        self.procdir = f"{self.procroot}tile_{self.tileid}/"
        self.seldir = f"{self.procdir}sel_{self.sel}/"

        try:
            _ = self.sfs_opt.get("imgs_to_remove")[f"{self.tileid}"]
        except:  # if not properly defined
            self.sfs_opt.set('imgs_to_remove', {f"{self.tileid}": []})

        # Create necessary directories
        os.makedirs(self.rootdir, exist_ok=True)
        os.makedirs(self.procdir, exist_ok=True)
        os.makedirs(self.seldir, exist_ok=True)

        if self.sfs_opt.get('sfsdir') is None:
            self.sfs_opt.set('sfsdir', f"{self.procdir}sfs{self.sfs_opt.get('targetmpp')}_"
                                       f"sel{self.sel}_"
                                       f"{self.sfs_opt.get('sfs_smoothness_weight')}_"
                                       f"{self.sfs_opt.get('sfs_initial_dem_constraint_weight')}/")

        # check and update config files
        if self.sfs_opt.config_ba_path == "":
            with resources.path('sfs.preprocessing', 'default_config_ba.yaml') as yaml_path:
                self.sfs_opt.config_ba_path = str(yaml_path)

        # save to file
        self.sfs_opt.to_yaml(f"{self.procdir}final_config_{self.siteid}.yaml")

    def init_pipeline(self, **kwargs):

        # import and save index
        save_index_to = f"{self.rootdir}{self.sfs_opt.get('pds_index_name')}.parquet"
        print(save_index_to)
        if not os.path.exists(save_index_to):
            pds3_to_df(self.sfs_opt.get('pds_index_path'), self.sfs_opt.get('pds_index_name'),
                       save_to=save_index_to)
        else:
            assert os.path.exists(save_index_to)

    def configure_steps(self, steps_to_run):
        list_of_steps = ['rough_selection', 'verify_download', 'preprocess',
                         'clean_dataset', 'align_to_dem', 'final_selection',
                         'get_coverage', 'sfs', 'postpro']
        # Set or update steps based on steps_to_run input
        if len(steps_to_run) == len(list_of_steps):
            steps_dict = dict(zip(list_of_steps, [bool(int(s)) for s in steps_to_run]))
            self.steps_to_run = steps_dict
        else:
            raise ValueError(f"Input string {steps_to_run} does not match the expected length of {len(list_of_steps)}.")

    def run_pipeline(self):

        siteid = self.siteid
        tileid = self.tileid
        sel = self.sel

        procdir = self.procdir
        seldir = self.seldir
        rough_selection_path = f"{procdir}rough_selection_{tileid}.csv"
        filtered_selection_path = f"{procdir}filtered_selection_{siteid}_{tileid}.csv"
        all_aligned_images_path = f"{procdir}all_aligned_{siteid}_{tileid}.parquet"
        not_aligned_images_path = f"{procdir}not_aligned_{siteid}_{tileid}.parquet"
        outstats = f"{procdir}check_ba/stats_{siteid}_{tileid}_exp.parquet"
        final_selection_path = f"{procdir}final_selection_{tileid}_sel{sel}.csv"

        logging.info("- Running ", self.steps_to_run)

        self.init_pipeline()

        if self.steps_to_run['rough_selection']:
            self._rough_selection()
        else:
            self.selout_path = rough_selection_path # self.sfs_opt.rootroot + self.sfs_opt.get('imglist_full') #
        # update path to shapefile's path (if not defined in input)
        if self.sfs_opt.get('input_shp') == None:
            self.sfs_opt.set('input_shp', self.rootdir + f"clip_{self.siteid[:2]}{self.tileid}.shp")

        if self.steps_to_run['verify_download']:
            self._verify_download(self.selout_path)

        tmp_selection = pd.read_csv(f"{self.selout_path}")
        if self.steps_to_run['preprocess']:
            # print("!!! CAUTION, SERIAL!!!")
            filtered_tmp_selection = self._preprocess(tmp_selection, filtered_selection_path, #) #, parallel=False) #,
                                                        with_ba=True)
        else:
        # try:
            # filtered_tmp_selection = tmp_selection
            filtered_tmp_selection = pd.read_csv(rough_selection_path) #filtered_selection_path)
            mapproj_orig = glob.glob(f"{procdir}prj/orig/*_map.tif")
            print(f"- Reading rough selection with {len(filtered_tmp_selection)} out of {len(mapproj_orig)} mapproj images.")
        # except:
        #     print("No filtered selection found. Did you run step#3?")
        #     exit()

        if self.steps_to_run['clean_dataset']:
            prefix = 'ba_iter0'
                
            bad_images, all_images = self._clean_dataset(mapproj_match_offset_stats_path=
                                                         f"{self.procdir}{prefix}/"
                                                         f"run-mapproj_match_offset_stats.txt",
                                                         threshold_85p=self.sfs_opt.get('threshold_bad_image'),
                                                         min_count=self.sfs_opt.min_count)
            if os.path.islink(not_aligned_images_path):
                os.remove(not_aligned_images_path)

            if len(bad_images) > 0:
                bad_images.to_parquet(not_aligned_images_path)
            all_images.to_parquet(all_aligned_images_path)

        if self.steps_to_run['align_to_dem']:
            self._align_to_dem(filtered_tmp_selection)

        if self.steps_to_run['final_selection']:
            final_selection = self._final_selection(not_aligned_images_path=not_aligned_images_path,
                                                    filtered_selection_path=rough_selection_path, # filtered_selection_path,
                                                    final_selection_path=final_selection_path,
                                                    max_images_to_add=250)

        # update final selection before final steps
        if self.steps_to_run['get_coverage'] or self.steps_to_run['sfs'] or self.steps_to_run['postpro']:
            try:
                final_selection = pd.read_csv(rough_selection_path)
            except:
                print(f"* No final selection found. Using rough selection instead.")
                final_selection = pd.read_csv(rough_selection_path)
                # exit()

            # choose
            os.chdir(seldir)
            self.latest_selection = final_selection

        if self.steps_to_run['get_coverage']:
            self._get_coverage(use_rough_sel=False, use_priori_dem=True)

        if self.steps_to_run['sfs']:
            # run sfs
            self._run_sfs()

        if self.steps_to_run['postpro']:
            self._postpro()

    # individual steps
    def _rough_selection(self):
        start = time()
        self.selout_path = rough_imgsel_sites(self.tileid,
                                              boxcentersfil=self.sfs_opt.get('boxcentersfil'),
                                              lonlat=self.sfs_opt.get('lonlat'),
                                              input_shp=self.sfs_opt.get('input_shp'),
                                              input_tif=self.sfs_opt.get('input_tif'),
                                              latrange=self.sfs_opt.get('latrange'),
                                              lonrange=self.sfs_opt.get('lonrange'),
                                              )[0]

        logging.info(f"- Rough selection completed after {time() - start} seconds.")
        logging.info(f"- Rough selection saved to {self.selout_path}.")

    def _verify_download(self, selout_path):
        start = time()
        tmp_selection = pd.read_csv(f"{selout_path}")
        print(self.sfs_opt.get('source_url'))
        verify_and_download(self.tileid, tmp_selection, exist_replace=False,
                            source_url=self.sfs_opt.get('source_url'), )
        logging.info(f"- Downloaded after {time() - start} seconds.")

    def _preprocess(self, tmp_selection, filtered_selection_path, with_ba=True, parallel=True):
        start = time()

        filtered_tmp_selection = preprocess(self.tileid, tmp_selection, with_ba=with_ba, parallel=parallel,
                                            # rescale_by=1000
                                            )  # !!!!

        os.chdir(self.cwd)  # some ASP function seem to change dir...

        # update prj links to bundle-adjusted mapproj images
        for img in filtered_tmp_selection.img_name.values:
            if os.path.islink(f"{self.procdir}prj/{img}_map.tif"):
                os.remove(f"{self.procdir}prj/{img}_map.tif")
            os.symlink(f"{self.procdir}prj/ba_iter0/{img}_map.tif", f"{self.procdir}prj/{img}_map.tif")

        # save filtered selection to file
        filtered_tmp_selection.to_csv(filtered_selection_path)

        # symlink latest BA solution to ba folders
        dirs_to_move = {f"{self.procdir}ba_iter0": f"{self.procdir}ba",
                        f"{self.procdir}prj/ba_iter0": f"{self.procdir}prj/ba"}
        for dir_from, dir_to in dirs_to_move.items():
            if os.path.islink(dir_to):
                os.remove(dir_to)
            elif os.path.exists(dir_to):
                logging.warning(f"## {dir_to} dir exists and is not link. Maybe move it to {dir_from}?")
                shutil.rmtree(dir_to)
                #exit()
            os.symlink(dir_from, dir_to, target_is_directory=True)

        logging.info(f"- Preprocessing finalized after {time() - start} seconds.")

        return filtered_tmp_selection

    def _clean_dataset(self, mapproj_match_offset_stats_path, threshold_85p, min_count):
        start = time()

        bad_images, all_images = find_bad_images(mapproj_match_offset_stats_path,
                                                 threshold_85p, min_count)
        if len(bad_images) > 0:
            logging.info(f"- Removed {len(bad_images)} bad images after {time() - start} seconds.")
            return bad_images, all_images
        else:
            logging.info(f"- Removed 0 bad images after {time() - start} seconds.")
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
        # Copy final result to the reference "ba" files
        final_prefix = f'ba_iter{iteration}'

        # if there is no "adjust" for a given img, we can't mapproj it
        img_sel = filtered_tmp_selection.img_name.values
        img_sel = [x for x in img_sel if os.path.exists(f"{self.procdir}ba_align/run-{x}.adjust")]
        # img_sel = [x for x in img_sel if os.path.exists(f"{self.procdir}ba_iter0/run-{x}.adjust")]
        filtered_tmp_selection = filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(img_sel)]

        # remove old symlink to avoid crashes
        all_cub_links = glob.glob(f"{self.procdir}M*E.cub")
        all_csm_links = glob.glob(f"{self.procdir}M*E.json")
        for link in tqdm(all_cub_links+all_csm_links, desc="removing cameras symlinks"):
            os.remove(link)

        #  Produce calibrated cubes from all selected images, reduce resolution, DO NOT mapproject
        p_umap(partial(load_calibrate_project_img, tileid=self.tileid,
                       prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
                       project_imgs=False),
               filtered_tmp_selection.iterrows(),
               total=len(filtered_tmp_selection), desc="load_calibrate_project_img", num_cpus=12)

        # mapproject BA images
        mapproj_maxlit(self.tileid, cumindex=filtered_tmp_selection,
                       prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
                       # bundle_adjust_prefix=f"ba_iter0",
                       bundle_adjust_prefix=f"ba_align",
                       parallel=True,
                       target_resolution=self.sfs_opt.get('targetmpp'))
        exit()

        ############### TEST

        df = pd.read_csv(f"{self.procdir}unique_images_clusters.csv", header=None)
        print(len(filtered_tmp_selection), len(df.iloc[0].values))
        filtered_tmp_selection = filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(df.iloc[0].values)]
        print(len(filtered_tmp_selection))
        print(filtered_tmp_selection)
        # exit()
        # img_fix = df.iloc[0].values
        #
        # # repeat BA with constraint to ref DEM - not that useful, but it is in the manual
        # print(f"- Fixing good cameras with H/V="
        #       f"10/10 meters")
        # camera_position_uncertainty = [f"{self.procdir}{x}.cub 10 10" for x in img_fix]
        #
        # with open(self.sfs_opt.config_ba_path, 'r') as file:
        #     config = yaml.safe_load(file)
        # camera_position_uncertainty_h = config["camera_position_uncertainty_h"]
        # camera_position_uncertainty_v = config["camera_position_uncertainty_v"]
        # print(f"- Setting camera positions uncertainties to H/V="
        #       f"{camera_position_uncertainty_h}/{camera_position_uncertainty_v} meters")
        # camera_position_uncertainty.extend([
        #     f"{self.procdir}{x}.cub {camera_position_uncertainty_h} {camera_position_uncertainty_v}"
        #     for x in img_sel if x not in img_fix])
        # np.savetxt(f"{self.procdir}camera_position_uncertainty.txt", camera_position_uncertainty, delimiter="\n",
        #            fmt='%s')
        #
        # # Prepare arguments for bundle_adjust (single node is ok, only re-running final fit, no new matches)
        # ba_kwargs = {
        #     "imglist": [f"{x}.cub" for x in img_sel],
        #     "dem": f"{self.procdir}ldem_{self.tileid}.tif",
        #     "dirnam": self.procdir,
        #     "skip_matching": None,
        #     "input_adjustments_prefix": "ba_iter0/run",
        #     "o": f"ba_iter1/run",
        #     "match_files_prefix": f"ba/run",
        #     "use_csm": self.sfs_opt.get("use_csm"),
        #     "heights_from_dem": f"{self.procdir}ldem_{self.tileid}.tif",
        #     "heights_from_dem_uncertainty": 1000.0,
        #     # "heights_from_dem_robust_threshold": 0.1,
        #     "mapproj_dem": f"{self.procdir}ldem_{self.tileid}.tif",
        #     "use_mapproject": False,
        #     "camera_position_uncertainty": f"{self.procdir}camera_position_uncertainty.txt"
        # }
        #
        # # Load configuration
        # with open(self.sfs_opt.config_ba_path, 'r') as file:
        #     config = yaml.safe_load(file)
        #
        # # Remove any duplicates from ba_kwargs that are already set
        # config = {k: v for k, v in config.items() if
        #           k not in ['imglist', 'dem', 'heights_from_dem', 'dirnam', 'use_mapproject',
        #                     'input_adjustments_prefix', 'o', 'nodes_list', 'mapproj_dem',
        #                     'camera_position_uncertainty_h', 'camera_position_uncertainty_v']}
        #
        # # Add any additional parameters from config
        # ba_kwargs.update(config)
        #
        # print(ba_kwargs)
        # # Call bundle_adjust with **kwargs
        # # bundle_adjust(**ba_kwargs)
        # # exit()
        #
        # # END TEST
        #
        # # mapproject BA images
        # mapproj_maxlit(self.tileid, cumindex=filtered_tmp_selection,
        #                prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
        #                bundle_adjust_prefix=f"ba_iter1",
        #                parallel=True,
        #                target_resolution=self.sfs_opt.get('targetmpp'))
        #
        # exit()

        # # remove old symlink to avoid crashes
        # all_cub_links = glob.glob(f"{self.procdir}M*E.cub")
        # all_csm_links = glob.glob(f"{self.procdir}*.json")
        # for link in tqdm(all_cub_links+all_csm_links, desc="removing cameras symlinks"):
        #     os.remove(link)
        #
        # #  Produce calibrated cubes from all selected images, reduce resolution, DO NOT mapproject
        # p_umap(partial(load_calibrate_project_img, tileid=self.tileid,
        #                prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
        #                project_imgs=False),
        #        filtered_tmp_selection.iterrows(),
        #        total=len(filtered_tmp_selection), desc="load_calibrate_project_img", num_cpus=12)

        # exit()

        bad_images = []
        os.makedirs(f"{self.procdir}ba_iter{iteration}/adjust_csm", exist_ok=True)
        for idx, row in tqdm(filtered_tmp_selection.iterrows(), desc="rescale adjusted", total=len(filtered_tmp_selection)):
            MPP = row['RESOLUTION']
            img = row['img_name']
            redfact = max(1, self.sfs_opt.targetmpp // MPP + 1)

            try:
                if self.sfs_opt.get("use_csm"):
                    assert os.path.exists(f"{self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json")
                assert os.path.exists(f"{self.procdir}ba_iter{iteration}/run-{img}.adjust")
            except:
                if self.sfs_opt.get("use_csm"):
                    print(f"* Issue with {self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json or .adjust")
                else:
                    print(f"* Issue with {self.procdir}ba_iter{iteration}/run-{img}.adjust")

                bad_images.append(img)
                continue

            if self.sfs_opt.get('targetmpp') > 1 and self.sfs_opt.get("use_csm"):
                print(f"rescaling {self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json")
                scale_json_parameters(input_path=f"{self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json",
                                      output_path=f"{self.procdir}ba_iter{iteration}/adjust_csm"
                                                  f"/run-{img}.adjusted_state_red{self.sfs_opt.targetmpp}.json",
                                      scale_factor=redfact)
            elif self.sfs_opt.get("use_csm"):
                replace_with_symlink(f"{self.procdir}ba_iter{iteration}/adjust_csm"
                                                  f"/run-{img}.adjusted_state_red{self.sfs_opt.targetmpp}.json",
                                     f"{self.procdir}ba_iter{iteration}/run-{img}.adjusted_state.json")

        # update list of images without "bad ones" (images with missing files, etc - if too many, something is wrong)
        print(f"Removing {len(bad_images)} after resampling CSM.")
        filtered_tmp_selection = filtered_tmp_selection.loc[~filtered_tmp_selection[
            'img_name'].isin(bad_images)]
        img_sel = filtered_tmp_selection.img_name.values

        # mapproject BA images
        mapproj_maxlit(self.tileid, cumindex=filtered_tmp_selection,
                       prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
                       bundle_adjust_prefix=f"ba_iter{iteration}",
                       input_adjustments_prefix=f"ba_iter{iteration}", parallel=True,
                       target_resolution=self.sfs_opt.get('targetmpp'))

        # prepare list of pairs for stereo, sort by number of matches and quality)
        # TODO filter bad images out of convergence list
        convergence_file = os.path.join(self.procdir, final_prefix, "run-convergence_angles.txt")
        convergence_df = pd.read_csv(convergence_file, sep='\s+', comment="#", header=None)
        convergence_df.columns = ["left_image","right_image","25%","50%","75%","num_angles_per_pair"]
        convergence_df = convergence_df.sort_values(by="num_angles_per_pair", ascending=False)
        convergence_df = convergence_df.loc[convergence_df["75%"] >= 4.]
        convergence_df = convergence_df.loc[convergence_df["num_angles_per_pair"]>500]
        print(convergence_df)
        assert len(convergence_df)>0, "# Convergence criteria too strict. 0 images left. Fix."

        # select the first 30 (filtered) pairs to produce stereo
        stereo_pairs = convergence_df[['left_image', 'right_image']].values[:30]
        os.makedirs(os.path.join(self.procdir, 'stereo'), exist_ok=True)

        # make sure cameras are compatible (remove and re-link)
        for img in img_sel:
            if os.path.islink(f"{self.procdir}{img}.cub"):
                os.remove(f"{self.procdir}{img}.cub")
            os.symlink(f"{self.procdir}{img}.cal.echo.red{self.sfs_opt.get('targetmpp')}.cub",
                       f"{self.procdir}{img}.cub")

            if os.path.islink(f"{self.procdir}{img}.json"):
                os.remove(f"{self.procdir}{img}.json")
            os.symlink(f"{self.procdir}{img}.model_state_red{self.sfs_opt.get('targetmpp')}.json",
                       f"{self.procdir}{img}.json")

        # for each pair, produce local stereo DEM
        for pair in tqdm(stereo_pairs):
            pair = [os.path.basename(x).split('.cub')[0] for x in pair]
            print(pair[0], pair[1])
            map0 = os.path.join(self.procdir, 'prj', f'orig', f"{pair[0]}_map.tif")
            map1 = os.path.join(self.procdir, 'prj', f'orig', f"{pair[1]}_map.tif")
            if self.sfs_opt.use_csm:
                adjust0 = os.path.join(self.procdir, final_prefix, "adjust_csm", f"run-{pair[0]}.adjusted_state_red{self.sfs_opt.targetmpp}.json")
                adjust1 = os.path.join(self.procdir, final_prefix, "adjust_csm", f"run-{pair[1]}.adjusted_state_red{self.sfs_opt.targetmpp}.json")
            else:
                adjust0 = os.path.join(self.procdir, f"{pair[0]}.cub")
                adjust1 = os.path.join(self.procdir, f"{pair[1]}.cub")

            # adjust0 = os.path.join(self.procdir, f"{pair[0]}.json")
            # adjust1 = os.path.join(self.procdir, f"{pair[1]}.json")
            # print(map0, map1)

            # produce stereo pair
            stereo_pc_path = os.path.join(self.procdir,"stereo",f"{pair[0]}_{pair[1]}","run-PC.tif")
            if not os.path.exists(stereo_pc_path):
                if self.sfs_opt.use_csm:
                    parallel_stereo(self.procdir,
                                    [map0, map1, adjust0, adjust1],
                                    out_prefix=f'stereo/{pair[0]}_{pair[1]}/run',
                                    dem=f"{self.procdir}ldem_{self.tileid}.tif",
                                    stdout=f'stereo/stereo_{pair[0]}_{pair[1]}.log',
                                    stereo_algorithm="asp_mgm",
                                    subpixel_mode=9,
                                    alignment_method="affineepipolar", nodata_value=0.002
                                    )
                else:
                    parallel_stereo(self.procdir,
                                    [map0, map1, adjust0, adjust1],
                                    # [adjust0, adjust1],
                                    bundle_adjust_prefix=f'{final_prefix}/run',
                                    out_prefix=f'stereo/{pair[0]}_{pair[1]}/run',
                                    dem=f"{self.procdir}ldem_{self.tileid}.tif",
                                    stdout=f'stereo/stereo_{pair[0]}_{pair[1]}.log',
                                    stereo_algorithm="asp_mgm",
                                    subpixel_mode=9,
                                    alignment_method="affineepipolar", nodata_value=0.002
                                    )

            # convert stereo pc to DEM
            stereo_dem_path = os.path.join(self.procdir,"stereo",f"{pair[0]}_{pair[1]}","run-DEM.tif")
            if not os.path.exists(stereo_dem_path):
                point2dem(f"{self.procdir}stereo/",
                      point_cloud=stereo_pc_path,
                      t_srs=self.sfs_opt.crs_stereo_meters,
                      tr=self.sfs_opt.targetmpp)

        # make mosaic of all stereo DEMs
        stereo_dems = glob.glob(f"{self.procdir}stereo/*/run-DEM.tif")
        print(stereo_dems)
        assert len(stereo_dems) > 0, "* No stereo DEMs to mosaic."
        dem_mosaic(imgs=stereo_dems, dirnam=self.procdir, mean=None,
                   tr=self.sfs_opt.get('targetmpp'), output_prefix=f"stereo/mosaic_stereo.tif",
                   tif_compress='Deflate')

        # align mosaic of stereo DEMs to a priori DEM
        pc_align(self.procdir,
                 ["stereo/mosaic_stereo.tif", f"ldem_{self.tileid}_orig.tif"],
                 max_displacement=100,
                 compute_translation_only=None,
                 save_inv_transformed_reference_points=None,
                 o="stereo/run_align/run"
                 )

        # apply transformation to all BA-ed images
        bundle_adjust( [x+".cub" for x in img_sel],
                       f"{self.procdir}ldem_{self.tileid}.tif",
                       self.procdir,
                       use_csm=self.sfs_opt.get("use_csm"),
                       input_adjustments_prefix=f"ba_iter{iteration}/run",
                       initial_transform="stereo/run_align/run-inverse-transform.txt",
                       apply_initial_transform_only=None,
                       o="ba_align/run"
                      )

        # get maxlit of the BA+registered images
        mapproj_maxlit(self.tileid, cumindex=filtered_tmp_selection,
                       prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
                       bundle_adjust_prefix=f"ba_align",
                       input_adjustments_prefix=f"ba_align", parallel=True,
                       target_resolution=self.sfs_opt.get('targetmpp'))

        # repeat BA with constraint to ref DEM - not that useful, but it is in the manual
        camera_position_uncertainty = [f"{self.procdir}{x}.cub 100 10" for x in img_sel]
        np.savetxt(f"{self.procdir}camera_position_uncertainty.txt", camera_position_uncertainty, delimiter="\n", fmt='%s')

        # Prepare arguments for bundle_adjust (single node is ok, only re-running final fit, no new matches)
        ba_kwargs = {
            "imglist": [f"{x}.cub" for x in img_sel],
            "dem": f"{self.procdir}ldem_{self.tileid}.tif",
            "heights_from_dem": f"{self.procdir}ldem_{self.tileid}.tif",
            "dirnam": self.procdir,
            "skip_matching": None,
            "input_adjustments_prefix": "ba_align/run",
            "o": f"ba_align_ref/run",
            "match_files_prefix": f"ba/run",
            "use_csm": self.sfs_opt.get("use_csm"),
            "heights_from_dem": f"{self.procdir}ldem_{self.tileid}.tif",
            "heights_from_dem_uncertainty": 10.0,
            "heights_from_dem_robust_threshold": 0.1,
            "mapproj_dem": f"{self.procdir}ldem_{self.tileid}.tif",
            "use_mapproject": False,
            "camera_position_uncertainty": f"{self.procdir}camera_position_uncertainty.txt"
        }

        # Load configuration
        with open(self.sfs_opt.config_ba_path, 'r') as file:
            config = yaml.safe_load(file)

        # Remove any duplicates from ba_kwargs that are already set
        config = {k: v for k, v in config.items() if
                  k not in ['imglist', 'dem', 'heights_from_dem', 'dirnam', 'use_mapproject',
                            'input_adjustments_prefix', 'o', 'nodes_list', 'mapproj_dem']}

        # Add any additional parameters from config
        ba_kwargs.update(config)

        print(ba_kwargs)
        # Call bundle_adjust with **kwargs
        bundle_adjust(**ba_kwargs)

        # get new maxlit after ba with DEM constraint
        mapproj_maxlit(self.tileid, cumindex=filtered_tmp_selection,
                       prioridem_path=f"{self.procdir}ldem_{self.tileid}.tif",
                       bundle_adjust_prefix=f"ba_align_ref",
                       input_adjustments_prefix=f"ba_align_ref", parallel=True,
                       target_resolution=self.sfs_opt.get('targetmpp'))

        logging.info(f"- Alignment to DEM finalized after {time() - start} seconds.")

    def _final_selection(self, final_selection_path, filtered_selection_path, max_images_to_add=35, **kwargs):

        start = time()

        preliminary_selection_path = f"{self.procdir}final_selection_{self.tileid}_sel0.csv"
        list_selection_path = f"{self.procdir}final_selection_list_{self.tileid}_sel0.csv"
        print(f"retrieving {preliminary_selection_path}")

        if not os.path.exists(preliminary_selection_path):
            preliminary_selection_paths = select(self.tileid,
                                                 num_sel=1,
                                                 frac_diff=0.3,
                                                 exclude=self.sfs_opt.get("imgs_to_remove")[f"{self.tileid}"],
                                                 **kwargs)
        else:
            shutil.copy(preliminary_selection_path, f"{self.procdir}final_selection_{self.tileid}_sel0.csv.bak")
            preliminary_selection_paths = [f"{self.procdir}final_selection_{self.tileid}_sel{x}.csv" for x in range(1)]

        print("- Enhancing the preliminary selection to fill gaps.")
        enhanced_selection_path = f"{self.procdir}enhanced_selection_{self.tileid}_sel0.csv"

        # refine selection
        all_merged = pd.read_parquet(f"{self.procdir}all_merged_{self.tileid}.parquet")
        selection = pd.read_csv(preliminary_selection_paths[self.sel], sep=',')
        rough_selection = pd.read_csv(filtered_selection_path, sep=',')

        # only include images that have been bundle_adjusted
        aligned_selection = filter_imgsel(self.procdir, rough_selection, **kwargs)
        selection = selection.loc[selection.img_name.isin(aligned_selection.img_name.values)]

        additional_selection = improve_selection(selection=selection, all_merged=all_merged,
                                                 rough_selection=aligned_selection, )
        additional_selection.to_csv(enhanced_selection_path)

        print("- Adding images to get multiple illuminations per pixel.")
        final_selection = improve_selection_sunlon(selection=additional_selection, all_merged=all_merged,
                                                   rough_selection=aligned_selection, max_images_to_add=max_images_to_add)
        pd.DataFrame(final_selection).to_csv(list_selection_path)
        final_selection = aligned_selection.loc[aligned_selection.img_name.isin(final_selection)]

        final_selection.to_csv(enhanced_selection_path)
        final_selection.to_csv(final_selection_path)

        logging.info(f"- Final selection completed after {time() - start} seconds.")

        return final_selection

    def _get_coverage(self, **kwargs):
        start = time()
        postpro(self.tileid, self.sel, self.latest_selection, **kwargs)
        logging.info(f"- Alignment to DEM finalized after {time() - start} seconds.")

    def _run_sfs(self):
        start = time()
        sfs_on_tile(self.tileid, self.sel, self.latest_selection)
        logging.info(f"- Sfs finalized after {time() - start} seconds.")

    def _postpro(self):
        start = time()

        # tweak for aligned stuff
        print("pre", len(self.latest_selection))

        fil = (f"{self.procdir}sfs{self.sfs_opt.get('targetmpp')}_sel0_{self.sfs_opt.get('sfs_smoothness_weight')}_"
               f"{self.sfs_opt.get('sfs_initial_dem_constraint_weight')}/run-exposures-full.txt")

        df = pd.read_csv(fil, sep='\s+', header=None)
        df.columns = ['img', 'exp']

        print("len exp pre", len(df))
        df.drop_duplicates(inplace=True, subset=["img"])
        print("len exp post", len(df))

        img_in_exposures = [f.split('.cub')[0] for f, e in df.values if e>0.]
        sfs_selection = self.latest_selection.loc[self.latest_selection.img_name.isin(img_in_exposures)]
        assert len(sfs_selection) == len(img_in_exposures), \
            f"Not all images in exposures ({len(img_in_exposures)}) are in the sfs selection ({len(sfs_selection)}) ."

        # def func(elem):
        #     return int(elem.split('/')[-1].split('iteration_')[-1])
        #
        # aligned_images_path = os.path.join(self.procdir, 'lima_ba_1', 'iteration_*')
        # aligned_images_path = glob.glob(aligned_images_path)
        # aligned_images_path = sorted(aligned_images_path, key=func)[-1]
        # replace_with_symlink(os.path.join(self.procdir, 'prj', 'ba'), aligned_images_path, source_is_directory=True)
        # aligned_images_path = glob.glob(os.path.join(aligned_images_path, 'good_images_*.npy'))[0]
        # aligned_images = np.load(aligned_images_path)
        # print(aligned_images_path, len(aligned_images))

        # aligned_images_path = os.path.join(self.procdir, 'prj', 'ba_align', '*')
        # aligned_images_path = glob.glob(aligned_images_path)
        # aligned_images = [x.split('/')[-1].split('_map')[0] for x in aligned_images_path]

        # check_selected = True
        # if check_selected:
        #     self.latest_selection = self.latest_selection.loc[self.latest_selection["img_name"].isin(aligned_images)]
        #     print("post-selected", len(self.latest_selection))
        #     sampled_sel = self.latest_selection.sample(n=20)
        # else:
        #     rough_selection_path = f"{self.procdir}filtered_selection_{self.siteid}_{self.tileid}.csv"
        #     non_selected = pd.read_csv(rough_selection_path, sep=',')
        #     print("rough", len(non_selected))
        #     non_selected = non_selected.loc[non_selected["img_name"].isin(aligned_images)]
        #     print("rough aligned", len(non_selected))
        #     non_selected = non_selected.loc[~non_selected["img_name"].isin(self.latest_selection["img_name"].values)]
        #     print("post non-selected", len(non_selected))
        #     sampled_sel = non_selected.sample(n=20)
        #
        # print("Rendering LDEM")
        # postpro(self.tileid, self.sel, sampled_sel, use_rough_sel=False, use_priori_dem=True)
        # print("Rendering SDEM")
        # postpro(self.tileid, self.sel, sampled_sel, use_rough_sel=False, use_priori_dem=False)
        # exit()

        postpro(self.tileid, self.sel, sfs_selection, use_rough_sel=False, use_priori_dem=False)

        xyzi = f"{self.procdir}{os.path.basename(self.sfs_opt.xyzi_full).split('.XYZI')[0]}_XYZI_crop.parquet"
        prodsdir = f"{self.seldir}products/"
        siteid = f"{self.sfs_opt.get('site')[:2]}{self.tileid:02d}"

        check_alignment(self.tileid, self.sel, self.sfs_opt.xyzi_full, xyzi,
                        self.sfs_opt.input_shp,
                        #priormap=f"{self.procdir}ldem_{self.tileid}.tif",
                        priormap=f"{self.procdir}ldem_{self.tileid}.tif",
                        sfsmap=f"{prodsdir}{siteid}_GLDELEV_001.tif",
                        mask_shadows=f"{prodsdir}{siteid}_GLDOMOS_001.tif",
                        shadow_threshold=0.002,
                        target_resolution=self.sfs_opt.get('targetmpp'), default_smoothing_resol=5)
        logging.info(f"- Postpro finalized after {time() - start} seconds.")

    def initialize(self, init_fun):
        # Any initialization logic goes here
        pass

    def finalize(self, final_fun):
        # Any finalization logic goes here
        pass
