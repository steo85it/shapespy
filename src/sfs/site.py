import logging

logging.basicConfig(level=logging.INFO)

import argparse
import os
from importlib import resources

import yaml

from sfs.config import SfsOpt
from sfs.config_schema import validate_config
from sfs.pipeline import STAGE_ORDER, parse_steps_to_bitmap
from sfs.site_pipeline import SitePipelineMixin
from utils.path_utils import WorkspacePaths, resolve_workspace_root
from utils.yaml_utils import load_config_yaml, load_config_yaml_with_tileid


class Site(SitePipelineMixin):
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

        self.latest_selection = None

        self.sfs_opt = SfsOpt.get_instance()

        self.setup_config(**kwargs)
        self.setup_dirs(**kwargs)

        if self.sfs_opt.steps_to_run is None:
            self.steps_to_run = "1" * len(STAGE_ORDER)
        else:
            self.steps_to_run = self.sfs_opt.steps_to_run
        self.configure_steps(self.steps_to_run)

    def setup_config(self, **kwargs):

        with resources.open_text('sfs', 'default_config.yaml') as f:
            default_config = yaml.safe_load(f)
        self.sfs_opt.update_config(**default_config)

        kwargs_config = {k: v for k, v in kwargs.items() if v is not None}
        self.sfs_opt.update_config(**kwargs_config)

        parser = argparse.ArgumentParser(description="Dynamic Configuration for SfsOpt")
        for key in self.sfs_opt.__dict__.keys():
            parser.add_argument(f"--{key}", type=type(getattr(self.sfs_opt, key)), help=f"Set {key}")
        parser.add_argument("-f", "--fff", help="a dummy argument to fool ipython",
                            default="1")  # added to make jupyter notebook run
        args = parser.parse_args()

        if args.config_file is not None:
            self.config_file = args.config_file

            if args.tileid is not None:
                user_config = load_config_yaml_with_tileid(self.config_file, args)
            else:
                user_config = load_config_yaml(self.config_file)
            self.sfs_opt.update_config(**user_config)

        cli_config = {k: v for k, v in vars(args).items() if v is not None}
        self.sfs_opt.update_config(**cli_config)

        try:
            validate_config(self.sfs_opt.__dict__)
        except Exception as exc:  # Keep validation non-fatal for legacy configs
            logging.warning("Configuration validation warning: %s", exc)

        self.sfs_opt.display()

    def setup_dirs(self, **kwargs):

        if os.environ.get("SFS_WORKSPACE_ROOT") and self.sfs_opt.rootroot is None:
            logging.info("Using workspace root from SFS_WORKSPACE_ROOT.")
        elif self.sfs_opt.rootroot is None:
            logging.warning('No workspace root specified, using current directory')

        workspace_root = resolve_workspace_root(self.sfs_opt.rootroot)

        self.cwd = os.getcwd()
        self.siteid = self.sfs_opt.site
        self.tileid = self.sfs_opt.tileid
        self.sel = self.sfs_opt.sel

        self.paths = WorkspacePaths(workspace_root, self.siteid, self.tileid, self.sel)
        self.paths.ensure_directories()

        self.rootroot = WorkspacePaths._with_sep(workspace_root)
        self.rootdir = self.paths.rootdir_str
        self.procroot = self.paths.procroot_str
        self.procdir = self.paths.procdir_str
        self.seldir = self.paths.seldir_str

        self.sfs_opt.set('rootroot', self.rootroot)
        self.sfs_opt.set('rootdir', self.rootdir)
        self.sfs_opt.set('procroot', self.procroot)

        try:
            _ = self.sfs_opt.get("imgs_to_remove")[f"{self.tileid}"]
        except Exception:
            self.sfs_opt.set('imgs_to_remove', {f"{self.tileid}": []})

        os.makedirs(self.rootdir, exist_ok=True)
        os.makedirs(self.procdir, exist_ok=True)
        os.makedirs(self.seldir, exist_ok=True)

        if self.sfs_opt.get('sfsdir') is None:
            self.sfs_opt.set('sfsdir', f"{self.procdir}sfs{self.sfs_opt.get('targetmpp')}_"
                                       f"sel{self.sel}_"
                                       f"{self.sfs_opt.get('sfs_smoothness_weight')}_"
                                       f"{self.sfs_opt.get('sfs_initial_dem_constraint_weight')}/")

        if self.sfs_opt.config_ba_path == "":
            with resources.path('sfs.preprocessing', 'default_config_ba.yaml') as yaml_path:
                self.sfs_opt.config_ba_path = str(yaml_path)

        self.sfs_opt.to_yaml(str(self.paths.config_output_path(self.siteid)))

    def configure_steps(self, steps_to_run):
        """Normalize and validate the steps configuration.

        The method accepts either the legacy bitmap string ("111...") or a
        comma-separated list of step names (e.g., "rough_selection,preprocess").
        """

        bitmap, steps_dict = parse_steps_to_bitmap(steps_to_run)
        self.steps_to_run = steps_dict
        self.steps_to_run_bitmap = bitmap
