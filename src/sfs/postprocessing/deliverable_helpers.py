from __future__ import annotations
import subprocess
import argparse, json, os, shutil, re
from pathlib import Path
from typing import Iterable, Union, Dict, List, Optional
import yaml
from datetime import datetime

PathLike = Union[str, Path]

# ---------- Helpers ----------


def initials(label: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", label)
    return "".join(w[0].lower() for w in words)


def ring_to_wkt(ring):
    # ensure closed
    if ring[0] != ring[-1]:
        ring = ring + [ring[0]]
    return ", ".join(f"{x} {y}" for x, y in ring)


def polygon_coords_to_wkt(coords):
    # coords: [ring0, ring1, ...]; ring0 exterior, others holes
    rings_wkt = []
    for ring in coords:
        rings_wkt.append(f"({ring_to_wkt(ring)})")
    return "POLYGON (" + ", ".join(rings_wkt) + ")"


def multipolygon_coords_to_wkt(coords):
    # coords: [ polygon1_coords, polygon2_coords, ... ]
    polys_wkt = []
    for poly in coords:
        rings_wkt = []
        for ring in poly:
            rings_wkt.append(f"({ring_to_wkt(ring)})")
        polys_wkt.append("(" + ", ".join(rings_wkt) + ")")
    return "MULTIPOLYGON (" + ", ".join(polys_wkt) + ")"

def run_gdalinfo(path: Path) -> str:
    """Run gdalinfo and return stdout as text (raises on failure)."""
    res = subprocess.run(
        ["gdalinfo", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout

def extract_bbox_lines(gdalinfo_text: str):
    """
    Pull out the four 'Upper Left/Lower Left/Upper Right/Lower Right' lines
    exactly as gdalinfo prints them. Returns a list[str] in the same order.
    """
    lines = gdalinfo_text.splitlines()
    pat = re.compile(r"^(Upper Left|Lower Left|Upper Right|Lower Right)\s*\(.+\)$")
    hits = [ln for ln in lines if pat.search(ln)]
    # Preserve gdal's order (UL, LL, UR, LR) if possible
    order = ["Upper Left", "Lower Left", "Upper Right", "Lower Right"]
    hits_sorted = []
    for key in order:
        for ln in hits:
            if ln.startswith(key):
                hits_sorted.append(ln)
                break
    return hits_sorted or hits  # fallback

def extract_proj4(gdalinfo_text: str) -> str:
    """
    Return the PROJ.4 string line if present; otherwise a minimal stereographic string.
    """
    lines = gdalinfo_text.splitlines()
    for ln in lines:
        if "+proj=" in ln:
            # return the full line (gdalinfo typically prints "PROJ.4 string is: +proj=...")
            return ln.strip()
    # Fallback (lunar south pole stereographic)
    return "+proj=stere +lon_0=0 +lat_0=-90 +R=1737400 +units=m"

def copy_if_exists(src: Path, dst: Path):
    if src != None and src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  ✓ Copied {src.name} → {dst.relative_to(dst.parent.parent)}")
    else:
        print(f"  ⚠ Missing {src} for {dst}")

def glob_one(pattern: str) -> Path | None:
    hits = list(Path().glob(pattern))
    return hits[0] if hits else None

def first_existing(paths):
    for p in paths:
        if p and Path(p).is_file():
            return Path(p)
    return None
#####

def load_list(arg: Optional[str]) -> list[str]:
    """Single value, comma-list, or filename (one per line, # comments allowed)."""
    if not arg:
        return []
    p = Path(arg)
    if p.is_file():
        with p.open() as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    return [s for s in (x.strip() for x in arg.split(",")) if s]

def _copy_any(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)

def _copy_and_rel(src: Optional[PathLike], into: Path, tile_dir: Path) -> Optional[str]:
    """Copy a single file/dir into `into/` and return relative posix path; None if src is None."""
    if src is None:
        return None
    src = Path(src)
    dst = into / src.name
    # _copy_any(src, dst)
    return dst.relative_to(tile_dir).as_posix()

def _copy_list_and_rel(sources: Iterable[PathLike], into: Path, tile_dir: Path) -> list[str]:
    rels = []
    for s in sources:
        s = Path(s)
        dst = into / s.name
        # _copy_any(s, dst)
        rels.append(dst.relative_to(tile_dir).as_posix())
    return rels

# --- main function that updates your template keys exactly -------------------
def generate_tile_deliverable_yaml(
    *,
    site_prefix: str,
    template_yaml: PathLike,
    deliverables_root: PathLike,

    # exact template keys you want to fill:
    base_terrain_path: Optional[PathLike] = None,
    final_bundle_adjust_prefix: Optional[PathLike] = None,  # dir OK
    stereo_dems: Iterable[PathLike] = (),
    sfs_terrain_path: Optional[PathLike] = None,
    sfs_terrain_log: Optional[PathLike] = None,
    sfs_blend_terrain_path: Optional[PathLike] = None,
    sfs_blend_terrain_log: Optional[PathLike] = None,
    sfs_blend_weight_path: Optional[PathLike] = None,
    sfs_height_error_path: Optional[PathLike] = None,
    max_lit_path: Optional[PathLike] = None,
    orthophoto_dir: Optional[PathLike] = None,              # dir OK
    orthophoto_postfix: Optional[str] = None,

    # optional extra assets
    extras: Dict[str, Iterable[PathLike]] = None,

    # subdir layout within the deliverable
    subdirs: Dict[str, str] = None,

    # output yaml name
    yaml_out_name: Optional[str] = None,
) -> Path:
    subdirs = subdirs or {
        "terrain": "terrain",
        "stereo": "stereo_dems",
        "sfs": "sfs",
        "logs": "logs",
        "ba": "bundle_adjust",
        "maxlit": "illumination",
        "orthos": "orthophotos",
        "extras": "extras",
    }
    extras = extras or {}

    template_yaml = Path(template_yaml)
    deliverables_root = Path(deliverables_root)

    # per-tile directory
    tile_dir = deliverables_root
    # tile_dir_name = f"{site_prefix}_{tile_id}"
    # tile_dir = deliverables_root / tile_dir_name
    tile_dir.mkdir(parents=True, exist_ok=True)

    # materialize subdirs
    terrain_dir  = tile_dir #/ subdirs["terrain"]
    stereo_dir   = tile_dir #/ subdirs["stereo"]
    sfs_dir      = tile_dir #/ subdirs["sfs"]
    logs_dir     = tile_dir #/ subdirs["logs"]
    ba_dir       = tile_dir #/ subdirs["ba"]
    maxlit_dir   = tile_dir #/ subdirs["maxlit"]
    orthos_dir   = tile_dir #/ subdirs["orthos"]
    extras_root  = tile_dir #/ subdirs["extras"]

    # load YAML (mapping), keep existing content/keys
    with open(template_yaml, "r") as f:
        base = yaml.safe_load(f) or {}

    # copy & set fields (to relative paths)
    if base_terrain_path is not None:
        base["base_terrain_path"] = _copy_and_rel(base_terrain_path, terrain_dir, tile_dir)

    if final_bundle_adjust_prefix is not None:
        base["final_bundle_adjust_prefix"] = _copy_and_rel(final_bundle_adjust_prefix, ba_dir, tile_dir)

    stereo_list = list(stereo_dems) if stereo_dems else []
    if stereo_list:
        base["stereo_dems"] = _copy_list_and_rel(stereo_list, stereo_dir, tile_dir)

    if sfs_terrain_path is not None:
        base["sfs_terrain_path"] = _copy_and_rel(sfs_terrain_path, sfs_dir, tile_dir)

    if sfs_terrain_log is not None:
        base["sfs_terrain_log"] = _copy_and_rel(sfs_terrain_log, logs_dir, tile_dir)

    if sfs_blend_terrain_path is not None:
        base["sfs_blend_terrain_path"] = _copy_and_rel(sfs_blend_terrain_path, sfs_dir, tile_dir)

    if sfs_blend_terrain_log is not None:
        base["sfs_blend_terrain_log"] = _copy_and_rel(sfs_blend_terrain_log, logs_dir, tile_dir)

    if sfs_blend_weight_path is not None:
        base["sfs_blend_weight_path"] = _copy_and_rel(sfs_blend_weight_path, sfs_dir, tile_dir)

    if sfs_height_error_path is not None:
        base["sfs_height_error_path"] = _copy_and_rel(sfs_height_error_path, sfs_dir, tile_dir)

    if max_lit_path is not None:
        base["max_lit_path"] = _copy_and_rel(max_lit_path, maxlit_dir, tile_dir)

    if orthophoto_dir is not None:
        base["orthophoto_dir"] = _copy_and_rel(orthophoto_dir, orthos_dir, tile_dir)

    if orthophoto_postfix is not None:
        base["orthophoto_postfix"] = str(orthophoto_postfix)

    # optional extras: grouped under their own subfolders
    for name, items in (extras or {}).items():
        outdir = extras_root / name
        rels = _copy_list_and_rel(items, outdir, tile_dir)
        # store under a top-level key "extras:<name>" if you like,
        # or attach to base under "extras"
        base.setdefault("extras", {})
        base["extras"][name] = rels

    # remove if not provided
    if not stereo_list:  # nothing passed → omit key
        base.pop("stereo_dems", None)

    if not orthophoto_postfix:  # None or "" → omit key
        base.pop("orthophoto_postfix", None)

    if not sfs_blend_terrain_log:  # None or "" → omit key
        base.pop("sfs_blend_terrain_log", None)

    # # provenance helpers
    # base.setdefault("tile_id", tile_id)
    # base.setdefault("site_prefix", site_prefix)
    # base.setdefault("deliverable_dir", tile_dir_name)
    # base.setdefault("generated_utc", datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))

    out_yaml = tile_dir / (yaml_out_name or f"inventory_{site_prefix}_{tile_id}.yaml")
    with open(out_yaml, "w") as f:
        yaml.safe_dump(base, f, sort_keys=False)
    return out_yaml

# # --- argparse wiring: add your new inputs -----------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--template_yaml", required=True)
# parser.add_argument("--deliverables_root", required=True)
# parser.add_argument("--tile_id", required=True)
# parser.add_argument("--site_prefix", required=True)
#
# # paths you want to inject:
# parser.add_argument("--base_terrain_path")
# parser.add_argument("--final_bundle_adjust_prefix")
# parser.add_argument("--stereo_dems", help="comma-list or file with one path per line")
# parser.add_argument("--sfs_terrain_path")
# parser.add_argument("--sfs_terrain_log")
# parser.add_argument("--sfs_blend_terrain_path")
# parser.add_argument("--sfs_blend_terrain_log")
# parser.add_argument("--sfs_blend_weight_path")
# parser.add_argument("--sfs_height_error_path")
# parser.add_argument("--max_lit_path")
# parser.add_argument("--orthophoto_dir")
# parser.add_argument("--orthophoto_postfix")
#
# # parse & normalize
# args = parser.parse_args()
#
# stereo_list = load_list(args.stereo_dems)

# call

