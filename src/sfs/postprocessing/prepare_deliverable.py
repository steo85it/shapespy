#!/usr/bin/env python3
import argparse
import json
from glob import glob
from pathlib import Path
from datetime import date

from sfs.postprocessing.deliverable_helpers import initials, polygon_coords_to_wkt, multipolygon_coords_to_wkt, \
    first_existing, run_gdalinfo, extract_bbox_lines, extract_proj4, generate_tile_deliverable_yaml, copy_if_exists
from sfs.postprocessing.blend_sfs_dem import prepare_sfs_blend

# ---------- README template producer ----------

def write_readme(out_dir: Path,
                 region_name: str,
                 tile_id: int,
                 bbox_lines: list[str],
                 proj4_line: str,
                 site_code: str,
                 wkt: str,):
    readme = []
    readme.append(f"Artemis {region_name} Shape-from-Shading Products".center(60, "="))
    readme.append("")
    readme.append(f"\tS. Bertone and R. A. Beyer, {date.today().isoformat()}")
    readme.append("")
    readme.append(f"The {region_name} Artemis site is defined with this WKT polygon in long/lat:")
    readme.append("")
    readme.append(wkt)
    readme.append("")
    readme.append(f"and has the following bounding box:")
    readme.append("")
    for ln in bbox_lines:
        readme.append(ln)
    readme.append("")
    readme.append(f"The first set of coordinates is in South Polar Stereographic, and the second set is in long/lat.")
    readme.append("")
    readme.append("All map-projected data in these directories are in a Polar Stereographic projection, "
                  "defined with the following PROJ.4 String:")
    readme.append(proj4_line)
    readme.append("")
    readme.append("This directory contains:")
    readme.append("")
    readme.append("* LROC-NAC-maps/M*-map.tif")
    readme.append("\tLROC NAC images orthorectified and cropped to the SfS DEM. These are \n"
                  "\t32-bit grayscale GeoTIFF files.")
    readme.append("")
    readme.append(f"* {site_code}-lola-improved.tif")
    readme.append("\tA LOLA 5 m/pixel DEM. These LOLA data comes from the Barker \n"
                  "\tet al. work at https://pgda.gsfc.nasa.gov/products/78 \n"
                  f"\tdesignated as 'Site{tile_id:02d}' on the GSFC site.")
    readme.append("")
    readme.append(f"* {site_code}-count.tif")
    readme.append("\tA count map.  Each pixel value indicates the number of illuminated LROC image \n"
                  "\tpixels (with a DN value greater than 0.001) that were used in the sfs solution \n"
                  "\tfor that pixel.")
    readme.append("")
    readme.append(f"* {site_code}-max-lit.tif")
    readme.append("\tMaximally-lit mosaic based on LROC NAC images. This ortho-mosaic \n"
                  "\tis a combination of the co-registered images in the LROC-NAC-maps \n"
                  "\trepository such that for each pixel in the output mosaic, the \n"
                  "\tbrightest pixel from the input images at that location is used. \n"
                  "\tThis provides a mosaic that 'appears' to have sunlight coming \n"
                  "\tfrom multiple directions, but attempts to show all of the illuminated \n"
                  "\tterrain in this area. This is a 32-bit GeoTIFF.")
    readme.append("")
    readme.append(f"* {site_code}-resolution.tif")
    readme.append("\tThis is a resolution map. Pixel value indicates the 'best'	\n"
                  "\tresolution from each source image pixel in each location \n"
                  "\tbased on the number of images actually used for the SfS \n"
                  "\tsolution. This is a 32-bit GeoTIFF.")
    readme.append("")
    readme.append(f"* {site_code}-sfs-dem.tif")
    readme.append("\tShape from Shading Digital Terrain Model as a GeoTIFF with	\n"
                  "\t32-bit pixels indicating the elevation with respect to the \n"
                  "\tlunar radius of 1,737,400 m at 5 m/pixel. In areas not \n"
                  "\tilluminated in any of the source LROC NAC images, one of	\n"
                  "\ttwo things are done. If the area is small, the pixels will \n"
                  "\tbe filled by interpolating the SfS data. If the area is	\n"
                  "\tlarger, then the area will be filled with improved LOLA \n"
                  "\tdata, and a smooth blend from SfS to LOLA will be applied.")
    readme.append("")
    readme.append(f"* {site_code}-sfs-dem-hs.tif")
    readme.append("\tThe above SfS DEM hillshaded.")
    readme.append("")
    readme.append(f"* {site_code}-sfs-dem-noblend.tif")
    readme.append(f"\tSame as the {site_code}_sfs_dem.tif above, but no blending from the \n"
                  "\tSfS solution to the LOLA data is performed, and a smoothed \n"
                  "\tLOLA terrain is placed into areas that do not have an SfS \n"
                  "\tsolution. This is effectively the DEM 'before' we blend the \n"
                  f"\tSfS into the LOLA to create the {site_code}_sfs_dem.tif.")
    readme.append("")
    readme.append(f"* {site_code}-sfs-height-error.tif")
    readme.append("\tA height uncertainty product derived from creating simulated \n"
                  "\timages by taking the sfs-dem and illuminating it in a manner	\n"
                  "\tsimilar to each source image.  Pixel values in the height-error map \n"
                  "\tare the maximum height perturbation at each pixel, in meters, \n"
                  "\tthat results in one of the simulated images (which correspond \n"
                  "\tto each original image) diverging from the corresponding	\n"
                  "\toriginal image by more than twice the difference between \n"
                  "\tthe unperturbed simulated image and the original image. \n"
                  "\tThis is a 32-bit GeoTIFF. Areas that were not illuminated \n"
                  "\tby any source image have their pixels set to the no-data value.")
    readme.append("")
    readme.append(f"* {site_code}-sfs-weight.tif")
    readme.append("\tThe weight showing the proportion of the SfS DEM in the blend \n"
                  "\twith the LOLA DEM (1 is for purely SfS and 0 is for purely LOLA). \n"
                  "\tThis is a 32-bit GeoTIFF. Note that the gaps or holes which were \n"
                  "\tfilled by interpolated SfS data register as DN value 1 (even \n"
                  "\tthough they were not illuminated), and only those gaps large \n"
                  "\tenough to need LOLA data have values less than 1.")
    readme.append("")
    readme.append("Notes")
    readme.append("-----")
    readme.append("All rasters are single-band GeoTIFFs, in the same CRS/extent/grid.")
    readme.append("")
    # Save
    out_path = out_dir / "README.txt"
    out_path.write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"  ✓ Wrote {out_path}")

# ---------- Main packer ----------

def build_deliverable_for_tile(root: Path,
                               out_root: Path,
                               tile_id: int,
                               tile2name: dict[int, str],
                               site_prefix: str = "nr"):
    """
    Build deliverable folder for a single tile_id found under root/tile_{id}/...
    Copies & renames products, writes README.txt with bbox/proj from the SfS DEM.
    """
    tile_dir = root / f"tile_{tile_id}"
    if not tile_dir.is_dir():
        print(f"✗ {tile_dir} not found. Skipping.")
        return

    # region_name = tile2name.get(str(tile_id), f"A3 tile {tile_id}")
    a3_code = f"MA{tile_id:02d}"
    # site_code = f"{site_prefix}" #{tile_id}"  # e.g., "nr3"

    for feat in tile2name.get("features", []):
        gid = feat.get("id")
        label = feat.get("properties", {}).get("label", "")
        pref = initials(label)
        geom = feat.get("geometry", {}) or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])

        if gtype == "Polygon":
            wkt = polygon_coords_to_wkt(coords)
        elif gtype == "MultiPolygon":
            wkt = multipolygon_coords_to_wkt(coords)
        else:
            continue  # skip non-(Multi)Polygon

        print(f"id={gid}\tsite_prefix={pref}\tlabel={label}\tWKT={wkt}")
        if gid == tile_id:
            region_name = label
            site_code = pref
            break

    # Output directory structure
    out_dir = out_root / f"{a3_code}_{region_name.replace(' ', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LROC-NAC-maps").mkdir(exist_ok=True)

    print(f"\n=== {a3_code} — {region_name} → {out_dir} ===")

    # ---- Source candidates (adjust if your layout differs) ----
    # Source “maps” to copy to LROC-NAC-maps
    maps_glob = tile_dir / "prj" / "ba_align_sel0" / "M*_map.tif"
    adjust_glob = tile_dir / "ba_align_sel0" / "run-M*E.adjust"
    print(adjust_glob)

    # Core products (canonical names from your message)
    prods_dir = tile_dir / "sel_0" / "products"
    prods_old_dir = tile_dir / "sel_0" / "products_old0813"
    src_resolution  = first_existing([prods_dir / f"{a3_code}_GLDBRES_001.tif"])
    src_sfs_dem     = first_existing([prods_dir / f"{a3_code}_GLDELEV_001.tif"])
    src_sfs_hs      = first_existing([prods_dir / f"{a3_code}_GLDHILL_001_315_45.tif"])
    src_count       = first_existing([prods_dir / f"{a3_code}_GLDMASK_001.tif"])
    src_max_lit     = first_existing([prods_dir / f"{a3_code}_GLDOMOS_001.tif"])
    src_height_err  = first_existing([prods_dir / f"{a3_code}_GLDSIGM_001.tif"])
    src_ldem        = first_existing([tile_dir / "ldem_0_5mpp.tif",
                                      tile_dir / f"ldem_{tile_id}_5mpp.tif",
                                      tile_dir / "ldem_5mpp_to_1mpp.tif"])
    sfs_logs = glob(str(tile_dir / "sfs*_sel0_*" / "run-log-sfs*txt"))
    src_sfs_log        = first_existing([prods_dir / "logs" / f"sfs_log.txt"]+sfs_logs)

    # ---- Copy NAC maps ----
    for src in sorted(glob(str(maps_glob))):
        # rename “*_map.tif” → “*-map.tif”
        src = Path(src)
        dst_name = src.name.replace("_map.tif", "-map.tif")
        copy_if_exists(src, out_dir / "LROC-NAC-maps" / dst_name)

    # ---- Copy NAC adjust ----
    for src in sorted(glob(str(adjust_glob))):
        src = Path(src)
        dst_name = src.name.replace("run-", "")
        copy_if_exists(src, out_dir / "LROC-NAC-adjust" / dst_name)


    # ---- Copy/rename core rasters ----
    copy_if_exists(src_resolution, out_dir / f"{site_code}-resolution.tif")
    copy_if_exists(src_sfs_dem,    out_dir / f"{site_code}-sfs-dem-noblend.tif")
    copy_if_exists(src_sfs_hs,     out_dir / f"{site_code}-sfs-dem-hs.tif")
    copy_if_exists(src_count,      out_dir / f"{site_code}-count.tif")
    copy_if_exists(src_max_lit,    out_dir / f"{site_code}-max-lit.tif")
    copy_if_exists(src_height_err, out_dir / f"{site_code}-sfs-height-error.tif")
    copy_if_exists(src_ldem,       out_dir / f"{site_code}-lola-improved.tif")
    copy_if_exists(src_sfs_log, out_dir / f"{site_code}-sfs_terrain_log.txt")

    # add blended
    prepare_sfs_blend(out_dir,
                      maxlit_path = out_dir / f"{site_code}-max-lit.tif",
                      sfsdem_path = out_dir / f"{site_code}-sfs-dem-noblend.tif",
                      prioridem_path = out_dir / f"{site_code}-lola-improved.tif",
                      output_dem=f'{site_code}-sfs-dem.tif',
                      output_weight=f'{site_code}-sfs-weight.tif',
    #                   stdout=out_dir / f"{site_code}-sfs_blend_terrain_log.txt"
                      )

    # ---- README metadata (use sfs-dem if available, else ldem) ----
    ref_for_readme = first_existing([out_dir / f"{site_code}-sfs-dem.tif",
                                     out_dir / f"{site_code}-lola-improved.tif"])
    if ref_for_readme is None:
        print("  ⚠ No DEM copied, cannot create README metadata.")
        return

    gi = run_gdalinfo(ref_for_readme)
    bbox_lines = extract_bbox_lines(gi)
    proj4_line = extract_proj4(gi)

    write_readme(out_dir, region_name, tile_id, bbox_lines, proj4_line, site_code, wkt)

    out_yaml = generate_tile_deliverable_yaml(
        site_prefix=site_prefix,
        template_yaml=out_root / "inventory.yaml",
        deliverables_root=out_dir,
        yaml_out_name= "inventory.yaml",

        base_terrain_path=out_dir / f"{site_code}-lola-improved.tif",
        final_bundle_adjust_prefix=out_dir / "LROC-NAC-adjust", #final_bundle_adjust_prefix,
        stereo_dems=[],
        sfs_terrain_path=out_dir / f"{site_code}-sfs-noblend-dem.tif",
        sfs_terrain_log=out_dir / f"{site_code}-sfs_terrain_log.txt", #sfs_terrain_log,
        sfs_blend_terrain_path=out_dir / f"{site_code}-sfs-dem.tif",
        # sfs_blend_terrain_log=out_dir / f"{site_code}-sfs_blend_terrain_log.txt", #sfs_blend_terrain_log,
        sfs_blend_weight_path=out_dir / f"{site_code}-sfs-weight.tif",
        sfs_height_error_path=out_dir / f"{site_code}-sfs-error.tif",
        max_lit_path=out_dir / f"{site_code}-max-lit.tif",
        orthophoto_dir=out_dir / "LROC-NAC-maps",
        orthophoto_postfix=None,
    )
    print("Wrote YAML:", out_yaml)

def main():
    ap = argparse.ArgumentParser(
        description="Pack SfS deliverables per tile: copy/rename rasters, write README."
    )
    ap.add_argument("--root", required=True, help="Root directory that contains tile_*/ subfolders")
    ap.add_argument("--out", required=True, help="Output root for deliverables")
    ap.add_argument("--tile2name", required=True,
                    help="JSON mapping of tile_id → region name (keys as strings, e.g. {'0':'Connecting ridge',...})")
    ap.add_argument("--tiles", default="all",
                    help="Comma-separated tile ids (e.g. '0,1,2') or 'all' for 0..12")
    ap.add_argument("--site-prefix", default="nr",
                    help="Prefix for site code in filenames (default: 'nr', so tile 3 → 'nr3')")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_root = Path(args.out).resolve()

    with open(args.tile2name, "r", encoding="utf-8") as f:
        tile2name = json.load(f)

    if args.tiles == "all":
        tiles = list(range(13))
    else:
        tiles = [int(t.strip()) for t in args.tiles.split(",") if t.strip()]

    for tid in tiles:
        build_deliverable_for_tile(root, out_root, tid, tile2name, site_prefix=args.site_prefix)

if __name__ == "__main__":

    # --root
    # /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/
    # --out
    # /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/deliverable/
    # --tile2name
    # /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/root/A3_Named_regions.geojson
    # --tiles
    # 12

    main()
