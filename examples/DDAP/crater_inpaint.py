#!/usr/bin/env python3
"""
Crater-aware inpainting of SfS DEM shadow regions (v2).

Changes vs v1:
- Shadow pixels are defined by a specific value in the mask (e.g. 0).
- A pixel buffer is added around the shadow region (binary dilation).
- The entire buffered region is treated as unknown and re-solved.
"""

import argparse
import numpy as np
import rasterio
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import binary_dilation

from scipy.ndimage import label

def remove_small_regions(mask, min_size):
    """
    Keep only connected True regions of size >= min_size (4-connectivity).
    Smaller regions are set to False.
    """
    if min_size <= 1:
        return mask

    labeled, num = label(mask)  # 1,2,...,num for connected components
    if num == 0:
        return mask

    counts = np.bincount(labeled.ravel())
    # counts[0] is background
    keep = counts >= min_size
    keep[0] = False

    filtered = keep[labeled]
    return filtered


# ---------------------------------------------------------------------
# Crater prior: simple bowl + rim model
# ---------------------------------------------------------------------
def build_crater_prior(
    dem,
    unknown_mask,
    center_row,
    center_col,
    rim_radius_px,
    pixel_size,
    depth_mode="slope",
    dd_target=0.2,
    dd_min=0.10,
    dd_max=0.25,
):
    """
    Construct an axisymmetric crater model on the same grid as `dem`.

    dem          : 2D array of elevations (float, in meters)
    unknown_mask : bool array, True where DEM is unconstrained (shadow+buffer)
                   (we avoid these pixels when fitting)
    center_row,col: crater center in pixel indices
    rim_radius_px: approximate rim radius in pixels
    pixel_size   : pixel size in meters (assume ~square pixels)
    depth_mode   : "slope" (default) or "simple"

      - "simple": depth = median(z_outer) - median(z_floor) as before.
      - "slope" : depth from radial wall slopes near rim + constrained d/D band.
                  Falls back to dd_target if needed.

    dd_target    : target d/D for simple craters (Mercury: ~0.2).
    dd_min/max   : allowed d/D range to avoid crazy deep/shallow solutions.

    Returns:
      prior_dem  : 2D array, crater model; outside ~1.5*R it copies DEM.
      crater_mask: bool array of pixels considered inside crater region.
    """
    nrows, ncols = dem.shape

    # Physical coordinates relative to crater center
    yy, xx = np.indices(dem.shape)
    y_phys = (yy - center_row) * pixel_size
    x_phys = (xx - center_col) * pixel_size
    r = np.sqrt(x_phys**2 + y_phys**2)

    R_phys = rim_radius_px * pixel_size
    crater_mask = r <= 1.5 * R_phys

    # Good pixels for statistics: illuminated, finite, within crater region
    good = (~unknown_mask) & np.isfinite(dem) & crater_mask
    if not np.any(good):
        raise RuntimeError("No good pixels in crater region to fit model.")

    # --- Outer level z0 from band just outside rim ---
    radial_ratio = r / R_phys
    outer = good & (radial_ratio > 1.1) & (radial_ratio < 1.5)
    if not np.any(outer):
        outer = good
    z0 = np.nanmedian(dem[outer])

    # ------------------------------------------------------------------
    # 1) "Simple" depth from any visible floor (original method)
    # ------------------------------------------------------------------
    depth_simple = None
    if depth_mode in ("simple", "slope"):
        floor = good & (radial_ratio < 0.4)
        if not np.any(floor):
            floor = good & (radial_ratio < 0.7)
        if np.any(floor):
            z_floor = np.nanmedian(dem[floor])
            depth_simple = max(1e-3, z0 - z_floor)

    # ------------------------------------------------------------------
    # 2) Slope-based depth from illuminated walls + d/D constraint
    # ------------------------------------------------------------------
    depth = None

    if depth_mode == "slope":
        # Gradients in physical units (m/m)
        dzdi = np.zeros_like(dem)
        dzdj = np.zeros_like(dem)
        dzdi[1:-1, :] = (dem[2:, :] - dem[:-2, :]) / (2 * pixel_size)
        dzdj[:, 1:-1] = (dem[:, 2:] - dem[:, :-2]) / (2 * pixel_size)

        # Radial unit vector (outward from center); avoid divide-by-zero at center
        with np.errstate(invalid="ignore", divide="ignore"):
            ur_y = np.where(r > 0, y_phys / r, 0.0)
            ur_x = np.where(r > 0, x_phys / r, 0.0)

        # Radial derivative dz/dr = grad · r_hat
        rad_slope = dzdi * ur_y + dzdj * ur_x  # m/m

        # Use illuminated wall pixels: say 0.6R < r < 0.95R
        wall = good & (radial_ratio > 0.6) & (radial_ratio < 0.95) & np.isfinite(rad_slope)

        if np.count_nonzero(wall) > 50:  # need enough samples
            s_obs = np.nanmedian(np.abs(rad_slope[wall]))  # m/m
            # For parabolic bowl z(r) = z0 - d(1 - (r/R)^2),
            # slope at rim ~ 2d / R
            d_slope = 0.5 * s_obs * R_phys  # meters
            d_over_D_slope = d_slope / (2 * R_phys)

            # Enforce physically reasonable band
            d_over_D = np.clip(d_over_D_slope, dd_min, dd_max)
            depth = d_over_D * 2 * R_phys
        else:
            # Not enough wall pixels → fall back
            pass

        # If slope-based depth failed, fall back systematically
        if depth is None:
            if depth_simple is not None:
                depth = depth_simple
            else:
                depth = dd_target * 2 * R_phys  # pure canonical d/D

    elif depth_mode == "simple":
        if depth_simple is None:
            depth = dd_target * 2 * R_phys
        else:
            depth = depth_simple
    else:
        raise ValueError(f"Unknown depth_mode: {depth_mode}")

    # ------------------------------------------------------------------
    # Bowl + rim (same as before, but using the chosen depth)
    # ------------------------------------------------------------------
    depth = max(1e-3, depth)  # keep >0

    x = r / R_phys

    # Bowl: z0 - depth*(1 - (r/R)^2) inside rim, z0 outside
    bowl = z0 - depth * np.clip(1.0 - x**2, 0.0, None)

    # Rim height from data (optional)
    rim_band = good & (radial_ratio > 0.8) & (radial_ratio < 1.2)
    if np.any(rim_band):
        z_rim = np.nanmedian(dem[rim_band])
        rim_height = max(0.0, z_rim - z0)
    else:
        rim_height = 0.0
    rim_sigma = 0.1 * R_phys  # width of Gaussian rim (in meters)

    rim = rim_height * np.exp(-0.5 * ((r - R_phys) / rim_sigma) ** 2)

    prior = bowl + rim

    # Outside crater region, just copy original DEM
    prior[~crater_mask] = dem[~crater_mask]

    return prior, crater_mask


# ---------------------------------------------------------------------
# Poisson inpainting of residuals
# ---------------------------------------------------------------------
def poisson_inpaint_residual(dem, unknown_mask, prior):
    """
    Perform harmonic inpainting of the residual (dem - prior) inside
    unknown regions (shadow + buffer).

    dem         : original SfS DEM (2D array)
    unknown_mask: bool array, True where we want to re-solve
    prior       : crater prior DEM (2D array)

    Returns:
      dem_filled : DEM with unknown regions replaced by
                   prior + inpainted residual.
    """
    residual = dem - prior
    residual[~np.isfinite(residual)] = np.nan

    # ERASE any information in unknown region: we don't trust ASP interp there
    residual[unknown_mask] = np.nan

    n_unknown = np.count_nonzero(unknown_mask)
    if n_unknown == 0:
        return prior

    nrows, ncols = dem.shape

    # Map each unknown pixel to an equation index
    idx = -np.ones_like(residual, dtype=int)
    idx[unknown_mask] = np.arange(n_unknown)

    A = lil_matrix((n_unknown, n_unknown), dtype=float)
    b = np.zeros(n_unknown, dtype=float)

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    coords = list(zip(*np.where(unknown_mask)))

    for eq, (i, j) in enumerate(coords):
        A[eq, eq] = 4.0
        for di, dj in neighbors:
            ni, nj = i + di, j + dj
            if 0 <= ni < nrows and 0 <= nj < ncols:
                if unknown_mask[ni, nj]:
                    A[eq, idx[ni, nj]] = -1.0
                else:
                    val = residual[ni, nj]
                    if np.isfinite(val):
                        b[eq] += val
            else:
                # outside array -> treat as zero residual (optional)
                pass

    x = spsolve(A.tocsr(), b)

    residual_filled = residual.copy()
    residual_filled[unknown_mask] = x

    dem_filled = prior + residual_filled
    return dem_filled


# ---------------------------------------------------------------------
# I/O wrapper
# ---------------------------------------------------------------------
def run(args):
    # Read DEM
    with rasterio.open(args.dem) as src:
        dem = src.read(1).astype(np.float64)
        profile = src.profile
        transform = src.transform

    nodata = profile.get("nodata", None)
    if nodata is not None:
        dem = np.where(dem == nodata, np.nan, dem)

    # Approx pixel size (assume north-up, square-ish pixels)
    pixel_size = float(abs(transform.a))

    # Read shadow mask
    with rasterio.open(args.shadow) as msk_src:
        shadow_raw = msk_src.read(1)

    base_shadow = (shadow_raw <= args.shadow_value)

    # Optionally remove tiny shadow/nodata regions
    if args.min_shadow_region_size > 1:
        base_shadow = remove_small_regions(base_shadow, args.min_shadow_region_size)

    # Approx pixel size (assume north-up, square-ish pixels)
    pixel_size = float(abs(transform.a))
    R_phys = args.rim_radius_px * pixel_size

    # Current unknown_mask: shadow==shadow_value + buffer (everywhere)
    if args.buffer_px > 0:
        structure = np.ones((3, 3), dtype=bool)
        unknown_mask = binary_dilation(base_shadow, structure=structure,
                                       iterations=args.buffer_px)
    else:
        unknown_mask = base_shadow

    # --- NEW: restrict unknowns to crater interior only ---
    nrows, ncols = dem.shape
    yy, xx = np.indices(dem.shape)
    y_phys = (yy - args.center_row) * pixel_size
    x_phys = (xx - args.center_col) * pixel_size
    r = np.sqrt(x_phys**2 + y_phys**2)

    interior_mask = r <= R_phys * (1.0 + args.interior_margin)

    unknown_mask = unknown_mask & interior_mask


    # ---- build crater prior (analytical model with slope/dD option) ----
    prior, crater_mask = build_crater_prior(
        dem,
        unknown_mask,
        center_row=args.center_row,
        center_col=args.center_col,
        rim_radius_px=args.rim_radius_px,
        pixel_size=pixel_size,
        depth_mode=args.depth_mode,
        dd_target=args.dd_target,
        dd_min=args.dd_min,
        dd_max=args.dd_max,
    )

    # Optionally write the prior DEM for comparison (unchanged logic)
    if args.prior_out is not None:
        prior_prof = profile.copy()
        prior_out = prior.astype(np.float32)
        if nodata is not None:
            prior_out[~np.isfinite(dem)] = nodata
            prior_prof.update(dtype=rasterio.float32, nodata=nodata)
        else:
            prior_prof.update(dtype=rasterio.float32)
        with rasterio.open(args.prior_out, "w", **prior_prof) as dst:
            dst.write(prior_out, 1)
        print(f"Wrote crater prior (analytical model) to: {args.prior_out}")

    # ---- Poisson inpaint residual in unknown region (same as before) ----
    dem_filled = poisson_inpaint_residual(dem, unknown_mask, prior)

    # ------------------------------------------------------------------
    # Radial blending: filled DEM inside, original DEM outside
    # ------------------------------------------------------------------
    # r, R_phys, r_ratio were already computed above; if not, recompute:
    # yy, xx = np.indices(dem.shape)
    # y_phys = (yy - args.center_row) * pixel_size
    # x_phys = (xx - args.center_col) * pixel_size
    # r = np.sqrt(x_phys**2 + y_phys**2)
    R_phys = args.rim_radius_px * pixel_size
    r_ratio = r / R_phys

    # Radius where to start blending (slightly inside crater)
    r0 = args.blend_inner_frac               # e.g. 0.9
    # Outer radius where blending ends (pure original DEM)
    r1 = r0 + args.blend_width_frac          # e.g. 0.9 + 0.3 = 1.2

    # Safety: keep r0 >= 0
    r0 = max(0.0, r0)
    # Ensure r1 > r0
    if r1 <= r0:
        r1 = r0 + 1e-3

    # Initialize weights: default 1 (use filled DEM)
    w = np.ones_like(dem_filled, dtype=np.float64)

    # Region where we taper from 1 -> 0
    taper = (r_ratio > r0) & (r_ratio < r1)
    if np.any(taper):
        t = (r_ratio[taper] - r0) / (r1 - r0)  # 0..1
        # cosine taper from 1 to 0:
        # at t=0: w=1; at t=1: w=0
        w[taper] = 0.5 * (1.0 + np.cos(np.pi * t))

    # Outside r1: w=0 (use original DEM)
    w[r_ratio >= r1] = 0.0

    # Where original DEM is NaN (nodata), force w=1 to keep filled DEM
    w[~np.isfinite(dem)] = 1.0

    # Blend
    dem_blended = w * dem_filled + (1.0 - w) * dem

    # ------------------------------------------------------------------
    # Restore nodata & write out
    # ------------------------------------------------------------------
    if nodata is not None:
        out = dem_blended.astype(np.float32)
        out[~np.isfinite(dem)] = nodata
        profile.update(dtype=rasterio.float32, nodata=nodata)
    else:
        out = dem_blended.astype(np.float32)
        profile.update(dtype=rasterio.float32)

    with rasterio.open(args.out, "w", **profile) as dst:
        dst.write(out, 1)

    print(f"Wrote filled DEM to: {args.out}")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Crater-aware inpainting of shadowed SfS DEM regions (v2, slope+d/D)."
    )
    p.add_argument("--dem", required=True, help="Input SfS DEM (GeoTIFF).")
    p.add_argument("--shadow", required=True,
                   help="Shadow mask GeoTIFF (e.g. 0 = shadow, 1 = lit).")
    p.add_argument("--shadow-value", type=float, default=0.0,
                   help="Mask value that means 'shadow' (default: 0).")
    p.add_argument("--buffer-px", type=int, default=2,
                   help="Buffer (dilation) around shadow, in pixels (default: 2).")

    p.add_argument("--center-row", type=int, required=True,
                   help="Crater center row index (0-based).")
    p.add_argument("--center-col", type=int, required=True,
                   help="Crater center column index (0-based).")
    p.add_argument("--rim-radius-px", type=float, required=True,
                   help="Approximate crater rim radius in pixels.")

    # NEW: depth control
    p.add_argument("--depth-mode", choices=["simple", "slope"],
                   default="slope",
                   help="How to set crater depth: 'simple' (floor vs outside) "
                        "or 'slope' (wall slopes + d/D band). Default: slope.")
    p.add_argument("--dd-target", type=float, default=0.2,
                   help="Target depth/diameter ratio for simple craters "
                        "(default: 0.2).")
    p.add_argument("--dd-min", type=float, default=0.10,
                   help="Minimum allowed d/D (default: 0.10).")
    p.add_argument("--dd-max", type=float, default=0.25,
                   help="Maximum allowed d/D (default: 0.25).")

    p.add_argument("--out", required=True,
                   help="Output DEM filename (GeoTIFF).")
    p.add_argument("--prior-out", default=None,
                   help="Optional: output filename for crater prior (analytical model).")
    p.add_argument("--interior-margin", type=float, default=0.05,
                   help="Fractional margin beyond rim radius where inpainting "
                        "is allowed (default: 0.05 -> up to 1.05*R).")
    p.add_argument("--blend-width-frac", type=float, default=0.4,
                   help="Fractional width beyond interior margin over which to "
                        "blend back to the original DEM (default: 0.2 -> "
                        "blend from R*(1+interior_margin) to R*(1+interior_margin+0.2)).")
    p.add_argument("--blend-inner-frac", type=float, default=0.9,
                   help="Radius (in units of R) where blending from filled "
                        "DEM to original DEM starts (default: 0.9 -> start "
                        "a bit inside the rim).")
    p.add_argument("--min-shadow-region-size", type=int, default=1,
                   help="Minimum size (in pixels) of a shadow region to be "
                        "treated as unknown. Smaller regions are ignored "
                        "(default: 1 = no filtering).")


    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
