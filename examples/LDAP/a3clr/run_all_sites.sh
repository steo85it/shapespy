#!/usr/bin/env bash
#
# run_all_sites.sh
#
# Usage:
#   ./run_all_sites.sh site1 site2 site3 ...
#
# Or, if you have a file `siteids.txt` with one site per line:
#   ./run_all_sites.sh $(<siteids.txt)

if [ $# -lt 1 ]; then
  echo "Usage: $0 siteid [siteid ...]"
  exit 1
fi

for SITE in "$@"; do
  echo "=== PROCESSING SITE: $SITE ==="

  # 1) Compute VRM, slope & aspect rasters
  python compute_vrm.py "$SITE" || { echo "compute_vrm_slope_aspect failed for $SITE"; continue; }

#  # 2) Make false-color VRM composites
#  python falsecolor_vrm.py "$SITE" || { echo "falsecolor_vrm failed for $SITE"; }
#
#  # 4) Compute metrics (RMS, area<20°, PSD@scale) and save CSV
#  python dem_psd.py "$SITE" || { echo "compute_metrics failed for $SITE"; }
#
#  # 3) Generate difference maps (ΔVRM & ΔSlope)
#  python difference_maps.py "$SITE" || { echo "difference_maps failed for $SITE"; }
#
#  # 4) Compute metrics (RMS, area<20°, PSD@scale) and save CSV
#  python plot_slope_vrm.py "$SITE" || { echo "compute_metrics failed for $SITE"; }
#
#  # 4) Compute metrics (RMS, area<20°, PSD@scale) and save CSV
#  python slope_vrm_psd.py "$SITE" || { echo "compute_metrics failed for $SITE"; }

  echo "=== DONE SITE: $SITE ==="
done

echo "All done."
