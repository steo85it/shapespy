#!/usr/bin/env python
# coding: utf-8
import os
import subprocess
import sys

def get_gdalinfo(path):
    """Run gdalinfo on `path` and return its stdout as a string."""
    out = subprocess.check_output(['gdalinfo', path], text=True)
    return out

import re

def dms2dec(dms):
    """
    Convert a DMS string like 69d26'38.24"E or 89d 1'56.70"S
    into signed decimal degrees.
    """
    # allow optional spaces around the parts
    pattern = r"""
        ^\s*
        (\d+)\s*d\s*       # degrees
        (\d+)\s*'\s*       # minutes
        ([\d\.]+)\s*"\s*   # seconds
        ([NSEW])\s*        # hemisphere
        $
    """
    m = re.match(pattern, dms, re.IGNORECASE | re.VERBOSE)
    if not m:
        raise ValueError(f"Unrecognized DMS format: {dms!r}")
    deg, minutes, sec, hemi = m.groups()
    dd = int(deg) + int(minutes) / 60 + float(sec) / 3600
    if hemi.upper() in ('W', 'S'):
        dd = -dd
    return dd

def parse_gdalinfo(txt):
    # 1) Width & Height
    m = re.search(r'Size is\s+(\d+),\s*(\d+)', txt)
    width, height = map(int, m.groups())

    # 2) Resolution (Pixel Size)
    m = re.search(r'Pixel Size\s*=\s*\(\s*([-\d\.]+)\s*,\s*([-\d\.]+)\s*\)', txt)
    res_x, res_y = map(float, m.groups())

    # 3) Origin (needed to compute normalized pixel)
    m = re.search(r'Origin\s*=\s*\(\s*([-\d\.]+)\s*,\s*([-\d\.]+)\s*\)', txt)
    orig_x, orig_y = map(float, m.groups())

    # 4) Center – projected coords + DMS lon/lat
    m = re.search(
        r'Center\s*\(\s*([-\d\.]+)\s*,\s*([-\d\.]+)\s*\)\s*'   # proj X, Y
        r'\(\s*([^,]+)\s*,\s*([^\)]+)\s*\)',                   # DMS lon, DMS lat
        txt
    )
    cen_x, cen_y = map(float, m.groups()[:2])
    dms_lon, dms_lat = m.group(3).strip(), m.group(4).strip()

    # 5) Convert DMS → decimal
    lon_dec = dms2dec(dms_lon)
    lat_dec = dms2dec(dms_lat)

    return {
        'width': int(abs(width*res_x)),
        'height': int(abs(height*res_y)),
        'resolution': (res_x, res_y),
        'center_decimal': (lon_dec, lat_dec),
    }

if __name__ == '__main__':

    fpath = sys.argv[1]

    info = parse_gdalinfo(get_gdalinfo(fpath))

    print(info)