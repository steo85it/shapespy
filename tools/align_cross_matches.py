from pathlib import Path
from lightglue import LightGlue, SuperPoint, DISK
from lightglue.utils import load_image, rbd
from lightglue import viz2d
import torch
import cv2
import os

import numpy as np
from matplotlib import pyplot as plt
from lightglue.utils import numpy_image_to_torch
import xarray as xr
import rioxarray
from rasterio._io import Resampling
import glob
import itertools as it
import pandas as pd

# set up lightglue
torch.set_grad_enabled(False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 'mps', 'cpu'

extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)  # load the extractor
matcher = LightGlue(features="superpoint").eval().to(device)

# prepare files
rootdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_6/"
procdir = f"{rootdir}sel_0/prj/ba_align/"
imgs = glob.glob(f"{procdir}*_map.tif")[:]
print(imgs)
#nac0 = f"{procdir}M017670865S_cropped.2m.tif"

# get dem bounds
dem = xr.open_dataarray(f"{rootdir}ldem_6.tif")
#dem.data = dem.data * 1e3
#dem.rio.to_raster(f"{procdir}ldem5mpp_cropped_meters.tif")
xmin, ymin, xmax, ymax = dem.rio.bounds()
clip_box = [xmin, xmax, ymin, ymax]
print(clip_box)

img_combs = it.combinations(imgs, 2)

results = []
for nac0, nac1 in img_combs:

    print(f"- Processing {os.path.basename(nac0)} vs {os.path.basename(nac1)}")

    #print(nac0, nac1)
    #continue
    
    nac_da0 = xr.open_dataarray(nac0)

    nac_da1 = xr.open_dataarray(nac1)

    # print(nac_da0)
    # print(nac_da1)

    if False:
        # clip reference image to dem
        nac_da0_clip = nac_da0.rio.clip_box(minx=clip_box[0], maxx=clip_box[1], miny=clip_box[2], maxy=clip_box[3])

        nac_da1_match = nac_da1.rio.reproject_match(nac_da0, resampling=Resampling.cubic_spline)
        nac_da1_clip = nac_da1_match.rio.clip_box(minx=clip_box[0], maxx=clip_box[1], miny=clip_box[2], maxy=clip_box[3])
    else:
        nac_da0_clip = nac_da0
        nac_da1_clip = nac_da1
        
    # # nac_da0.plot(robust=True)
    # fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    # nac_da0_clip.plot(robust=True, ax=ax[0])
    # nac_da1_clip.plot(robust=True, ax=ax[1])

    image0 = nac_da0_clip.fillna(0).data
    image1 = nac_da1_clip.fillna(0).data

    image0 = image0.transpose((1, 2, 0))
    image1 = image1.transpose((1, 2, 0))

    image0 = image0 / np.max(image0) * 255.
    image1 = image1 / np.max(image1) * 255.

    # print(image0.shape)
    # print(image1.shape)

    image0 = numpy_image_to_torch(image0)
    image1 = numpy_image_to_torch(image1)

    # image0 = load_image(images / "DSC_0411.JPG")
    # image1 = load_image(images / "DSC_0410.JPG")

    feats0 = extractor.extract(image0.to(device))
    feats1 = extractor.extract(image1.to(device))

    matches01 = matcher({"image0": feats0, "image1": feats1})

    feats0, feats1, matches01 = [rbd(x) for x in [feats0, feats1, matches01]]  # remove batch dimension

    kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
    m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]

    # axes = viz2d.plot_images([image0, image1])
    # viz2d.plot_matches(m_kpts0, m_kpts1, color="lime", lw=0.2)
    # viz2d.add_text(0, f'Stop after {matches01["stop"]} layers', fs=20)

    # print(image0.shape, m_kpts0.shape, m_kpts1.shape)

    kpc0, kpc1 = viz2d.cm_prune(matches01["prune0"]), viz2d.cm_prune(matches01["prune1"])
    # viz2d.plot_images([image0, image1])
    # viz2d.plot_keypoints([kpts0, kpts1], colors=[kpc0, kpc1], ps=10)

    # print(image0.shape, kpts0.shape, kpts1.shape, kpc0.shape, kpc1.shape)
    # print(kpc0)
    # print(kpts0)
    # print(kpc1)
    # print(kpts1)

    n_matches = len(m_kpts0.numpy())
    if n_matches < 10:
        print(f"- Too few matches {n_matches} < 10.")
        continue
    else:
        xoff, yoff = np.mean(m_kpts1.numpy() - m_kpts0.numpy(), axis=0)
        xstd, ystd = np.std(m_kpts1.numpy() - m_kpts0.numpy(), axis=0)
        print("xyoff (px):", xoff, yoff,
              "xy std (px)", xstd, ystd)
                    
    try:
        _, inliers = cv2.findHomography(m_kpts0.numpy(), m_kpts1.numpy(), cv2.USAC_MAGSAC, 1, 0.999, 10000)
    except:
        print(f"- Failed with {len(m_kpts0.numpy())} and {len(m_kpts1.numpy())}.")
        continue
        
    inliers = (inliers > 0).squeeze()

    print(f'There are {sum(inliers)} inliers')

    kpts0_inliers = m_kpts0[inliers]

    kpts1_inliers = m_kpts1[inliers]

    # print(kpts0_inliers)
    # print(kpts1_inliers)
    # print(kpts1_inliers - kpts0_inliers)
    # print(np.mean(kpts1_inliers.numpy() - kpts0_inliers.numpy(), axis=0))
    # print(np.std(kpts1_inliers.numpy() - kpts0_inliers.numpy(), axis=0))

    # viz2d.plot_images([image0, image1])
    # viz2d.plot_keypoints([kpts0_inliers, kpts1_inliers], ps=10)

    transform_ds = nac_da0_clip.rio.transform()
    transform_ds = np.vstack(transform_ds).reshape(3, 3)
    xyrot = transform_ds[:2, :2]
    xyoff = transform_ds[:2, -1]
    kpts0_inliers_crs = np.einsum('ij, jk -> ik', kpts0_inliers.numpy(), xyrot) + xyoff
    # print(kpts0_inliers_crs)

    transform_ds = nac_da1_clip.rio.transform()
    transform_ds = np.vstack(transform_ds).reshape(3, 3)
    xyrot = transform_ds[:2, :2]
    xyoff = transform_ds[:2, -1]
    kpts1_inliers_crs = np.einsum('ij, jk -> ik', kpts1_inliers.numpy(), xyrot) + xyoff
    # print(kpts1_inliers_crs)

    xoff, yoff = np.mean(kpts1_inliers_crs - kpts0_inliers_crs, axis=0)
    xstd, ystd = np.std(kpts1_inliers_crs - kpts0_inliers_crs, axis=0)
    print("xyoff:", xoff, yoff,
          "xy std", xstd, ystd)

    results.append([os.path.basename(nac0), os.path.basename(nac1), n_matches, len(kpts0_inliers), xoff, yoff, xstd, ystd])

df = pd.DataFrame(results)
print(df)
df.to_parquet(f"{rootdir}results_gl.parquet")
df.to_csv(f"{rootdir}results_gl.csv")

if False:
#    continue
    
    # print(nac_da1)

    nac_da1['x'] = nac_da1['x'] - xoff
    nac_da1['y'] = nac_da1['y'] - yoff

    # print(nac_da1)

    nac_da1.rio.to_raster(f"{nac1.split('.tif')[0]}_aligned.tif")
