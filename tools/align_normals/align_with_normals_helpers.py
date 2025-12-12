import glob
import json
import os
import random
import gc
import time

import numpy as np
import pandas as pd
import xarray as xr
from affine import Affine
from tqdm import tqdm
import zarr
from scipy.sparse import load_npz, save_npz, block_diag

from asp.functions import set_asp, image_align, dem_mosaic, mapproject
from tools.align_normals.coordinates_operations import apply_transform_get_residuals
from tools.general_util import replace_with_symlink, checkpoint
from tools.photometry.helpers import simulate_hillshade, normalize_hillshade
from tools.normals import (
    solve_normals_with_checkpoint,
    compute_image_contribution_to_A_b,
    transform_contributions,
    load_contributions,
    exclude_contributions,
    add_contributions,
    get_sparse_lsqr_system_from_images  # Checkpoint-enabled version.
)
from tools.sun_angles import calculate_sun_angles

# Set the ASP directory.
aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-2024-06-19-x86_64-Linux/"
set_asp(aspdir)


def setup_iteration_directory(base_dir, iteration, extraction_images, coarsen=1):
    """
    Set up the directory for the current iteration and create symlinks to previous iteration's normals if available.
    """
    iteration_dir = os.path.join(base_dir, f"iteration_{iteration}/")
    os.makedirs(iteration_dir, exist_ok=True)

    if iteration > 0:
        try:
            replace_with_symlink(os.path.join(iteration_dir, "Nx_newest.npy"),
                                   os.path.join(base_dir, f"iteration_{iteration-1}", "Nx_newest.npy"))
            replace_with_symlink(os.path.join(iteration_dir, "Ny_newest.npy"),
                                   os.path.join(base_dir, f"iteration_{iteration-1}", "Ny_newest.npy"))
            replace_with_symlink(os.path.join(iteration_dir, "Nz_newest.npy"),
                                   os.path.join(base_dir, f"iteration_{iteration-1}", "Nz_newest.npy"))
        except:
            print("No updated normals found; defaulting to a priori normals.")

    # only update "good" modified images
    if iteration > 0:
        old_iter_dir = os.path.join(base_dir, f"iteration_{iteration - 1}")
        old_bad = pd.read_csv(f'{old_iter_dir}/excluded_images/res_stats.csv')
        print("old_bad", len(old_bad))
        pd.set_option('display.max_columns', None)
        pd.set_option('display.max_rows', None)
        print(old_bad[
                  ['img', 'n_matches', 'x_median', 'y_median', 'mi_z_norm_x', 'mi_z_norm_y', 'x_offset', 'y_offset']])
        print((',').join(old_bad.img.values))
        new_good = old_bad.loc[
                               (old_bad.n_matches >= 50) # so that stats are representative
                               # & (np.abs(old_bad.x_median) <= 5) & (np.abs(old_bad.y_median) <= 5) # set same as image resolution (if not applying corrections)
                               & (np.abs(old_bad.x_median-old_bad.x_offset) <= 2) & (np.abs(
                                   old_bad.y_median+old_bad.y_offset) <= 2) &  # set same as image resolution (if not applying corrections)
                               (old_bad.mi_z_norm_x <=2) & (old_bad.mi_z_norm_y <=2) # unsure if changes with resolution
                                ]

        exclude = [] #'M1100947268RE','M137110790RE'] #'M113448313RE'] #'M167846520LE','M1174257739RE',
        # tile 0
        # if iteration == 1:
        #     exclude = ['M141860381LE','M137131084LE']
        # elif iteration == 2:
        #     exclude = ['M1122977297LE','M1378643238RE','M190021054LE','M141860381RE','M141860381LE','M137131084LE',
        #                'M1120618533RE','M108796553LE','M1376279755RE','M108796553RE','M1181804308LE']
        # elif iteration == 3:
        #     exclude = ['M1378643238RE','M141860381RE','M141860381LE','M108796553RE','M1131532117LE',
        #                'M108796553LE']
        if len(exclude) > 0:
            print(f"- {exclude} were excluded as bad.")

        print("new_good", len(new_good))
        print(new_good[['img', 'n_matches', 'x_median','y_median','mi_z_norm_x','mi_z_norm_y','x_offset','y_offset']])

        new_good = new_good.img.values
        new_good = np.unique([x for x in new_good if x not in exclude])
        print("new_good", len(new_good))
        print((',').join(new_good))
        new_bad = [x for x in np.unique(old_bad.img.values) if x not in new_good]
        # old_good = pd.read_csv(f'{old_iter_dir}/used_images/res_stats_used.csv')
        try:
            old_good = np.load(os.path.join(base_dir, f"iteration_{iteration-1}", f"good_images_{iteration-1}.npy"))
        except:
            print("- Getting old good images by exclusion...unsafe!")
            old_good = np.unique([x for x in extraction_images if x not in old_bad.img.values])
        print("old_good:", len(old_good))
        tot_good = np.unique(np.concatenate([old_good, new_good], axis=0))
        print(f"new good, new bad @ iteration #{iteration}:", len(tot_good), len(new_bad))
        if len(new_good) == 0:
            print(f"# No new images added at iteration {iteration}. Stop.")
            exit()

    else:
        # get list of good images
        try:
            df = pd.read_csv(f"{base_dir}../unique_images_clusters_below_1.8m.csv", header=None)
            tot_good = [x for x in df.iloc[0].values if x in extraction_images]
        except:
            print("- No unique clusters. Taking all images.")
            tot_good = [x for x in extraction_images]
        print(f"- {len(tot_good)} images already well aligned.")

    # tot_good.tolist().extend(['M1166902128LE','M149993823RE','M182958653RE','M1414315802LE','M1414343903RE','M1406836003RE',
    #                  'M1332229052LE','M1352795394RE','M1184147844LE','M1141798123LE'])
    np.save(f"{iteration_dir}good_images_{iteration}.npy", tot_good)

    for img in tqdm(extraction_images, desc="Preparing input images"):
        if iteration == 0:
            source_file = os.path.join(base_dir, "../prj/test_5mpp", f"{img}_map.tif")
        else:
            if img in new_good:
                # source_file = glob.glob(os.path.join(base_dir, f"iteration_{iteration-1}", "excluded_images", "bin_*", f"{img}", f"{img}_new.tif"))[0]
                # source_file = os.path.join(base_dir, f"iteration_{iteration-1}", f"{img}_map.tif")
                adjust_file = glob.glob(os.path.join(base_dir, f"iteration_{iteration-1}", "excluded_images", "bin_*", f"run-{img}.adjust"))[0]
                bin_dir = os.path.dirname(adjust_file)
                source_file = os.path.join(bin_dir, img, f'{img}_new.tif')
                target_mpp = 5
                mapproject(
                    from_=os.path.join(base_dir, "../prj", "test_5mpp", f"{img}.cub"),
                    to=source_file,
                    bundle_adjust_prefix=os.path.join(bin_dir, "run"),
                    dem=glob.glob(os.path.join(base_dir, '..', f"ldem_*_{target_mpp}mpp.tif"))[0],
                    dirnam=bin_dir,
                    use_csm=True,
                    mpp=target_mpp,
                    threads=2,
                    tif_compress='LZW',
                    stdout=os.path.join(bin_dir, f"tmp_mapproj_{img}.log")
                )
            elif img in old_good:
                source_file = os.path.join(base_dir, f"iteration_{iteration-1}", f"{img}_map.tif")
            elif img in new_bad:
                source_file = os.path.join(base_dir, f"../prj/test_5mpp", f"{img}_map.tif")
            else:
                print(f"Weird situation for {img}: not good nor bad! Default to original.")
                source_file = os.path.join(base_dir, "../prj/test_5mpp", f"{img}_map.tif")
                # exit()

            # try:
            #     source_file = glob.glob(os.path.join(base_dir, f"iteration_{iteration-1}", "excluded_images", "bin_*", f"{img}", f"{img}_new.tif"))[0]
            # except:
            #     print(f"Falling back to original for {img}")
            #     source_file = os.path.join(base_dir, "../prj/test_5mpp", f"{img}_map.tif")

        if (iteration == 0) and (coarsen > 1):
            source_file_coarse = os.path.join(iteration_dir, "tmp", f"{img}_cox{coarsen}_map.tif")
            os.makedirs(os.path.dirname(source_file_coarse), exist_ok=True)
            if not os.path.exists(source_file_coarse):
                img_da = xr.open_dataarray(source_file).squeeze()
                original_transform = img_da.rio.transform()
                crs = img_da.rio.crs
                img_da = img_da.coarsen(x=coarsen, boundary='trim').mean().coarsen(y=coarsen, boundary='trim').mean()
                new_transform = Affine(original_transform.a * coarsen, original_transform.b, original_transform.c,
                                       original_transform.d, original_transform.e * coarsen, original_transform.f)
                img_da.rio.write_transform(new_transform, inplace=True)
                img_da.rio.write_crs(crs, inplace=True)
                img_da.rio.to_raster(source_file_coarse, compress='LZW')
                source_file = source_file_coarse

        # link selected origin to new iter map
        assert os.path.exists(source_file), f"* Missing {source_file}."
        replace_with_symlink(os.path.join(iteration_dir, f"{img}_map.tif"), source_file)


    # generate mosaic of meas_aligned
    mosaic_path = f"{iteration_dir}max_lit_pre_{iteration}.tif"
    if False and not os.path.exists(mosaic_path):
        imgs_for_mosaic = [os.path.join(iteration_dir, f"{img}_map.tif") for img in tot_good]
        print(len(imgs_for_mosaic))
        dem_mosaic(imgs=imgs_for_mosaic,
                   dirnam=iteration_dir, tr=5,
                   max=None, output_prefix=mosaic_path,
                   tif_compress='LZW')
        # exit()

    return iteration_dir, tot_good


def build_sparse_lsqr_system_iteration(iteration_dir, alb, dr3, sazim3, salt3, lambda_prior=0, padding=1,
                                       Nx_prior=None, Ny_prior=None, Nz_prior=None):
    """
    Build and save the sparse LSQR system for the current iteration.
    Calls the checkpoint-enabled function get_sparse_lsqr_system_from_images.
    """

    pdir = iteration_dir

    A_xx_sparse_path = f"{pdir}A_xx_sparse.npz"
    A_xy_sparse_path = f"{pdir}A_xy_sparse.npz"
    A_yy_sparse_path = f"{pdir}A_yy_sparse.npz"
    b_combined_path = f"{pdir}b_combined.npy"
    global_valid_indices_path = f"{pdir}global_valid_indices.npy"

    if os.path.exists(b_combined_path): # last created

        # Form the final global LSQR matrix.
        A_xx_sparse = load_npz(A_xx_sparse_path)
        A_xy_sparse_sym = load_npz(A_xy_sparse_path)
        A_yy_sparse = load_npz(A_yy_sparse_path)
        print(f"A_xx_sparse: {A_xx_sparse.shape}, nnz={A_xx_sparse.nnz}")
        print(f"A_yy_sparse: {A_yy_sparse.shape}, nnz={A_yy_sparse.nnz}")
        print(f"A_xy_sparse_sym: {A_xy_sparse_sym.shape}, nnz={A_xy_sparse_sym.nnz}")

        A_combined = block_diag([A_xx_sparse, A_yy_sparse], format="csr")
        A_combined += A_xy_sparse_sym
        print(f"A_combined: {A_combined.shape}, nnz={A_combined.nnz}")
        b_combined = np.load(b_combined_path)
        print(f"b_combined: {b_combined.shape}")
        global_valid_indices = np.load(global_valid_indices_path)

        return A_combined, b_combined, global_valid_indices

    else:
        return get_sparse_lsqr_system_from_images(
            alb, dr3, sazim3, salt3, padding=padding, lambda_prior=lambda_prior,
            Nx_prior=Nx_prior, Ny_prior=Ny_prior, Nz_prior=Nz_prior
        )

def prepare_align_single_image(img, selection_df, pdir, output_dir, Nx, Ny, Nz, grid):
    """
    Prepare alignment for a single excluded image by generating its hillshade.
    """
    img_output_dir = os.path.join(output_dir, f"{img}/")
    os.makedirs(img_output_dir, exist_ok=True)

    image_info = selection_df[selection_df['img_name'] == img]
    del(selection_df)
    sun_elevation, sun_azimuth = calculate_sun_angles(image_info.iloc[0], reference_grid=grid)

    hillshade_out = os.path.join(img_output_dir, f"{img}_hs.tif")
    meas_robust_out = os.path.join(img_output_dir, f"{img}_orig.tif")
    measured_in_path = os.path.join(pdir, f"{img}_map.tif")

    if os.path.exists(hillshade_out):
        return measured_in_path, hillshade_out, meas_robust_out

    # mask with valid pixels
    def mask_by_valid_pixels(Nx, valid_pixels):
        """
        Given a 2D array Nx and a 1D array 'valid_pixels' (indices in the flattened array),
        return a copy of Nx where elements whose flattened index is not in valid_pixels are set to np.nan.

        Parameters:
          Nx : np.ndarray
             2D input array (e.g., shape (4002, 4002)).
          valid_pixels : np.ndarray or list
             1D array of valid indices.

        Returns:
          np.ndarray: Nx with invalid elements replaced by np.nan.
        """
        # Flatten the array.
        flat = Nx.flatten()
        # Create a boolean mask (default False).
        mask = np.zeros(flat.shape, dtype=bool)
        # Mark valid indices as True.
        mask[valid_pixels] = True
        # Replace elements not in valid_pixels with np.nan.
        flat_masked = np.where(mask, flat, np.nan)
        # Reshape back to original shape.
        return flat_masked.reshape(Nx.shape)

    valid_pixels_file = os.path.join(pdir, "valid_pixels.npy")
    valid_pixels = np.load(valid_pixels_file)
    # add padding for consistency with valid_pixels
    padding = 1
    Nx = np.pad(Nx, ((padding, padding), (padding, padding)), mode="edge")
    Ny = np.pad(Ny, ((padding, padding), (padding, padding)), mode="edge")
    Nz = np.pad(Nz, ((padding, padding), (padding, padding)), mode="edge")
    # mask
    Nx = mask_by_valid_pixels(Nx, valid_pixels)
    Ny = mask_by_valid_pixels(Ny, valid_pixels)
    Nz = mask_by_valid_pixels(Nz, valid_pixels)
    # Remove padding.
    Nx = Nx[padding:-padding, padding:-padding]
    Ny = Ny[padding:-padding, padding:-padding]
    Nz = Nz[padding:-padding, padding:-padding]

    start = time.time()
    checkpoint(
        hillshade_out,
        lambda: normalize_hillshade(simulate_hillshade(Nx, Ny, Nz, grid, sun_azimuth, sun_elevation),
                                    measured_in_path, hillshade_out, meas_robust_out)
    )
    print(f"Hillshade generation finished in {time.time() - start} seconds.")
    return measured_in_path, hillshade_out, meas_robust_out


def align_single_image(img, measured_in_path, hillshade_out, meas_robust_out, output_dir, aspdir, dem=None):
    """
    Perform alignment for a single excluded image.
    """
    img_output_dir = os.path.join(output_dir, f"{img}/")
    os.makedirs(img_output_dir, exist_ok=True)

    if (not os.path.exists(hillshade_out)) or (not os.path.exists(meas_robust_out)):
        print(f"{img} hillshade or robust image missing. Skipping alignment.")
        return img, None

    if dem is None:
        checkpoint(
            os.path.join(img_output_dir, f"run-{img}-transform.txt"),
            image_align,
            img_output_dir,
            images=[hillshade_out, measured_in_path],
            output_prefix=os.path.join(img_output_dir, "run"),
            inlier_threshold=20,
            alignment_transform="rigid",
            o=os.path.join(img_output_dir, "run-align-intensity.tif"),
            stdout=os.path.join(img_output_dir, "log_ia.txt")
        )
    else:
        checkpoint(
            os.path.join(img_output_dir, f"run-{img}-ecef-transform.txt"),
            image_align,
            img_output_dir,
            images=[hillshade_out, measured_in_path],
            output_prefix=os.path.join(img_output_dir, "run"),
            inlier_threshold=50,
            alignment_transform="translation", # "rigid", #
            ecef_transform_type="translation", # "rigid", #
            dem1=dem,
            dem2=dem,
            o=os.path.join(img_output_dir, "run-align-intensity.tif"),
            stdout=os.path.join(img_output_dir, "log_ia.txt")
        )

    if os.path.exists(os.path.join(img_output_dir, "run-transform.txt")):
        os.rename(
            os.path.join(img_output_dir, "run-transform.txt"),
            os.path.join(img_output_dir, f"run-{img}-transform.txt")
        )
    elif not os.path.exists(os.path.join(img_output_dir, f"run-{img}-transform.txt")):
        print(f"{img} transform missing. Skipping.")
        return img, None

    if os.path.exists(os.path.join(img_output_dir, "run-ecef-transform.txt")):
        os.rename(
            os.path.join(img_output_dir, "run-ecef-transform.txt"),
            os.path.join(img_output_dir, f"run-{img}-ecef-transform.txt")
        )
    elif not os.path.exists(os.path.join(img_output_dir, f"run-{img}-ecef-transform.txt")):
        print(f"{img} ecef transform missing. Skipping.")
        return img, None

    residuals = apply_transform_get_residuals(
        img=img, meas_path=measured_in_path,
        transform_path=os.path.join(img_output_dir, f"run-{img}-transform.txt"),
        match_file_binary_path=os.path.join(img_output_dir, f"run-{img}_hs__{img}_map-clean.match"),
        output_dir=img_output_dir,
        aspdir=aspdir
    )
    return img, residuals


def align_excluded_images_parallel(excluded_images, extraction_images, selection_df, pdir, output_dir, Nx, Ny, Nz, aspdir, dem):
    """
    Prepare arguments for parallel alignment of excluded images.
    """
    Nx_ext = os.path.splitext(Nx)[1]
    if Nx_ext == '.npy':
        tmp = xr.open_dataarray(dem).squeeze()
        grid = {"x": tmp["x"], "y": tmp["y"], "crs": tmp.rio.crs}
        Nx = np.load(Nx)
        Ny = np.load(Ny)
        Nz = np.load(Nz)
    elif Nx_ext == '.tif':
        Nx = xr.open_dataarray(Nx).squeeze()
        grid = {"x": Nx["x"], "y": Nx["y"], "crs": Nx.rio.crs}
        Nx = Nx.values
        Ny = xr.open_dataarray(Ny).squeeze().values
        Nz = xr.open_dataarray(Nz).squeeze().values
    else:
        print(f"Unknown extension in normals: {Nx_ext}. Exiting.")
        exit()

    align_args = []
    for excluded_image in tqdm(excluded_images, desc="Preparing alignment args"):
        measured_in_path, hillshade_out, meas_robust_out = prepare_align_single_image(
            extraction_images[excluded_image], selection_df, pdir, output_dir, Nx, Ny, Nz, grid)
        align_args.append((extraction_images[excluded_image], measured_in_path, hillshade_out, meas_robust_out,
                           output_dir, aspdir, dem))
    return align_args


def load_transform_exclude_in_batches(output_dir, excluded_images, extraction_images, valid_pixels, A_path, b_path, batch_size):
    """
    Process and apply adjustments in batches (for excluding images) to update A and b.
    """
    A_adjusted = load_npz(A_path)
    b_adjusted = np.load(b_path)

    total_images = len(excluded_images)
    for i in tqdm(range(0, total_images, batch_size), desc="Loading batch"):
        batch_num = i // batch_size + 1
        batch = excluded_images[i:i + batch_size]
        print(f"Processing batch {batch_num}/{(total_images + batch_size - 1) // batch_size}")
        adjustments = load_contributions(output_dir, [extraction_images[x] for x in batch])
        A_combined, b_x_sparse, b_y_sparse = transform_contributions(adjustments, len(valid_pixels), valid_pixels)
        del adjustments
        if A_combined is None:
            continue
        A_adjusted, b_adjusted = exclude_contributions(A_adjusted, b_adjusted, A_combined, b_x_sparse, b_y_sparse, len(valid_pixels))
    return A_adjusted, b_adjusted


def load_transform_add_in_batches(output_dir, updated_images, extraction_images, valid_pixels, A_path, b_path, batch_size):
    """
    Process and apply adjustments in batches (for adding back images) to update A and b.
    """
    A_adjusted = load_npz(A_path)
    b_adjusted = np.load(b_path)

    total_images = len(updated_images)
    for i in tqdm(range(0, total_images, batch_size), desc="Loading batch"):
        batch_num = i // batch_size + 1
        batch = updated_images[i:i + batch_size]
        print(f"Processing batch {batch_num}/{(total_images + batch_size - 1) // batch_size}")
        adjustments = load_contributions(output_dir, [extraction_images[x] for x in batch])
        A_combined, b_x_sparse, b_y_sparse = transform_contributions(adjustments, len(valid_pixels), valid_pixels)
        del adjustments
        A_adjusted, b_adjusted = add_contributions(A_adjusted, b_adjusted, A_combined, b_x_sparse, b_y_sparse, len(valid_pixels))
    return A_adjusted, b_adjusted


def compute_adjustment_for_image(excluded_images, extraction_images, alb, dr3, sazim3, salt3, output_dir, valid_pixels):
    """
    Compute LSQR system adjustments for each excluded image and save contributions.
    """
    dr3_file = zarr.open(dr3, mode='r')
    dr3_file_shape = zarr.open(dr3, mode='r').shape
    sazim3_file = zarr.open(sazim3, mode='r')
    salt3_file = zarr.open(salt3, mode='r')
    alb_file = zarr.open(alb, mode='r')

    for excluded_image in tqdm(excluded_images, desc="Computing adjustments"):
        image_id = extraction_images[excluded_image]
        file_path = os.path.join(output_dir, f"{image_id}_contributions.npz")
        if os.path.exists(file_path):
            print(f"{image_id}_contributions.npz exists. Skipping.")
            continue
        alb_array = alb_file[:]
        dr3_slice = dr3_file[excluded_image, :, :] / alb_array
        sazim3_slice = sazim3_file[excluded_image, :, :]
        salt3_slice = salt3_file[excluded_image, :, :]
        compute_image_contribution_to_A_b(dr3_slice, sazim3_slice, salt3_slice, valid_pixels,
                                          output_dir=output_dir, image_id=image_id)
    del sazim3_file, salt3_file, alb_file, dr3_file
    gc.collect()
    return dr3_file_shape


def exclude_images_compute_normals(excluded_images, extraction_images, pdir, A_path, b_path,
                                   alb, dr3, sazim3, salt3, valid_pixels, reference_grid,
                                   Nx_priori, Ny_priori,
                                   output_dir, idx=None, batch_size=2):
    """
    Exclude images from the LSQR system, update A and b accordingly,
    and solve for new normals.
    """
    A_adjusted_path = os.path.join(output_dir, "A_adjusted.npz")
    b_adjusted_path = os.path.join(output_dir, "b_adjusted.npy")

    excluded_from_bin = os.path.join(output_dir, "list.json")
    excluded_list = [extraction_images[x] for x in excluded_images]
    if os.path.exists(excluded_from_bin):
        with open(excluded_from_bin, "r") as f:
            saved_list = json.load(f)
        if saved_list != excluded_list:
            print("The excluded image list has changed. Exiting.")
            exit()
    else:
        with open(excluded_from_bin, "w") as f:
            json.dump(excluded_list, f)

    if os.path.exists(A_adjusted_path) and os.path.exists(b_adjusted_path):
        print("- Using adjusted A and b from disk.")
        dr3_file_shape = zarr.open(dr3, mode='r').shape
    else:
        dr3_file_shape = compute_adjustment_for_image(excluded_images, extraction_images,
                                                      alb, dr3, sazim3, salt3,
                                                      output_dir, valid_pixels)
        A_adjusted, b_adjusted = load_transform_exclude_in_batches(
            output_dir, excluded_images, extraction_images, valid_pixels,
            A_path, b_path, batch_size
        )
        if idx is not None:
            save_npz(A_adjusted_path, A_adjusted)
            np.save(b_adjusted_path, b_adjusted)
        del A_adjusted, b_adjusted
        print("- LSQR system updated for excluded images.")

    Nx, Ny, Nz = solve_normals_with_checkpoint(
        A_adjusted_path, b_adjusted_path, valid_pixels, reference_grid,
        dr3_shape=zarr.open(os.path.join(alb.replace("albedo_array", "brightness_stack")), mode='r').shape[1:],
        Nx_priori=Nx_priori, Ny_priori=Ny_priori,
        padding=1, output_dir=output_dir, pdir=pdir
    )[:3]
    return Nx, Ny, Nz


def generate_bins(extraction_images, percentage=10, random_seed=42):
    """
    Generate bins (lists of indices) from the full image list, with each bin containing a percentage of the images.
    """
    num_images = len(extraction_images)
    indices = list(range(num_images))
    random.seed(random_seed)
    random.shuffle(indices)
    bin_size = max(1, int(num_images * (percentage / 100)))
    bins = [indices[i:i + bin_size] for i in range(0, num_images, bin_size)]
    return bins
