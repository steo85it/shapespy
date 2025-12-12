# tools/image_processing.py
import os

import xarray as xr
import numpy as np
#from line_profiler_pycharm import profile
from tqdm import tqdm
from matplotlib import pyplot as plt
import zarr

from tools.photometry.helpers import (simulate_hillshade, normalize_hillshade)
from tools.normals import compute_cartesian_normals
from tools.sun_angles import calculate_sun_angles

# @profile
def load_image_and_reproject(pdir, image_id, reference_grid_path):
    """Load an image, reproject to the reference grid, and return the data array."""
    image_path = os.path.join(pdir, f"{image_id}_map.tif")
    if not os.path.exists(image_path):
        print(f"Image {image_path} not found.")
        return None

    # start = time.time()
    # img_da_reprojected = xr.open_dataarray(image_path).squeeze().rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
    # print("reproj", time.time()-start)
    # start = time.time()

    # open reference grid
    reference_grid = xr.open_dataarray(reference_grid_path).squeeze()

    # Load the image
    img_da = xr.open_dataarray(image_path).squeeze()

    # Ensure CRS matches
    assert img_da.rio.crs == reference_grid.rio.crs, "CRS mismatch between image and reference grid."

    # Align to the reference grid
    img_da_cropped = img_da.reindex_like(reference_grid, method="nearest", fill_value=np.nan)

    # print("crop", time.time()-start)
    #
    # print(img_da_reprojected)
    # print(img_da_cropped)

    return img_da_cropped

# @profile
def process_single_image(args):
    """
    Process a single image and save the results directly to Zarr.
    """

    # start = time.time()
    image_id, idx, pdir, selection_df, Nx_true, Ny_true, Nz_true, reference_grid, zarr_group = args
    # img_da = load_image_and_reproject(pdir, image_id, reference_grid)

    image_path = os.path.join(pdir, f"{image_id}_map.tif")
    if not os.path.exists(image_path):
        print(f"Image {image_path} not found.")
        return None

    # Retrieve Sun angles and populate arrays
    image_info = selection_df[selection_df['img_name'] == image_id]
    if image_info.empty:
        print(f"No Sun angle info found for {image_id}. Skipping...")
        return idx

    sun_elevation, sun_azimuth = calculate_sun_angles(image_info.iloc[0], reference_grid)
    print(np.mean(sun_elevation), np.mean(sun_azimuth))

    # Generate simulated hillshade for this image’s Sun angles
    os.makedirs(os.path.join(pdir, 'hs_ll'), exist_ok=True)
    hillshade_out = os.path.join(pdir, 'hs_ll', f"{image_id}_hs.tif")
    _, actual_brightness, brightness_ratio = normalize_hillshade(
        simulate_hillshade(Nx_true, Ny_true, Nz_true, reference_grid, sun_azimuth, sun_elevation,
                           # photometric_model=photometric_model_boyd
                           #  photometric_model=photometric_model_lunar_lambertian
                            ),
                        measured_in_path=image_path, hillshade_out=hillshade_out, meas_robust_out=None, clip=False)

    print("updating exp", image_id, brightness_ratio) #, exposures[image_id], brightness_ratio/exposures[image_id])
    # brightness_ratio = exposures[image_id]

    if actual_brightness is None:
        print(f"# Got actual brightness = {actual_brightness}. Skip.")
        return None

    # print(actual_brightness)
    # normalized_path = os.path.join(pdir, f"{image_id}_normal.tif")
    # (actual_brightness / brightness_ratio).rio.to_raster(normalized_path)
    # print(f"- Saving normalized brightness to {normalized_path}.")

    actual_brightness = actual_brightness.values
    # remove shadowed pixels
    # actual_brightness = np.clip(actual_brightness, a_min=0, a_max=None)
    # actual_brightness = np.where(actual_brightness > 0.,#001,
    # # actual_brightness = np.where(actual_brightness > 10,
    #                              actual_brightness, np.nan)
    # apply normalization
    normalized_brightness = actual_brightness * brightness_ratio  # Apply offset normalization

    # # a small check that we are updating the right image
    fig, axes = plt.subplots(2, 2, sharey=True, sharex=True)
    # Define a colormap and normalization (optional, to standardize color scales)
    rob_min_aphs, rob_max_aphs = np.nanpercentile(actual_brightness, [2, 98])
    rob_min_enhs, rob_max_enhs = np.nanpercentile(_.values, [2, 98])
    vmin = min(rob_min_aphs, rob_min_enhs)
    vmax = max(rob_max_aphs, rob_max_enhs)

    # vmin = min(
    #     # np.nanmin(normalized_brightness),
    #     np.nanmin(actual_brightness),
    #     np.nanmin(_.values),
    #     # np.nanmin(zarr_group["brightness_stack"][idx, :, :]),
    # )
    # vmax = max(
    #     # np.nanmax(normalized_brightness),
    #     np.nanmax(actual_brightness),
    #     np.nanmax(_.values),
    #     # np.nanmax(zarr_group["brightness_stack"][idx, :, :]),
    # )

    im = axes[0][0].imshow(normalized_brightness, vmin=vmin, vmax=vmax, cmap="viridis")
    axes[0][0].set_title("Normalized Brightness")
    fig.colorbar(im, ax=axes[0][0], orientation="vertical")

    im = axes[1][0].imshow(_.values, vmin=vmin, vmax=vmax, cmap="viridis")
    axes[1][0].set_title("Simulated Hillshade")
    fig.colorbar(im, ax=axes[1][0], orientation="vertical")

    # im = axes[1][1].imshow(zarr_group["brightness_stack"][idx, :, :], vmin=vmin, vmax=vmax, cmap="viridis")
    brightness_ratio_arr = normalized_brightness - _.values # _.values/brightness_ratio/actual_brightness
    robust_min, robust_max = np.nanpercentile(brightness_ratio_arr, [2, 98])
    im = axes[1][1].imshow(brightness_ratio_arr, vmin=robust_min, vmax=robust_max, cmap="viridis")
    axes[1][1].set_title("Brightness Stack")
    fig.colorbar(im, ax=axes[1][1], orientation="vertical")

    vmin, vmax = np.nanpercentile(actual_brightness, [2, 98])
    im = axes[0][1].imshow(actual_brightness, vmin=vmin, vmax=vmax, cmap="viridis")
    axes[0][1].set_title("Actual Brightness")
    fig.colorbar(im, ax=axes[0][1], orientation="vertical")

    plt.suptitle(f"{image_id}, {brightness_ratio}")
    plt.tight_layout()
    plt.show()
    # exit()

    del(Nx_true, Ny_true, Nz_true, _)

    if False and (brightness_ratio > 0.54) | (brightness_ratio < 0.04):  # Moon (adjust thresholds as needed)
    # if (brightness_ratio > 1.7) | (brightness_ratio < 0.01):  # Moon PSRs (adjust thresholds as needed)
    # if (brightness_ratio > 10.) | (brightness_ratio < 0.):  # Moon (adjust thresholds as needed)
        print(f"- {image_id} has brightness ratio = {brightness_ratio}. Skip.")
        zarr_group["brightness_stack"][idx, :, :] = np.nan
        zarr_group["sazim3"][idx, :, :] = np.nan
        zarr_group["salt3"][idx, :, :] = np.nan
        del(actual_brightness, normalized_brightness)

        return None
    else:
        # Populate Zarr arrays directly
        zarr_group["brightness_stack"][idx, :, :] = actual_brightness
        zarr_group["sazim3"][idx, :, :] = sun_azimuth
        zarr_group["salt3"][idx, :, :] = sun_elevation
        # print("3", time.time()-start)
        # start = time.time()
        del(actual_brightness,normalized_brightness)

        return idx

def update_brightness_stack_zarr(
        excluded_img_id, excluded_idx, pdir, selection_df, albedo,
        Nx_true_path, Ny_true_path, Nz_true_path,
        reference_grid, zarr_group
        ):

    reference_grid.rio.to_raster(f"{pdir}tmp_reference_grid.tif")
    grid = {"x": reference_grid["x"], "y": reference_grid["y"], "crs": reference_grid.rio.crs}
    # print(reference_grid['x'])
    # print(reference_grid['y'])
    # print("Resolution:", reference_grid.rio.resolution())
    # print("Transform:", reference_grid.rio.transform())
    # print("CRS:", reference_grid.rio.crs)
    del(reference_grid)

    # open a priori normals (try here, else put inside each p_umap call)
    Nx_ext = os.path.splitext(Nx_true_path)[1]
    print(f"loading {Nx_ext} normals")
    if Nx_ext == '.npy':
        Nx_true = np.load(Nx_true_path)
        Ny_true = np.load(Ny_true_path)
        Nz_true = np.load(Nz_true_path)
    elif Nx_ext == '.tif':
        Nx_true = xr.open_dataarray(Nx_true_path).squeeze()
        Nx_true = Nx_true.values
        Ny_true = xr.open_dataarray(Ny_true_path).squeeze().values
        Nz_true = xr.open_dataarray(Nz_true_path).squeeze().values
    else:
        print(f"** Unknown extension in simulate_hillshade: {Nx_ext}. Exit.")
        exit()

    # Process images in parallel (parall this now might fail with new resampling)
    # res = t_map(
    #     process_single_image,
    #     [(image_id, idx, pdir, selection_df,
    #               Nx_true, Ny_true, Nz_true,
    #               grid, zarr_group)
    #      for idx, image_id in zip(excluded_idx, excluded_img_id)],
    #     # num_cpus=8,
    #     desc="setting/updating brightnesses"
    # )
    res = []
    for idx, image_id in tqdm(zip(excluded_idx, excluded_img_id), total=len(excluded_idx), desc="setting/updating brightnesses"):
        _ = process_single_image((image_id, idx, pdir, selection_df,
                                  Nx_true, Ny_true, Nz_true,
                                  grid, zarr_group))
        res.append(_)
    del(Nx_true, Ny_true, Nz_true)

    # for r in tqdm(res, desc="updating sun angles"):
    #     img_idx, sun_angles = r
    #     if img_idx is not None:
    #         # Write Sun angles lazily to Zarr arrays
    #         zarr_group["sazim3"][img_idx, :, :] = sun_angles[0]  # Sun azimuth
    #         zarr_group["salt3"][img_idx, :, :] = sun_angles[1]  # Sun elevation

    return res

# @profile
def create_brightness_stack_zarr(
        images_ids, images_idx, pdir, selection_df, albedo,
        Nx_true_path, Ny_true_path, Nz_true_path,
        reference_grid, zarr_store_path, replace=False,
):
    """
    Generate brightness stack and Sun angle arrays lazily and store them in Zarr format.
    If the Zarr store already exists, it will be loaded and returned instead of recomputing.
    """
    if os.path.exists(zarr_store_path) and not replace:
        print(f"Zarr store {zarr_store_path} already exists. Loading...")
        return zarr.open(zarr_store_path, mode='rw')

    num_images = len(images_ids)
    nrows, ncols = reference_grid.shape
    albedo_array = np.full((nrows, ncols), albedo) if np.isscalar(albedo) else albedo

    # Initialize Zarr store
    chunks_size = 1024
    zarr_group = zarr.open(zarr_store_path, mode='w')
    zarr_group.create("brightness_stack", shape=(num_images, nrows, ncols), chunks=(1, chunks_size, chunks_size), dtype="float32")
    zarr_group.create("sazim3", shape=(num_images, nrows, ncols), chunks=(1, chunks_size, chunks_size), dtype="float32")
    zarr_group.create("salt3", shape=(num_images, nrows, ncols), chunks=(1, chunks_size, chunks_size), dtype="float32")

    # define, then fill (else all 0s)
    zarr_group.create("albedo_array", shape=(nrows, ncols), dtype="float32")
    zarr_group["albedo_array"][:, :] = albedo_array

    res = update_brightness_stack_zarr(
                                        images_ids, images_idx, pdir, selection_df, albedo,
                                        Nx_true_path, Ny_true_path, Nz_true_path,
                                        reference_grid, zarr_group
                                    )

    if len(res) == 0:
        print(f"No images processed. Exit.")
        exit()

    res = [x for x in res if x != None]
    print("ok brightness = ", len(res))

    return


def create_brightness_stack(selected_images, pdir, selection_df, albedo, Nx_true, Ny_true, Nz_true, reference_grid):
    """
    Generate brightness stack and Sun angle arrays for each selected image.
    """
    num_images = len(selected_images)
    nrows, ncols = reference_grid.shape
    albedo_array = np.full((nrows, ncols), albedo) if np.isscalar(albedo) else albedo

    brightness_stack = np.zeros((num_images, nrows, ncols), dtype="float32")
    sazim3 = np.zeros((num_images, nrows, ncols), dtype="float32")
    salt3 = np.zeros((num_images, nrows, ncols), dtype="float32")

    for idx, image_id in tqdm(enumerate(selected_images), total=num_images):

        img_da = load_image_and_reproject(pdir, image_id, reference_grid)
        if img_da is None:
            continue

        # Retrieve Sun angles and populate arrays
        image_info = selection_df[selection_df['img_name'] == image_id]
        if image_info.empty:
            print(f"No Sun angle info found for {image_id}. Skipping...")
            continue

        sun_elevation, sun_azimuth = calculate_sun_angles(image_info.iloc[0])

        # Generate simulated hillshade for this image’s Sun angles
        hillshade_simulated = simulate_hillshade(Nx_true, Ny_true, Nz_true, sun_azimuth, sun_elevation)

        # Calculate offset (e.g., ratio) between actual brightness and simulated hillshade
        actual_brightness = img_da.data
        actual_brightness = np.where(actual_brightness>0., actual_brightness, np.nan)
        robust_min = np.nanpercentile(actual_brightness, 2)
        robust_max = np.nanpercentile(actual_brightness, 98)
        clean_brightness = np.where((actual_brightness >= robust_min) &
                                        (actual_brightness <= robust_max),
                                        actual_brightness, np.nan)
        simulated_brightness = hillshade_simulated
        simulated_brightness = np.where(simulated_brightness>0., simulated_brightness, np.nan)
        robust_min = np.nanpercentile(simulated_brightness, 2)
        robust_max = np.nanpercentile(simulated_brightness, 98)
        clean_simulated = np.where((simulated_brightness >= robust_min) &
                                        (simulated_brightness <= robust_max),
                                        simulated_brightness, np.nan)
        brightness_ratio = np.nanmedian(clean_brightness/clean_simulated)
        normalized_brightness = actual_brightness / brightness_ratio  # Apply offset normalization
        # print(f"- {image_id}: {brightness_ratio}, "
        #       f"img_brightness: {np.nanmedian(clean_brightness)}+-{np.nanstd(clean_brightness)}, "
        #       f"hs_brightness: {np.nanmedian(clean_simulated)}+-{np.nanstd(clean_simulated)}")

        # if (brightness_ratio < 0.02) | (brightness_ratio > 0.08): # Mercury?
        if (brightness_ratio > 0.12) | (brightness_ratio < 0.08): # Moon
            print(f"- {image_id} has brightness ratio = {brightness_ratio}. Skip.")
            brightness_stack[idx, :, :] = np.nan  # actual_brightness #
            sazim3[idx, :, :] = np.nan
            salt3[idx, :, :] = np.nan
            continue

        # Populate brightness stack and Sun angle arrays with normalized values
        brightness_stack[idx, :, :] = normalized_brightness # actual_brightness #
        sazim3[idx, :, :] = sun_azimuth
        salt3[idx, :, :] = sun_elevation

    return brightness_stack, sazim3, salt3, albedo_array


def create_brightness_stack_with_save(
    extraction_images, output_dir, selection_df, albedo, Nx_true, Ny_true, Nz_true, reference_grid, zarr_store_path
):
    """
    Create brightness stack and Sun angle arrays, saving outputs to Zarr files.
    """

    # Define file paths for Zarr group
    brightness_stack_path = os.path.join(zarr_store_path, "brightness_stack")
    sazim3_path = os.path.join(zarr_store_path, "sazim3")
    salt3_path = os.path.join(zarr_store_path, "salt3")
    albedo_array_path = os.path.join(zarr_store_path, "albedo_array")

    # Check if Zarr store exists
    if os.path.exists(zarr_store_path) and all(
        os.path.exists(os.path.join(zarr_store_path, path)) for path in ["brightness_stack", "sazim3", "salt3", "albedo_array"]
    ):
        print("Loading precomputed brightness stack and Sun angle arrays.")
        brightness_stack = zarr.open(brightness_stack_path, mode="r")
        sazim3 = zarr.open(sazim3_path, mode="r")
        salt3 = zarr.open(salt3_path, mode="r")
        albedo_array = zarr.open(albedo_array_path, mode="r")
    else:
        print("Generating brightness stack and Sun angle arrays.")

        # Generate Zarr stack using lazy writing
        zarr_group = create_brightness_stack_zarr(
            extraction_images, zarr_store_path, selection_df, albedo=albedo,
            Nx_true=Nx_true, Ny_true=Ny_true, Nz_true=Nz_true, reference_grid=reference_grid
        )

        # Load the individual components for return
        brightness_stack = zarr_group["brightness_stack"]
        sazim3 = zarr_group["sazim3"]
        salt3 = zarr_group["salt3"]
        albedo_array = zarr_group["albedo_array"]

    return brightness_stack, sazim3, salt3, albedo_array


def create_brightness_stack_with_save2(
    extraction_images, output_dir, selection_df, albedo, Nx_true, Ny_true, Nz_true, reference_grid
):
    """
    Create brightness stack and Sun angle arrays, saving outputs to files.
    """
    # Define file paths for outputs
    brightness_stack_file = os.path.join(output_dir, "brightness_stack.zarr")
    sazim3_file = os.path.join(output_dir, "sazim3.zarr")
    salt3_file = os.path.join(output_dir, "salt3.zarr")
    albedo_array_file = os.path.join(output_dir, "albedo_array.zarr")

    # Check if files exist
    if all(os.path.exists(f) for f in [brightness_stack_file, sazim3_file, salt3_file, albedo_array_file]):
        print("Loading precomputed brightness stack and Sun angle arrays.")
        brightness_stack = zarr.open(brightness_stack_file, mode="r")
        sazim3 = zarr.open(sazim3_file, mode="r")
        salt3 = zarr.open(salt3_file, mode="r")
        albedo_array = zarr.open(albedo_array_file, mode="r")
    else:
        print("Generating brightness stack and Sun angle arrays.")
        brightness_stack, sazim3, salt3, albedo_array = create_brightness_stack(
            extraction_images, output_dir, selection_df, albedo=albedo,
            Nx_true=Nx_true, Ny_true=Ny_true, Nz_true=Nz_true,
            reference_grid=reference_grid
        )

        # rearrange dimensions
        brightness_stack = brightness_stack.transpose(1, 2, 0)
        sazim3 = sazim3.transpose(1, 2, 0)
        salt3 = salt3.transpose(1, 2, 0)
        albedo_array = albedo_array

        # Save outputs to a Zarr file
        arr_to_save = {brightness_stack_file:brightness_stack,
                       sazim3_file:sazim3,
                       salt3_file:salt3,
                       albedo_array_file:albedo_array}
        for fn, data in arr_to_save.items():
            z = zarr.open(fn, mode="w", shape=data.shape, dtype="float32")
            z[:] = data
        # np.save(brightness_stack_file, brightness_stack)
        # np.save(sazim3_file, sazim3)
        # np.save(salt3_file, salt3)
        # np.save(albedo_array_file, albedo_array)

    return brightness_stack, sazim3, salt3, albedo_array


def create_hillshade_stack(pdir, selected_images, selection_df, dem, albedo=0.5):
    """Generate hillshade stack and Sun angle arrays for selected images."""
    num_images = len(selected_images)
    nrows, ncols = dem.shape

    # Initialize stacks
    hillshade_stack = np.zeros((num_images, nrows, ncols), dtype="float32")
    sazim3 = np.zeros((num_images, nrows, ncols), dtype="float32")
    salt3 = np.zeros((num_images, nrows, ncols), dtype="float32")

    for idx, image_id in tqdm(enumerate(selected_images), total=num_images):
        # Load Sun angles and generate hillshade
        image_info = selection_df[selection_df['img_name'] == image_id]
        if image_info.empty:
            print(f"No Sun angle information found for {image_id}. Skipping...")
            continue

        sun_elevation, sun_azimuth = calculate_sun_angles(image_info.iloc[0])
        print("id, ele, azi", image_id, sun_elevation, sun_azimuth)
        Nx_true, Ny_true, Nz_true = compute_cartesian_normals(dem)

        # Generate hillshade for current image
        hillshade = simulate_hillshade(Nx_true, Ny_true, Nz_true, sun_azimuth, sun_elevation)
        hillshade_stack[idx, :, :] = hillshade
        sazim3[idx, :, :] = sun_azimuth
        salt3[idx, :, :] = sun_elevation

    return hillshade_stack, sazim3, salt3
