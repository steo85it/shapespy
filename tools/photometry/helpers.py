import pathlib

import numpy as np
from tools.general_util import clip_and_resample_with_jit_cubic, resample_with_jit_cubic
from tools.general_util import reassign_normals_with_coords, compute_sun_directions

def load_list(arg: str) -> list[str]:
    """Return a list from a single value, comma-list, or file path (one per line)."""
    if arg is None:
        return []
    p = pathlib.Path(arg)
    if p.is_file():
        # read non-empty, non-comment lines
        with p.open() as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    # comma-separated list or single token
    return [s for s in (x.strip() for x in arg.split(",")) if s]

def evaluate_hillshade_accuracy(Nx_true, Ny_true, Nz_true, Nx_est, Ny_est, Nz_est, sun_azimuth, sun_altitude):
    """
    Evaluate the accuracy of the estimated normals by comparing hillshades.

    Parameters:
    - Nx_true, Ny_true, Nz_true: Original (true) normal components.
    - Nx_est, Ny_est, Nz_est: Estimated normal components.
    - sun_azimuth: Azimuth of the sun (degrees).
    - sun_altitude: Elevation of the sun (degrees).

    Returns:
    - hillshade_diff: The absolute difference between true and estimated hillshades.
    """
    # Generate hillshades using true and estimated normals
    hillshade_true = simulate_hillshade(Nx_true, Ny_true, Nz_true, sun_azimuth, sun_altitude)
    hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, sun_azimuth, sun_altitude)

    # Calculate the absolute difference between the two hillshades
    hillshade_diff = np.abs(hillshade_true - hillshade_est)

    # # Plot the true, estimated, and difference hillshades
    # fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    # fig.suptitle(f"Evaluation of Hillshade Accuracy (Azimuth: {sun_azimuth}, Altitude: {sun_altitude})")
    #
    # axes[0].imshow(hillshade_true, cmap="gray", origin="lower")
    # axes[0].set_title("Hillshade with True Normals")
    #
    # axes[1].imshow(hillshade_est, cmap="gray", origin="lower")
    # axes[1].set_title("Hillshade with Estimated Normals")
    #
    # im = axes[2].imshow(hillshade_diff, cmap="coolwarm", origin="lower")
    # axes[2].set_title("Difference (True - Estimated)")
    # fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    #
    # plt.show()

    # Return the hillshade difference for further analysis
    return hillshade_diff

def simulate_hillshade(Nx, Ny, Nz, grid, sun_azimuth, sun_elevation, alb=1., reflectance_scale=1.,
                       photometric_model=None, **kwargs):
    """
    Create synthetic hillshade (simulated brightness) from surface normals and sun position.

    Parameters:
      Nx, Ny, Nz : 2D arrays
          Surface normal components (assumed normalized).
      grid : xarray.DataArray or similar
          Contains the geospatial coordinate information (used by reassign_normals_with_coords).
      sun_azimuth : float
          Sun azimuth in degrees.
      sun_elevation : float
          Sun elevation (altitude) in degrees.
      alb : float, optional
          Albedo factor to scale brightness.
      reflectance_scale : float, optional
          Additional multiplicative factor.
      photometric_model : callable, optional
          A function that takes (Nx, Ny, Nz, sun_azimuth, sun_elevation, **kwargs) and returns
          a simulated brightness array. If None, a default cosine model is used.
      **kwargs :
          Extra keyword arguments to pass to photometric_model.

    Returns:
      hillshade : 2D numpy array (float32)
          The simulated brightness (hillshade), with geospatial coordinates reassigned.

    Notes:
      - The default model is a simple dot product between the sun direction and the surface normals.
      - To use a different model (e.g., Boyd's model), supply a callable in photometric_model.
    """
    # Convert sun position to directional components.
    sun_altitude_rad = np.radians(sun_elevation)
    sun_azimuth_rad = np.radians(sun_azimuth)
    sx = np.cos(sun_azimuth_rad) * np.cos(sun_altitude_rad)
    sy = np.sin(sun_azimuth_rad) * np.cos(sun_altitude_rad)
    sz = np.sin(sun_altitude_rad)

    # If no photometric model is provided, use the simple cosine model:
    if photometric_model is None:
        # Compute hillshade as the dot product.
        hillshade = sx * Nx + sy * Ny + sz * Nz
    else:
        # Use the supplied photometric model.
        hillshade = photometric_model(Nx, Ny, Nz, sx, sy, sz, **kwargs)



    # Clip to [0, 1].
    hillshade = np.clip(hillshade, 0, 1)

    # Apply albedo and reflectance scale.
    hillshade = hillshade * alb * reflectance_scale

    # Reassign geospatial coordinates from grid.
    hillshade = reassign_normals_with_coords(hillshade, grid, Nx_name='hillshade')

    return hillshade.astype("float32")


def photometric_model_lunar_lambertian(Nx, Ny, Nz, sx, sy, sz,
                                       alb=1., reflectance_scale=1.,
                                       A_N=1.0, A=-0.019, B=0.242e-3, C=-1.46e-6,
                                       emission_angle=None, phase_angle=None, incidence_angle=None):
    """
    Evaluate the lunar-Lambertian photometric model.

    The model is defined as:
      r_LL(i,e,α) = A_N * [ Λ(α) * 2 * cos(i) / (cos(i) + cos(e)) + (1 - Λ(α)) * cos(i) ]
    where:
      Λ(α) = 1.0 + A*α + B*α^2 + C*α^3

    For a default observer at zenith:
      - Emission angle is computed as e = arccos(Nz).
      - Incidence angle is computed as i = arccos( sun_vector · normal ).
      - By default, phase angle is set equal to the incidence angle.

    Parameters:
      Nx, Ny, Nz : 2D numpy arrays
          Surface normal components (unit-normalized).
      sun_azimuth, sun_elevation : float
          Sun angles in degrees.
      alb : float, optional
          Normalization factor (albedo); default is 1.
      reflectance_scale : float, optional
          Additional multiplicative factor; default is 1.
      A_N : float, optional
          Normalization constant for the photometric model; default is 1.
      A, B, C : floats, optional
          Coefficients for the phase function Λ(α); defaults are A=-0.019, B=0.242e-3, C=-1.46e-6.
      emission_angle : float, optional
          Emission angle in degrees. If None, computed as arccos(Nz) (zenith observer).
      phase_angle : float, optional
          Phase angle in degrees. If None, set equal to the incidence angle.

    Returns:
      rLL : 2D numpy array
          The simulated reflectance using the lunar-Lambertian model.
    """

    print("- Using Lunar-Lambertian")
    # print(sx.shape, sy.shape, sz.shape)
    # print(Nx.shape, Ny.shape, Nz.shape)

    # Compute incidence angle (i) as arccos of dot product between sun vector and surface normal.
    if incidence_angle is None:
        dot_prod = sx * Nx + sy * Ny + sz * Nz
        cos_i = np.clip(dot_prod, -1, 1)
    else:
        # incidence_angle = np.arccos(cos_i)  # in radians
        cos_i = np.cos(np.radians(incidence_angle))


    # For a zenith observer, set emission angle e = arccos(Nz) if not provided.
    if emission_angle is None:
        cos_e = np.clip(Nz, -1, 1)  # in radians
    else:
        cos_e = np.cos(np.radians(emission_angle))
        cos_e = np.clip(cos_e, -1, 1)


    # Set phase angle; by default, assume it equals the incidence angle.
    if phase_angle is None:
        # Use default phase angle: for a zenith observer, phase angle is the angle between the sun vector and [0,0,1].
        phase_angle = np.arccos(np.clip(sz, -1, 1))
    else:
        phase_angle = np.radians(phase_angle)

    # e_deg = np.rad2deg(np.arccos(cos_e))
    # g_deg = np.rad2deg(phase_angle)
    # print(np.min(e_deg), np.max(e_deg), np.mean(e_deg))
    # print(np.min(g_deg), np.max(g_deg), np.mean(g_deg))
    # exit()

    # For the Λ polynomial, assume alpha is in degrees.
    alpha_deg = np.degrees(phase_angle)
    Lambda = 1.0 + A * alpha_deg + B * (alpha_deg ** 2) + C * (alpha_deg ** 3)

    # Compute cosines of the angles.
    # cos_i = np.cos(incidence_angle)
    # cos_e = np.cos(emission_angle)
    # print(cos_i, cos_e, alpha_deg, Lambda)

    # Compute the lunar-Lambertian reflectance.
    rLL = A_N * (Lambda * 2 * cos_i / (cos_i + cos_e) + (1 - Lambda) * cos_i)

    # Apply albedo and reflectance scale.
    # rLL *= alb * reflectance_scale
    return rLL


def photometric_model_lunar_lambertian_deriv(Nx, Ny, Nz, sx, sy, sz,
                                             # alb=1., reflectance_scale=1.,
                                             A_N=1.0, A=-0.019, B=0.242e-3, C=-1.46e-6,
                                             emission_angle=None, phase_angle=None):
    """
    Compute the partial derivatives of the lunar-Lambertian photometric model
    with respect to N_x and N_y.

    The lunar-Lambertian model is defined as:
      r_LL(i,e,α) = A_N * [ Λ(α) * (2 * cos(i))/(cos(i)+cos(e)) + (1 - Λ(α)) * cos(i) ],
    where:
      Λ(α) = 1.0 + A * α + B * α^2 + C * α^3,
    with α in degrees.

    For a default observer at zenith:
      - The emission angle is computed as e = arccos(Nz),
      - The incidence angle is computed as i = arccos(s_x*N_x + s_y*N_y + s_z*N_z),
      - And if phase_angle is not provided, it is set equal to the incidence angle.

    Let:
      u = cos(i) = s_x N_x + s_y N_y + s_z N_z, and
      v = cos(e).
    Then the model is:
      r_LL = A_N [ Λ * (2u/(u+v)) + (1-Λ)*u ].
    Its derivative with respect to u is:
      ∂r_LL/∂u = A_N [ Λ * (2v/(u+v)^2) + (1-Λ) ].

    Since u = s_x*N_x + s_y*N_y + s_z*N_z, we have:
      ∂u/∂N_x = s_x   and   ∂u/∂N_y = s_y.
    Thus, by the chain rule:
      ∂r_LL/∂N_x = A_N [ Λ * (2v/(u+v)^2) + (1-Λ) ] s_x,
      ∂r_LL/∂N_y = A_N [ Λ * (2v/(u+v)^2) + (1-Λ) ] s_y.

    Parameters:
      Nx, Ny, Nz : 2D numpy arrays
          Surface normal components (unit-normalized).
      sun_azimuth, sun_elevation : float
          Sun angles in degrees.
      alb, reflectance_scale, A_N, A, B, C, emission_angle, phase_angle:
          Same as in the photometric model.

    Returns:
      dF_dNx, dF_dNy : 2D numpy arrays
          The partial derivatives ∂r_LL/∂N_x and ∂r_LL/∂N_y.
    """

    # Compute u = cos(i) as the dot product of sun vector and normal.
    u = sx * Nx + sy * Ny + sz * Nz
    u = np.clip(u, -1, 1)

    # Determine v = cos(e). For a zenith observer, if emission_angle is None:
    if emission_angle is None:
        # Then emission angle = arccos(Nz) so that v = cos(arccos(Nz)) = Nz.
        v = np.clip(Nz, -1, 1)
    else:
        v = np.cos(np.radians(emission_angle))

    # Set phase_angle. If not provided, assume phase_angle equals the incidence angle.
    if phase_angle is None:
        # For a zenith observer, you might assume phase_angle = arccos(sz) or use the computed incidence.
        # Here we simply use the sun vector's vertical component.
        phase_angle_rad = np.arccos(np.clip(sz, -1, 1))
    else:
        phase_angle_rad = np.radians(phase_angle)

    # For the Λ polynomial, assume phase angle in degrees.
    alpha_deg = np.degrees(phase_angle_rad)
    Lambda = 1.0 + A * alpha_deg + B * (alpha_deg ** 2) + C * (alpha_deg ** 3)

    # Compute the derivative of r_LL with respect to u:
    # ∂r_LL/∂u = A_N [ Λ * (2v/(u+v)^2) + (1-Λ) ]
    dF_du = A_N * (Lambda * (2 * v / (u + v) ** 2) + (1 - Lambda))

    # Chain rule: ∂r_LL/∂N_x = dF_du * ∂u/∂N_x and similarly for N_y.
    dF_dNx = dF_du * sx
    dF_dNy = dF_du * sy

    return dF_dNx, dF_dNy


# Example photometric model: Boyd's model.
def photometric_model_boyd(Nx, Ny, Nz, sun_azimuth, sun_elevation,
                           emission_angle=None, phase_angle=None, constants=None):
    """
    Compute simulated brightness using Boyd's photometric model.

    Boyd's model (Boyd et al., 2017) is parameterized as:

        I = exp(A0 + A1 * phs + A2 * cos_emission + A3 * cos_incidence) / normalization

    where:
      - cos_emission = cos(emission_angle)
      - cos_incidence = cos(incidence_angle), with incidence_angle = arccos(dot(normal, sun_vector))
      - phs = phase_angle in degrees.
      - normalization = exp(A0 + A1*0 + A2*cos_emission + A3*cos_emission)

    Parameters:
      Nx, Ny, Nz : 2D arrays
          Surface normal components (normalized).
      sun_azimuth, sun_elevation : floats
          Sun angles in degrees.
      emission_angle : float, optional
          Emission angle in degrees (angle between normal and observer). If None, assumed 0.
      phase_angle : float, optional
          Phase angle in radians. If None, assumed equal to incidence_angle.
      constants : list or array, optional
          List of 4 constants [A0, A1, A2, A3]. Default is [-2.649, -0.013, -0.274, 0.965].

    Returns:
      I : 2D numpy array
          Simulated brightness using Boyd's model.
    """
    print("- Using Boyd")

    # Default constants if none provided.
    if constants is None:
        constants = np.array([-2.649, -0.013, -0.274, 0.965])
    A0, A1, A2, A3 = constants

    # Convert sun angles to radians.
    sun_alt_rad = np.radians(sun_elevation)
    sun_az_rad = np.radians(sun_azimuth)

    # Compute sun directional components.
    sx = np.cos(sun_az_rad) * np.cos(sun_alt_rad)
    sy = np.sin(sun_az_rad) * np.cos(sun_alt_rad)
    sz = np.sin(sun_alt_rad)
    # Sun vector:
    # sun_vec = np.stack((sx, sy, sz), axis=0)  # shape (3,)

    # For each pixel, compute incidence angle as arccos(dot(normal, sun_vector))
    # Assuming the normals are already normalized.
    # Compute dot product pixelwise:
    cos_incidence = sx * Nx + sy * Ny + sz * Nz
    cos_incidence = np.clip(cos_incidence, -1, 1)

    # Set emission_angle; if not provided, assume observer is at nadir => 0 deg.
    if emission_angle is None:
        # For a zenith observer, compute emission angle from the surface normal:
        emission_angle_rad = np.arccos(np.clip(Nz, -1, 1))
        cos_emission = np.cos(emission_angle_rad)
    else:
        cos_emission = np.cos(np.radians(emission_angle))

    # Set phase_angle; if not provided, assume phase_angle equals incidence_angle.
    if phase_angle is None:
        # Use default phase angle: for a zenith observer, phase angle is the angle between the sun vector and [0,0,1].
        phase_angle = np.arccos(np.clip(sz, -1, 1))
    # Convert phase_angle to degrees.
    phs = np.degrees(phase_angle)

    # Compute normalization factor using a reference condition.
    # Here, we assume phase_angle=0 and emission_angle as set.
    normalization = np.exp(A0 + A1 * 0 + A2 * cos_emission + A3 * cos_emission)

    # Evaluate photometry.
    I = np.exp(A0 + A1 * phs + A2 * cos_emission + A3 * cos_incidence) / normalization
    return I


# # --- Helper: reassign_normals_with_coords ---
# def reassign_normals_with_coords(N_array, reference_grid, Nx_name):
#     """
#     Given an array of values (e.g. hillshade), reassign it the coordinates from reference_grid.
#     Assumes reference_grid is an xarray DataArray with coordinates 'x' and 'y'.
#     """
#     import xarray as xr
#     da = xr.DataArray(N_array, coords=[reference_grid.y, reference_grid.x], dims=["y", "x"], name=Nx_name)
#     try:
#         da = da.rio.write_crs(reference_grid.rio.crs)
#     except Exception:
#         da = da.rio.write_crs(reference_grid["crs"])
#     return da


# Function to create synthetic hillshades based on normals and sun position
# def simulate_hillshade(Nx, Ny, Nz, grid, sun_azimuth, sun_elevation, alb=1., reflectance_scale=1.):
#
#     # Convert sun position to directional components
#     sun_altitude_rad = np.radians(sun_elevation)
#     sun_azimuth_rad = np.radians(sun_azimuth)
#     sx = np.cos(sun_azimuth_rad) * np.cos(sun_altitude_rad)
#     sy = np.sin(sun_azimuth_rad) * np.cos(sun_altitude_rad)
#     sz = np.sin(sun_altitude_rad)
#
#     # Hillshade calculation as dot product of sun direction and surface normals
#     hillshade = (sx * Nx + sy * Ny + sz * Nz)
#     del(Nx, Ny, Nz)
#
#     hillshade = np.clip(hillshade, 0, 1)  # Ensure values are in range [0, 1]
#
#     # Apply albedo normalization
#     if alb is not None:
#         hillshade *= alb
#
#     # Adjust for realistic brightness range and reflectance scale
#     hillshade = hillshade * reflectance_scale
#     hillshade = reassign_normals_with_coords(hillshade, grid, Nx_name='hillshade')
#
#     return hillshade.astype("float32")

def normalize_hillshade(hillshade_est, measured_in_path, hillshade_out, meas_robust_out, image_id='', clip=True):

    measured_in = xr.open_dataarray(measured_in_path).squeeze().astype("float32")
    measured_in.plot(robust=True)
    plt.show()

    if clip:
        measured_in, hillshade_est = clip_and_resample_with_jit_cubic(measured_in, hillshade_est)
    else:
        measured_in = resample_with_jit_cubic(measured_in, hillshade_est)

    # measured_in = measured_in.squeeze().rio.reproject_match(hillshade_est, resampling=Resampling.cubic_spline)
    # hillshade_est = hillshade_est.squeeze().rio.reproject_match(measured_in, resampling=Resampling.cubic_spline)

    # Subsample robust min/max calculation
    subsampling = 1
    # Calculate offset (e.g., ratio) between actual brightness and simulated hillshade
    actual_brightness = measured_in.data[::subsampling, ::subsampling]
    num_non_nan = np.count_nonzero(~np.isnan(actual_brightness))
    num_gt_X = np.count_nonzero(actual_brightness > 0.002)
    print(num_gt_X/num_non_nan*100., num_non_nan)
    actual_brightness = np.where(actual_brightness >= 0.002,
                                 actual_brightness, np.nan)
    num_non_nan = np.count_nonzero(~np.isnan(actual_brightness))
    # actual_brightness = np.clip(actual_brightness, a_min=0, a_max=None)
    robust_min, robust_max = np.nanpercentile(actual_brightness, [2, 98])
    print(robust_min, robust_max, num_non_nan)
    # actual_brightness = np.clip(actual_brightness, a_min=robust_min, a_max=robust_max)
    # actual_brightness = np.where((actual_brightness >= robust_min) &
    #                             (actual_brightness <= robust_max),
    #                             actual_brightness, np.nan)

    simulated_brightness = hillshade_est.data[::subsampling, ::subsampling]
    num_non_nan = np.count_nonzero(~np.isnan(simulated_brightness))
    num_gt_X = np.count_nonzero(simulated_brightness > 0.002)
    print(num_gt_X/num_non_nan*100., num_non_nan)
    simulated_brightness = np.where(simulated_brightness >= 0.002,
                                    simulated_brightness, np.nan)
    simulated_brightness = np.where(actual_brightness >= 0.002,
                                    simulated_brightness, np.nan)
    num_non_nan = np.count_nonzero(~np.isnan(actual_brightness))
    # simulated_brightness = np.clip(simulated_brightness, a_min=0, a_max=None)
    robust_min_hs, robust_max_hs = np.nanpercentile(simulated_brightness, [2, 98])
    print(robust_min_hs, robust_max_hs, num_non_nan)
    # simulated_brightness = np.clip(simulated_brightness, a_min=robust_min_hs, a_max=robust_max_hs)
    # simulated_brightness = np.where((simulated_brightness >= robust_min) &
    #                            (simulated_brightness <= robust_max),
    #                            simulated_brightness, np.nan)

    fig, axes = plt.subplots(1, 2, sharey=True)
    axes[0].imshow(simulated_brightness)
    im = axes[0].imshow(simulated_brightness, cmap="Greys_r")
    axes[0].set_title("Simulated Hillshade")
    fig.colorbar(im, ax=axes[0], orientation="vertical")
    im = axes[1].imshow(actual_brightness, cmap="Greys_r")
    axes[1].set_title("Actual Brightness")
    fig.colorbar(im, ax=axes[1], orientation="vertical")
    plt.show()
    # exit()

    # if np.nanmedian(simulated_brightness) == 0.:
    #     print(f"- Issue with {image_id}: sim brightness is {np.nanmedian(simulated_brightness)}. Skip.")
    #     return None, None, None

    # brightness_ratio = actual_brightness / simulated_brightness
    # robust_min, robust_max = np.nanpercentile(brightness_ratio, [2, 98])
    # print(robust_min, robust_max)
    #
    # fig = plt.figure()
    # im = plt.imshow(brightness_ratio, vmin=robust_min, vmax=robust_max)
    # fig.colorbar(im, orientation="vertical")
    # plt.show()
    # # exit()
    #
    # brightness_ratio = np.nanmedian(brightness_ratio)
    brightness_ratio = np.nanmean(simulated_brightness)/np.nanmean(actual_brightness)
    # brightness_ratio = robust_max / robust_max_hs

    # hillshade_est = hillshade_est * brightness_ratio  # Apply offset normalization
    print(f"- {image_id}: {brightness_ratio}, "
          f"img_brightness: {np.nanmean(actual_brightness)}+-{np.nanstd(actual_brightness)}, "
          f"hs_brightness: {np.nanmean(simulated_brightness)}+-{np.nanstd(simulated_brightness)}")

    if not brightness_ratio > 0.:
        print(f"- Issue with {image_id}: brightness ratio is {brightness_ratio}. Skip.")
        return None, None, None

    hillshade_est.astype("float32").rio.to_raster(hillshade_out, compress="LZW")
    if meas_robust_out is not None:
        measured_in.astype("float32").rio.to_raster(meas_robust_out, compress="LZW")
        del(measured_in, hillshade_est)
        return hillshade_out, meas_robust_out, brightness_ratio
    else:
        return hillshade_est, measured_in, brightness_ratio


# --- Example Usage ---
if __name__ == '__main__':
    # For demonstration, simulate some surface normals.
    # Here we create a synthetic "slope" (e.g. a simple gradient) for demonstration.
    y, x = np.mgrid[0:500, 0:500]
    # Create normals for a surface that slopes upward in x.
    Nx = np.zeros_like(x, dtype=float)
    Ny = np.zeros_like(x, dtype=float)
    Nz = np.ones_like(x, dtype=float)  # flat surface normal (for simplicity)

    # Define a dummy grid as an xarray DataArray with coordinates and CRS.
    import xarray as xr

    coords = {'x': np.linspace(100, 200, 500), 'y': np.linspace(300, 400, 500)}
    grid = xr.DataArray(np.zeros((500, 500)), coords=coords, dims=["y", "x"])
    grid.rio.write_crs("EPSG:4326", inplace=True)

    # Define sun geometry.
    sun_azimuth = 135  # degrees
    sun_elevation = 45  # degrees

    # Use the default cosine model.
    hillshade_cos = simulate_hillshade(Nx, Ny, Nz, grid, sun_azimuth, sun_elevation, alb=1, reflectance_scale=1)

    # Now simulate using Boyd's model:
    hillshade_boyd = simulate_hillshade(Nx, Ny, Nz, grid, sun_azimuth, sun_elevation, alb=1, reflectance_scale=1,
                                        photometric_model=photometric_model_boyd)

    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(hillshade_cos, cmap='gray')
    plt.title("Hillshade (Cosine Model)")
    plt.colorbar()
    plt.subplot(1, 2, 2)
    plt.imshow(hillshade_boyd, cmap='gray')
    plt.title("Hillshade (Boyd Model)")
    plt.colorbar()
    plt.tight_layout()
    plt.show()