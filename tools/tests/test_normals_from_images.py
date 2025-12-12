import numpy as np
import matplotlib.pyplot as plt

from tools.photometry.helpers import simulate_hillshade
from tools.normals import extract_normals_from_geotiff, normals_from_images

# nrows, ncols = 100, 100
# Nx_true, Ny_true, Nz_true = generate_synthetic_normals(nrows, ncols)
# OR
# Read DEM and compute normals
pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
filepath = f"{pdir}ldem_0_orig.tif"
Nx_true, Ny_true, Nz_true = extract_normals_from_geotiff(filepath)
nrows, ncols = Nz_true.shape

# Generate two simulated scenes with different sun positions
sun_azimuth1, sun_altitude1 = 45, 30
sun_azimuth2, sun_altitude2 = 135, 45

hillshade1 = simulate_hillshade(Nx_true, Ny_true, Nz_true, sun_azimuth1, sun_altitude1)
hillshade2 = simulate_hillshade(Nx_true, Ny_true, Nz_true, sun_azimuth2, sun_altitude2)

# Prepare inputs for the normals_from_images function
alb = np.ones((nrows, ncols))  # Assume constant albedo
dr3 = np.stack([hillshade1, hillshade2], axis=-1)  # Stack simulated hillshades
sazim3 = np.full((nrows, ncols, 2), [sun_azimuth1, sun_azimuth2])  # Sun azimuths
salt3 = np.full((nrows, ncols, 2), [sun_altitude1, sun_altitude2])  # Sun altitudes

# Derive normals using the normals_from_images function
Nx_est, Ny_est, Nz_est, h_estimated = normals_from_images(alb, dr3, sazim3, salt3)

# Generate hillshades from the estimated normals for comparison
hillshade1_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, sun_azimuth1, sun_altitude1)
hillshade2_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, sun_azimuth2, sun_altitude2)


# Plot original vs estimated normals and their differences
fig, axes = plt.subplots(3, 3, figsize=(18, 18))
fig.suptitle("Validation of Normals and Hillshades with Differences")

# Nx comparison
im = axes[0, 0].imshow(Nx_true, cmap="viridis", origin="lower")
axes[0, 0].set_title("Original Nx")
axes[0, 1].imshow(Nx_est, cmap="viridis", origin="lower")
axes[0, 1].set_title("Estimated Nx")
diff_im = axes[0, 2].imshow(Nx_true - Nx_est, cmap="coolwarm", origin="lower")
axes[0, 2].set_title("Difference Nx (Original - Estimated)")
fig.colorbar(diff_im, ax=axes[0, 2], fraction=0.046, pad=0.04)  # Colorbar for difference

# Ny comparison
axes[1, 0].imshow(Ny_true, cmap="viridis", origin="lower")
axes[1, 0].set_title("Original Ny")
axes[1, 1].imshow(Ny_est, cmap="viridis", origin="lower")
axes[1, 1].set_title("Estimated Ny")
diff_im = axes[1, 2].imshow(Ny_true - Ny_est, cmap="coolwarm", origin="lower")
axes[1, 2].set_title("Difference Ny (Original - Estimated)")
fig.colorbar(diff_im, ax=axes[1, 2], fraction=0.046, pad=0.04)  # Colorbar for difference

# Nz comparison
axes[2, 0].imshow(Nz_true, cmap="viridis", origin="lower")
axes[2, 0].set_title("Original Nz")
axes[2, 1].imshow(Nz_est, cmap="viridis", origin="lower")
axes[2, 1].set_title("Estimated Nz")
diff_im = axes[2, 2].imshow(Nz_true - Nz_est, cmap="coolwarm", origin="lower")
axes[2, 2].set_title("Difference Nz (Original - Estimated)")
fig.colorbar(diff_im, ax=axes[2, 2], fraction=0.046, pad=0.04)  # Colorbar for difference

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f"{pdir}test_normals_from_images.png")
plt.show()

# Plot original vs estimated hillshades and their differences
fig, axes = plt.subplots(3, 2, figsize=(12, 18))
fig.suptitle("Validation of Hillshades with Differences")

# Original hillshades
axes[0, 0].imshow(hillshade1, cmap="gray", origin="lower")
axes[0, 0].set_title("Original Hillshade 1")
axes[0, 1].imshow(hillshade2, cmap="gray", origin="lower")
axes[0, 1].set_title("Original Hillshade 2")

# Estimated hillshades
axes[1, 0].imshow(hillshade1_est, cmap="gray", origin="lower")
axes[1, 0].set_title("Estimated Hillshade 1")
axes[1, 1].imshow(hillshade2_est, cmap="gray", origin="lower")
axes[1, 1].set_title("Estimated Hillshade 2")

# Difference in hillshades
diff_im1 = axes[2, 0].imshow(hillshade1 - hillshade1_est, cmap="coolwarm", origin="lower")
axes[2, 0].set_title("Difference Hillshade 1 (Original - Estimated)")
fig.colorbar(diff_im1, ax=axes[2, 0], fraction=0.046, pad=0.04)

diff_im2 = axes[2, 1].imshow(hillshade2 - hillshade2_est, cmap="coolwarm", origin="lower")
axes[2, 1].set_title("Difference Hillshade 2 (Original - Estimated)")
fig.colorbar(diff_im2, ax=axes[2, 1], fraction=0.046, pad=0.04)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f"{pdir}test_normals_from_images_hs.png")
plt.show()


