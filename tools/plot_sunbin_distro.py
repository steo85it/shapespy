import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import sys

tileid = int(sys.argv[1])

rootroot = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
# Load the CSV file into a DataFrame
df = pd.read_csv(f"{rootroot}filtered_selection_A3CLS_{tileid}.csv")

# Extract and sort subsolar longitudes
df = df.sort_values(by="SUB_SOLAR_LONGITUDE")
subsolar_longitudes = df["SUB_SOLAR_LONGITUDE"].values

# Normalize longitudes to [0, 180] degrees
normalized_longitudes = np.mod(subsolar_longitudes, 180)

# Set parameters
degree_range = 30  # Sunlon range to assess
bin_size = 5  # Bin size for histogram

def normalized_distance(lon1, lon2):
    """Compute the minimum distance between two longitudes in [0, 180]."""
    diff = np.abs(lon1 - lon2)
    return np.minimum(diff, 180 - diff)

# For each image, compute how many images are within range to the left and right
images_per_side = []
for lon in normalized_longitudes:
    left = np.sum((lon - normalized_longitudes) % 180 <= degree_range) - 1  # Exclude self
    right = np.sum((normalized_longitudes - lon) % 180 <= degree_range) - 1  # Exclude self
    images_per_side.append((left, right))

# Convert to arrays for plotting
images_per_side = np.array(images_per_side)
left_counts = images_per_side[:, 0]
right_counts = images_per_side[:, 1]

# Compute mean and std of images required per side
mean_left = np.mean(left_counts)
std_left = np.std(left_counts)
mean_right = np.mean(right_counts)
std_right = np.std(right_counts)

# Create a new figure with two subplots
fig, (ax_scatter, ax_cumulative) = plt.subplots(
    nrows=2, ncols=1, figsize=(12, 10), sharex=False, gridspec_kw={"height_ratios": [2, 1]}
)

### Scatter Plot (Top)
ax_scatter.scatter(
    normalized_longitudes, left_counts, color="blue", alpha=0.6, label="Left Side"
)
ax_scatter.scatter(
    normalized_longitudes, right_counts, color="green", alpha=0.6, label="Right Side"
)
ax_scatter.axhline(mean_left, color="blue", linestyle="--", label="Mean (Left)")
ax_scatter.axhline(mean_right, color="green", linestyle="--", label="Mean (Right)")

# Labels and Title
ax_scatter.set_ylabel(f"Images per Side (±{degree_range}°)", fontsize=12)
ax_scatter.set_title(f"Images Required per Side within ±{degree_range}°", fontsize=14)
ax_scatter.grid(True)
ax_scatter.legend()

### Cumulative Coverage Plot (Bottom)
# Compute cumulative counts for both sides
cumulative_left = np.cumsum(np.sort(left_counts)) / np.sum(left_counts) * 100
cumulative_right = np.cumsum(np.sort(right_counts)) / np.sum(right_counts) * 100

# Plot cumulative coverage for both sides
ax_cumulative.plot(
    range(len(cumulative_left)), cumulative_left, color="blue", marker="o", markersize=4, label="Left"
)
ax_cumulative.plot(
    range(len(cumulative_right)), cumulative_right, color="green", marker="o", markersize=4, label="Right"
)

# Add threshold lines for 50% and 100% coverage
ax_cumulative.axhline(50, color="orange", linestyle="--", label="50% Coverage")
ax_cumulative.axhline(100, color="red", linestyle="--", label="100% Coverage")

# Labels and Title
ax_cumulative.set_xlabel("Number of Images Included", fontsize=12)
ax_cumulative.set_ylabel("Cumulative Coverage (%)", fontsize=12)
ax_cumulative.set_title("Cumulative Coverage of Images per Side", fontsize=14)
ax_cumulative.legend()
ax_cumulative.grid(True)

# Adjust layout and show the plot
plt.tight_layout()
# Display the plot
plt.savefig(f"{rootroot}sunbin_distro_{degree_range}deg_{tileid}.png")
