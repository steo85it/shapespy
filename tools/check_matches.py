import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import sys

tileid = int(sys.argv[1])

# pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Mercury/MSP/proc/tile_{tileid}/"

# Set your threshold percentage
THRESHOLD_PERCENT = 70  # Exclude images with less than 30% connections
MIN_MATCHES = 200  # Set the minimum number of matches required (e.g., 1)

def parse_file(file_path):
    """Parse the input file and extract image data."""
    data = []
    with open(file_path, 'r') as f:
        lines = f.read().splitlines()  # Handle line breaks gracefully

    current_line = ""
    for line in lines:
        if line.startswith('#') or len(line.strip()) == 0:
                continue  # Skip comments and empty lines
        elif not line.startswith('/'):  # Concatenate broken lines into one
            current_line += " " + line.strip()
            continue
        else:
            if current_line:  # Process the previous line if available
                data.append(current_line.strip())
            current_line = line.strip()

    if current_line:  # Add the last line if any
        data.append(current_line.strip())

    return data

def extract_basename(filepath):
    """Extract the basename from the full path."""
    return re.search(r"([^/]+)\.cub", filepath).group(1)

def process_data(data):
    """Process the parsed data into a structured DataFrame."""
    processed_data = []
    for line in data:
        parts = line.split()
        if len(parts) == 7:  # Single image metrics
            continue
        elif len(parts) == 8:  # Pair of images with matches
            left_image = extract_basename(parts[0])
            right_image = extract_basename(parts[1])
            metrics = list(map(float, parts[2:7]))
            num_matches = int(parts[7])

            # Skip pairs with insufficient matches
            if num_matches < MIN_MATCHES:
                continue

            processed_data.append([left_image, right_image, *metrics, num_matches])

    return pd.DataFrame(processed_data)

def build_connection_matrix(df):
    """Build a matrix of connections between images."""
    df.columns = ["left_image", "right_image", "25%", "50%", "75%", "85%", "95%", "num_matches"]
    images = pd.concat([df["left_image"], df["right_image"]]).unique()
    image_index = {img: i for i, img in enumerate(images)}
    matrix = np.zeros((len(images), len(images)), dtype=int)

    for _, row in df.iterrows():
        i, j = image_index[row["left_image"]], image_index[row["right_image"]]
        matrix[i, j] = matrix[j, i] = row["num_matches"]

    return matrix, images

def compute_connected_percentages(matrix):
    """Compute the percentage of connected images and number of direct connections for each image."""
    G = nx.Graph()
    G.add_nodes_from(range(matrix.shape[0]))

    # Build the graph from the matrix
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            if matrix[i, j] > 0:  # Only consider valid connections
                G.add_edge(i, j)

    connected_components = list(nx.connected_components(G))
    connected_counts = np.zeros(matrix.shape[0], dtype=int)
    direct_connections = np.zeros(matrix.shape[0], dtype=int)  # Store direct connections

    for component in connected_components:
        for node in component:
            connected_counts[node] = len(component)

    # Count direct connections for each image
    for node in G.nodes():
        direct_connections[node] = len(G[node])

    total_images = matrix.shape[0]
    connected_percentages = (connected_counts / total_images) * 100

    return connected_percentages, direct_connections


def plot_match_matrix(matrix, images, highlight_mask=None):
    """Plot the grid of matches between images, with optional highlighting."""
    plt.figure(figsize=(10, 8))
    if highlight_mask is not None:
        plt.imshow(matrix, cmap="viridis", interpolation="nearest", alpha=0.8)
        plt.imshow(highlight_mask, cmap="Reds", interpolation="nearest", alpha=0.2)
    else:
        plt.imshow(matrix, cmap="viridis", interpolation="nearest")

    plt.colorbar(label="Number of Matches")
    plt.xticks(ticks=np.arange(len(images)), labels=np.arange(len(images)), rotation=90)
    plt.yticks(ticks=np.arange(len(images)), labels=np.arange(len(images)))
    plt.xlabel("Image Index")
    plt.ylabel("Image Index")
    plt.title("Image Match Matrix")
    plt.tight_layout()
    plt.savefig(f"{pdir}image_match_matrix_{tileid}.png")

def plot_connected_percentages(percentages):
    """Plot the percentage of connected images for each image."""
    plt.figure(figsize=(10, 5))
    plt.bar(np.arange(len(percentages)), percentages, color="skyblue")
    plt.axhline(THRESHOLD_PERCENT, color="red", linestyle="--", label="Threshold")
    plt.xlabel("Image Index")
    plt.ylabel("Connected Percentage (%)")
    plt.title("Percentage of Connected Images per Image")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{pdir}percent_connected_images_{tileid}.png")

def filter_images_by_threshold(matrix, images, percentages):
    """Filter out images that don't meet the threshold."""
    valid_indices = np.where(percentages >= THRESHOLD_PERCENT)[0]
    filtered_matrix = matrix[np.ix_(valid_indices, valid_indices)]
    filtered_images = [images[i] for i in valid_indices]
    return filtered_matrix, filtered_images

def save_sorted_connections(images, percentages):
    """Save sorted image names with their connected percentages."""
    sorted_data = sorted(zip(images, percentages), key=lambda x: x[1], reverse=True)
    df = pd.DataFrame(sorted_data, columns=["image_name", "connected_percentage"])
    df.to_csv(f"{pdir}sorted_connections_{tileid}.csv", index=False)

def save_filtered_images(images, percentages):
    """Save images filtered by the threshold."""
    filtered = [(img, pct) for img, pct in zip(images, percentages) if pct < THRESHOLD_PERCENT]
    df = pd.DataFrame(filtered, columns=["image_name", "connected_percentage"])
    df.to_csv(f"{pdir}filtered_images_{tileid}.csv", index=False)

def plot_connected_percentages(percentages, direct_connections):
    """Plot the percentage of connected images and direct connections for each image."""
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Plot total connected percentages
    ax1.bar(np.arange(len(percentages)), percentages, color="skyblue", label="Connected Percentage (%)")
    ax1.axhline(THRESHOLD_PERCENT, color="red", linestyle="--", label="Threshold")
    ax1.set_xlabel("Image Index")
    ax1.set_ylabel("Connected Percentage (%)", color="skyblue")
    ax1.tick_params(axis="y", labelcolor="skyblue")

    # Plot direct connections on the same plot with a secondary y-axis
    ax2 = ax1.twinx()
    ax2.plot(np.arange(len(direct_connections)), direct_connections, color="green", marker='o', linestyle='', label="Direct Connections")
    ax2.set_ylabel("Direct Connections", color="green")
    ax2.tick_params(axis="y", labelcolor="green")

    # Combine legends from both axes
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper left")

    plt.title("Connected Images and Direct Connections per Image")
    plt.tight_layout()
    plt.savefig(f"{pdir}percent_and_direct_connections_{tileid}.png")
    
def plot_connection_histogram(percentages):
    """Plot a histogram of the number of images with X% connections."""
    plt.figure(figsize=(10, 5))
    plt.hist(percentages, bins=10, edgecolor="black")
    plt.xlabel("Connected Percentage (%)")
    plt.ylabel("Number of Images")
    plt.title("Histogram of Connected Percentages")
    plt.tight_layout()
    plt.savefig(f"{pdir}connection_histogram_{tileid}.png")

# Main execution
file_path = f"{pdir}ba_iter0/run-mapproj_match_offset_pair_stats.txt"
data = parse_file(file_path)
df = process_data(data)

matrix, images = build_connection_matrix(df)

percentages = compute_connected_percentages(matrix)

# Compute connected percentages and direct connections
percentages, direct_connections = compute_connected_percentages(matrix)

# Save sorted connections to CSV
sorted_connections = sorted(
    zip(images, percentages, direct_connections),
    key=lambda x: x[1], reverse=True
)
sorted_df = pd.DataFrame(sorted_connections, columns=["Image", "Connected_Percentage", "Direct_Connections"])
sorted_df.to_csv(f"{pdir}sorted_connections_{tileid}.csv", index=False)

# Also save images to filter out based on the threshold
filtered_df = sorted_df[sorted_df["Connected_Percentage"] < THRESHOLD_PERCENT]
filtered_df.to_csv(f"{pdir}filtered_images_{tileid}.csv", index=False)

# Save the sorted connections and filtered images
#save_sorted_connections(images, percentages)
#save_filtered_images(images, percentages)

# Plot the matrix with highlighted low connections
highlight_mask = matrix < THRESHOLD_PERCENT
plot_match_matrix(matrix, images, highlight_mask)

# Plot the connected percentages and histogram
plot_connected_percentages(percentages, direct_connections)
plot_connection_histogram(percentages)
