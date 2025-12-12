import pandas as pd
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

tileid = int(sys.argv[1])

pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
file_path = f"{pdir}ba_iter0/run-mapproj_match_offset_stats.txt"

def parse_file(file_path):
    """Parse the file and return two DataFrames, one for each section."""
    data = []
    with open(file_path, 'r') as f:
        lines = f.read().splitlines()

    section_1, section_2 = [], []
    current_section = None

    # Separate into two sections
    for line in lines:
        if line.startswith("# Percentiles of distances between mapprojected"):
            current_section = section_1
        elif line.startswith("# Per image pair"):
            current_section = section_2
        elif line and not line.startswith("#"):
            current_section.append(line.strip())

    # Convert sections to DataFrames
    df1 = pd.DataFrame([re.split(r'\s+', line) for line in section_1])
    df2 = pd.DataFrame([re.split(r'\s+', line) for line in section_2])

    return df1, df2

def process_section_1(df1):
    """Process the first section (individual image metrics)."""
    df1.columns = ["image_name", "25%", "50%", "75%", "85%", "95%", "count"]
    df1.iloc[:, 1:] = df1.iloc[:, 1:].astype(float)  # Convert metrics to float
    return df1

def process_section_2(df2):
    """Process the second section (image pair metrics)."""
    df2.columns = ["left_image", "right_image", "25%", "50%", "75%", "85%", "95%", "num_matches"]
    df2.iloc[:, 2:] = df2.iloc[:, 2:].astype(float)  # Convert metrics to float
    return df2

def plot_individual_metrics(df1):
    """Plot residual metrics for individual images."""
    plt.figure(figsize=(12, 6))
    for col in ["25%", "50%", "75%", "85%", "95%"]:
        plt.plot(df1["image_name"].apply(os.path.basename), df1[col], marker='o', label=col)
    plt.xticks(rotation=90)
    plt.xlabel("Image Name")
    plt.ylabel("Residuals")
    plt.title("Residuals for Individual Images")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{pdir}residuals_individual_images_{tileid}.png")
    plt.show()

def plot_pairwise_heatmap(df2, threshold=0):
    """Plot a heatmap of pairwise image residuals."""
    # Filter out pairs with zero matches
    df2 = df2[df2["num_matches"] > threshold]

    # Create a matrix of residuals (using 50% residuals)
    images = pd.concat([df2["left_image"],df2["right_image"]]).unique()
    image_index = {img: i for i, img in enumerate(images)}
    matrix = np.full((len(images), len(images)), np.nan)  # Initialize with NaNs

    for _, row in df2.iterrows():
        i, j = image_index[row["left_image"]], image_index[row["right_image"]]
        matrix[i, j] = matrix[j, i] = row["85%"]

    # Plot heatmap
    plt.figure(figsize=(20, 16))
    sns.heatmap(matrix, xticklabels=[os.path.basename(x).split('.cub')[0] for x in images],
                yticklabels=[os.path.basename(x).split('.cub')[0] for x in images], cmap="viridis", annot=True)
    plt.xticks(rotation=90)
    plt.title("Pairwise Image Residuals (85th Percentile)")
    plt.tight_layout()
    plt.show()
    plt.savefig(f"{pdir}pairwise_image_residuals_{tileid}.png")
    
# Main Execution
df1, df2 = parse_file(file_path)
df1 = process_section_1(df1)
df2 = process_section_2(df2)

# Plotting the results
plot_individual_metrics(df1)
plot_pairwise_heatmap(df2, threshold=0)
