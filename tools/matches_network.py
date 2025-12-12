import glob

import pandas as pd
import re
import os
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

import sys
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from tools.clean_mosaic import max_lit_mosaic

def parse_file(file_path):
    """Parse the input file and return two DataFrames."""
    data = []
    with open(file_path, 'r') as f:
        lines = f.read().splitlines()

    section_1, section_2 = [], []
    current_section = None

    # Split into two sections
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
    df1.iloc[:, 1:] = df1.iloc[:, 1:].astype(float)
    df1["image_name"] = df1["image_name"].apply(lambda x: os.path.basename(x).split('.cub')[0])
    # df1["image_name"] = df1["image_name"].apply(lambda x: os.path.basename(x).split('.cal.echo.cub')[0])
    return df1

def process_section_2(df2):
    """Process the second section (image pair metrics)."""
    df2.columns = ["left_image", "right_image", "25%", "50%", "75%", "85%", "95%", "num_matches"]
    df2.iloc[:, 2:] = df2.iloc[:, 2:].astype(float)

    # Extract image names and ensure consistency
    df2["left_image"] = df2["left_image"].apply(lambda x: os.path.basename(x).split('.cub')[0])
    df2["right_image"] = df2["right_image"].apply(lambda x: os.path.basename(x).split('.cub')[0])
    # df2["left_image"] = df2["left_image"].apply(lambda x: os.path.basename(x).split('.cal.echo.cub')[0])
    # df2["right_image"] = df2["right_image"].apply(lambda x: os.path.basename(x).split('.cal.echo.cub')[0])

    # Filter out pairs with zero matches
    return df2[df2["num_matches"] > 0]

def compute_rms(values):
    """Compute RMS of a list of values."""
    return np.sqrt(np.mean(np.square(values)))

def build_graph(df1, df2, min_matches, ref_percentile):
    """Build a graph with node size and edge weights based on residuals."""
    G = nx.Graph()

    # Add nodes with sizes based on 95% residuals
    for _, row in df1.iterrows():
        image = row["image_name"]
        radius = row[f"{ref_percentile}%"]  # Circle radius corresponds to 95th percentile residual
        G.add_node(image, size=radius)

    # Add edges with weights based on 95% residuals and thickness from num_matches
    for _, row in df2.iterrows():

        img1, img2 = row["left_image"], row["right_image"]
        rms_residual = row[f"{ref_percentile}%"]
        num_matches = row["num_matches"]

        if num_matches >= min_matches:  # Keep only valid connections
            G.add_edge(img1, img2, weight=rms_residual, matches=num_matches)

    return G

def identify_labels(G, residual_threshold=2):
    """Identify which nodes to label based on isolation and residuals."""
    labels = {}

    # Identify connected components (isolated clusters)
    connected_components = list(nx.connected_components(G))

    for component in connected_components:
        # Label if the component is isolated (single node or small cluster)
        if len(component) < 10:
            for node in component:
                labels[node] = node

        # Label nodes with 95% residuals above the threshold
        for node in component:
            if G.nodes[node]['size'] > residual_threshold:
                labels[node] = node

    # Label nodes on edges with weights (residuals) > threshold
    for u, v, data in G.edges(data=True):
        if data['weight'] > residual_threshold:
            labels[u] = u
            labels[v] = v

    return labels

# Read subsolar longitude data from an external CSV file
def read_subsolar_data(filepath):
    """Read subsolar longitude data and return it as a dictionary."""
    df = pd.read_csv(filepath)
    return dict(zip(df['img_name'], df['SUB_SOLAR_LONGITUDE']))

def identify_bad_images(G, threshold, min_matches, pdir):
    
    """Identify images with 95% residuals above a threshold and save to file."""
    bad_images = [(node, data['size']) for node, data in G.nodes(data=True) if data['size'] > threshold]
    # bad_images = bad_images + [('M1157579978RE', 1.833131)]
    print("bad images:", bad_images)
    
    # Remove edges with fewer matches than the minimum threshold
    G.remove_edges_from([(u, v) for u, v, data in G.edges(data=True) if data['matches'] < min_matches])
    # Add disconnected nodes to the bad images list
    disconnected_nodes = [(node, 0) for node in G.nodes if G.degree(node) == 0]
    print("disconnected nodes:", disconnected_nodes)
    bad_images.extend(disconnected_nodes)

    with open(f"{pdir}bad_images_{tileid}.csv", "w") as f:
        f.write(f"image_name,{ref_percentile}%_residual\n")  # Header
        for image, residual in bad_images:
            f.write(f"{image},{residual:.2f}\n")


def get_largest_edge_values(G, top_n=3, bad_nodes=False, pdir=None, reverse=True):
    """Retrieve the largest edge values per image and store them in a row-wise format."""

    results = []  # Store results for printing or saving to file

    if bad_nodes:
        # Step 1: Remove the initial bad images from the graph
        G_filtered = G.copy()
        G_filtered.remove_nodes_from(bad_nodes)
        G = G_filtered  # Use the cleaned graph for plotting

    # Iterate through all nodes (images)
    for node in G.nodes:

        # Extract all edges connected to the node with their weights (residuals)
        edges = [(neighbor, G[node][neighbor]['weight']) for neighbor in G.neighbors(node)]

        # Sort edges by weight in descending order
        edges = sorted(edges, key=lambda x: x[1], reverse=reverse)

        # Extract the top N largest edge weights (fill with NaN if fewer than N edges)
        top_weights = [weight for _, weight in edges[:top_n]]
        top_weights += [np.nan] * (top_n - len(top_weights))  # Pad with NaN if needed

        # Read the assigned percentile value for this node
        percentile_value = G.nodes[node].get("size", np.nan)  # Use the 'size' attribute

        # Prepare the row for this image
        row = [node] + top_weights + [percentile_value]
        results.append(row)

    # Create a DataFrame for easy manipulation and saving
    columns = ["img_name"] + [f"worst_edge_{i + 1}" for i in range(top_n)] + ["percentile_value"]
    results_df = pd.DataFrame(results, columns=columns)

    # Save the results to a CSV file
    output_path = f"{pdir}largest_edges_{tileid}.csv"
    results_df.to_csv(output_path, index=False)
    print(f"Saved largest edge values to {output_path}")

    # Optionally, display the DataFrame
    return results_df

def save_disconnected_clusters_old(G, pdir):
    
    """Save disconnected clusters to separate CSV files."""                                                                                                                                  
    clusters = list(nx.connected_components(G))                                                                                                                                              
    for i, cluster in enumerate(clusters):                                                                                                                                                   
        with open(f"{pdir}cluster_{i}_{tileid}.csv", "w") as f:                                                                                                                                             
            f.write(f"image_name,{ref_percentile}%_residual\n")  # Header                                                                                                                                   
            for image in cluster:
                residual = G.nodes[image]['size']  # Retrieve 95% residual
                f.write(f"{image},{residual:.2f}\n")

def save_disconnected_clusters(G, min_matches, pdir):
    """Save disconnected clusters to separate files."""
    # Identify connected components (clusters) in the graph
    clusters = list(nx.connected_components(G))
    print(f"Number of clusters found: {len(clusters)}")
    
    cluster_count = 0  # Keep track of cluster index

    for component in clusters:
        print(f"Cluster {cluster_count} size: {len(component)}")
        
        # Check if the component contains at least one valid edge
        valid_edges = [
            (u, v) for u, v in G.subgraph(component).edges
            if G[u][v]["matches"] >= min_matches
        ]

        if not valid_edges:
            # Skip single isolated nodes or clusters with no valid connections
            continue

        # Save the valid cluster to a file
        with open(f"{pdir}cluster_{cluster_count}.txt", "w") as f:
            for node in sorted(component, key=lambda node: G.nodes[node]["size"]):
                residual = G.nodes[node]["size"]
                f.write(f"{node},{residual}\n")
                
        cluster_count += 1

    print(f"Saved {cluster_count} valid clusters.")
                
def remove_bad_nodes(G, bad_nodes):
    """Remove bad nodes from the graph."""
    G_filtered = G.copy()
    G_filtered.remove_nodes_from(bad_nodes)
    return G_filtered

def filter_images_by_threshold(df, G, edge_threshold, percentile_threshold, ref_percentile=95, top_n=3):
    """
    Iteratively filter images based on edge and percentile thresholds, with weighted node percentile calculation.

    Parameters:
    - df: DataFrame with columns ["img_name", "worst_edge_1", "worst_edge_2", "worst_edge_3", "percentile_value"]
    - G: NetworkX graph with nodes as images and edge weights representing residuals
    - edge_threshold: Maximum allowable value for the worst edge.
    - percentile_threshold: Maximum allowable value for the node's percentile value.
    - ref_percentile: Percentile reference to recalculate after each removal.
    - top_n: Number of top edges to consider.

    Returns:
    - Filtered DataFrame with images meeting the conditions.
    """

    # Copy of the DataFrame to avoid modifying the original
    df_filtered = df.copy()

    i = 0
    while True:

        # Remove isolated nodes (nodes with no remaining edges)
        isolated_nodes = [node for node in G.nodes if G.degree(node) == 0]
        G.remove_nodes_from(isolated_nodes)
        df_filtered = df_filtered[~df_filtered["img_name"].isin(isolated_nodes)]

        # Find images exceeding threshold
        above_threshold_df = df_filtered[
            (df_filtered["worst_edge_1"] > edge_threshold) |
            (df_filtered["worst_edge_2"] > edge_threshold) |
            (df_filtered["worst_edge_3"] > edge_threshold) |
            (df_filtered["percentile_value"] > percentile_threshold)
            ]

        if len(above_threshold_df) == 0:
            break

        # Identify the image to remove: with highest percentile among those with worst edges
        i += 1
        print(f"---iter {i}...{len(above_threshold_df)}/{len(df_filtered)} bad images left")
        image_to_remove = above_threshold_df.sort_values(
            by=["worst_edge_1", "percentile_value"], ascending=[False, False]
        ).iloc[0]["img_name"]

        # Remove the image from the graph and DataFrame
        G.remove_node(image_to_remove)
        df_filtered = df_filtered[df_filtered["img_name"] != image_to_remove]

        # Recompute edges and weighted percentile values for remaining images
        updated_data = []
        for node in G.nodes:
            edges = [
                (neighbor, G[node][neighbor]["weight"], G[node][neighbor]["matches"])
                for neighbor in G.neighbors(node)
            ]

            if edges:
                # Sort edges in descending order of weight and select the top N worst edges
                sorted_edges = sorted([(weight, matches) for _, weight, matches in edges], key=lambda x: x[0],
                                      reverse=True)
                worst_edges = [weight for weight, _ in sorted_edges[:top_n]]
                worst_edges += [np.nan] * (top_n - len(worst_edges))  # Pad with NaN if fewer than N edges

                # Calculate the weighted node percentile based on edge percentiles and match counts
                total_matches = sum(matches for _, _, matches in edges)
                if total_matches > 0:
                    weighted_percentile = sum(
                        weight * (matches / total_matches) for weight, matches in sorted_edges
                    )
                else:
                    weighted_percentile = np.nan  # No valid edges

            else:
                # Handle isolated nodes with no edges
                worst_edges = [np.nan] * top_n
                weighted_percentile = np.nan

            # Append updated values for this node
            updated_data.append([node] + worst_edges + [weighted_percentile])

        # Update DataFrame with new worst edges and weighted percentile values
        columns = ["img_name"] + [f"worst_edge_{i + 1}" for i in range(top_n)] + ["percentile_value"]
        df_filtered = pd.DataFrame(updated_data, columns=columns)

    # Return the filtered DataFrame where all rows meet the conditions
    return df_filtered

def plot_graph(G, subsolar_data, residual_threshold=2.0, bad_nodes=False,
               save_removed_list=True, min_matches=1, pos=None, pdir=None):
    """Plot the graph with node size, edge thickness, and edge color."""

    # create output dir if it does not exist
    os.makedirs(pdir, exist_ok=True)
    
    # If bad nodes are provided, remove them from the graph copy
    if bad_nodes:
        # Step 1: Remove the initial bad images from the graph
        G_filtered = G.copy()
        G_filtered.remove_nodes_from(bad_nodes)
        
        # Step 2: Recursively remove any nodes that become isolated due to bad nodes removal
        remaining_nodes = set(G_filtered.nodes)
        disconnected_nodes = []

        for node in remaining_nodes:
            if nx.is_isolate(G_filtered, node):  # Identify isolated nodes
                disconnected_nodes.append(node)

        # Remove these newly identified disconnected nodes
        if disconnected_nodes:
            print(f"Additional nodes to remove: {disconnected_nodes}")
            G_filtered.remove_nodes_from(disconnected_nodes)

            # Save these nodes to a new list (optional)
            if save_removed_list:
                with open(f"{pdir}removed_disconnected_images_{tileid}.csv", "w") as f:
                    f.write("\n".join(disconnected_nodes))

        G = G_filtered  # Use the cleaned graph for plotting

    # Remove edges below the minimum match threshold
    edges_to_remove = [(u, v) for u, v, d in G.edges(data=True) if d['matches'] < min_matches]
    G.remove_edges_from(edges_to_remove)

    # Normalize edge weights for scaling
    max_weight = max([d['weight'] for _, _, d in G.edges(data=True)], default=1)
    for u, v, d in G.edges(data=True):
        d['weight'] /= max_weight  # Scale weights to 0-1 range
        
    # Normalize edge thickness based on number of matches
    max_matches = max([G[u][v]['matches'] for u, v in G.edges])
    edge_thickness = [G[u][v]['matches'] / max_matches * 5 for u, v in G.edges]

    # Normalize edge weights for better contrast in the plot
    edge_weights = [data['weight'] for _, _, data in G.edges(data=True)]
    norm_edges = mcolors.Normalize(vmin=min(edge_weights), vmax=max(edge_weights))
    cmap_edges = cm.plasma  # High-contrast colormap
   
    # Edge color based on RMS residuals
    #edge_weights = [G[u][v]['weight'] for u, v in G.edges]
    # Use 5th and 95th percentiles to clip the color range
    #vmin = np.percentile(edge_weights, 5)
    #vmax = np.percentile(edge_weights, 95)
    #norm_edges = mcolors.Normalize(vmin=vmin, vmax=vmax)
    #cmap_edges = cm.inferno  # Colormap for edge weights

    # Node color based on subsolar longitude (0 to 360 degrees)
    node_colors = [subsolar_data.get(node, 0) for node in G.nodes]
    norm_nodes = mcolors.Normalize(vmin=0, vmax=360)
    cmap_nodes = plt.cm.twilight  # Or plt.cm.hsv for another cyclic option

    # Node size based on 95% residuals
    if True:
        node_sizes = [G.nodes[node]['size'] for node in G.nodes]
        # Clip sizes between 5th and 95th percentiles
        min_size = np.percentile(node_sizes, 5)
        max_size = np.percentile(node_sizes, 95)
        # Scale node sizes to a manageable range
        scaled_sizes = [np.interp(size, [min_size, max_size], [1, 100]) for size in node_sizes]
    else:
        scaled_sizes = [np.exp(G.nodes[node]['size']) for node in G.nodes]
        
    # Plot the graph
    if pos is None:
        pos = nx.spring_layout(G, weight='weight', seed=42)

    fig, ax = plt.subplots(figsize=(15, 10))
    
    # Draw the graph with node sizes, colors, and edge widths/colors
    nx.draw_networkx(
        G, pos, with_labels=False, node_size=scaled_sizes, 
        node_color=node_colors, cmap=cmap_nodes, ax=ax,
        edge_color=edge_weights, edge_cmap=cmap_edges, width=edge_thickness,
        # edge_vmin=vmin, edge_vmax=vmax,
    )

    # Add labels to isolated or problematic nodes
    labels = {
        node: node for node in G.nodes
        if len(list(G.neighbors(node))) == 0 or G.nodes[node]['size'] > residual_threshold
    }
    nx.draw_networkx_labels(G, pos, labels=labels, font_color="black", font_size=8)

    # Add colorbars for both nodes and edges
    sm_edges = plt.cm.ScalarMappable(cmap=cmap_edges, norm=norm_edges)
    sm_edges.set_array([])
    cbar_edges = plt.colorbar(sm_edges, ax=ax, shrink=0.7)
    cbar_edges.set_label(f"Edge {ref_percentile}% Residuals", rotation=270, labelpad=15)

    sm_nodes = plt.cm.ScalarMappable(cmap=cmap_nodes, norm=norm_nodes)
    sm_nodes.set_array([])
    cbar_nodes = plt.colorbar(sm_nodes, ax=ax, shrink=0.7)
    cbar_nodes.set_label("Subsolar Longitude", rotation=270, labelpad=15)

    # Save plot and data
    if bad_nodes:
        plt.title("Image Alignment Graph (filtered)")
        plt.savefig(f"{pdir}filtered_image_alignment_graph_{tileid}.png")
    else:
        plt.title("Image Alignment Graph")
        plt.savefig(f"{pdir}image_alignment_graph_{tileid}.png")

    # Identify and save bad images and clusters
    identify_bad_images(G, residual_threshold, pdir=pdir)
    save_disconnected_clusters(G, pdir=pdir)

    return pos
    
# Load bad images from the CSV
def load_bad_images(filename):
    return pd.read_csv(filename, header=None)[0].tolist()


if __name__ == '__main__':

    siteid = str(sys.argv[1])
    tileid = int(sys.argv[2])

    # pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/{siteid}/proc/tile_{tileid}/"
    # pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
    pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Mercury/{siteid}/proc/tile_{tileid}/"
    # pdir = f"/explore/nobackup/people/mkbarker/SYLSFS/Topography/CH3v4/proc/tile_{tileid}/"
    bundle_adjust_prefix = 'ba_iter0'

    residual_threshold = 2.
    min_matches = 100
    ref_percentile = 85
    targetmpp = 1

    # Main execution
    file_path = f"{pdir}{bundle_adjust_prefix}/run-mapproj_match_offset_stats.txt"
    df1, _ = parse_file(file_path)
    file_path = f"{pdir}{bundle_adjust_prefix}/run-mapproj_match_offset_pair_stats.txt"
    _, df2 = parse_file(file_path)
    print(df1)
    exit()

    df1 = process_section_1(df1)
    df2 = process_section_2(df2)

    G = build_graph(df1, df2)

    subsolar_data = read_subsolar_data(f"{pdir}filtered_selection_{siteid}_{tileid}.csv")
    # subsolar_data = read_subsolar_data(f"{pdir}rough_selection_{tileid}.csv")

    # pdir = './'

    # print worst edges
    df = get_largest_edge_values(G, top_n=3, pdir=pdir+"graph_0/", reverse=False)
    print(df.sort_values(by='percentile_value', ascending=True)[:10])
    print(df.sort_values(by=['worst_edge_1', 'percentile_value'], ascending=True)[:10])
    exit()

    df_filtered = filter_images_by_threshold(df, G,
                               edge_threshold=residual_threshold,
                               percentile_threshold=residual_threshold,
                               ref_percentile=95, top_n=3)

    # Rename the image name column in `df_filtered` if necessary
    if "img_name" not in df_filtered.columns:
        # Attempt to identify the column that likely contains image names
        img_name_col = df_filtered.columns[df_filtered.columns.str.contains("img", case=False)][0]
        df_filtered = df_filtered.rename(columns={img_name_col: "img_name"})

    print(df_filtered)

    imgs_to_mosaic = [f"{pdir}prj/{bundle_adjust_prefix}/{x}_map.tif"
                      for x in df_filtered.img_name if len(glob.glob(f"{pdir}prj/{bundle_adjust_prefix}/{x}_map.tif")) > 0]

    # Create the max lit mosaic with optional exclusion of bad images
    max_lit_mosaic(imgs=imgs_to_mosaic,
                   dirnam=f"{pdir}",
                   tr=targetmpp,
                   max=None,
                   output_prefix=f"{pdir}max_lit_clean.tif",
                   tif_compress='Deflate',
                   bad_images=None)

    # Generate quartile-based lists of images
    df_all_imgs = df.copy()
    df_all_imgs = df_all_imgs.loc[df_all_imgs.percentile_value > 0]
    df_all_imgs["quartile"] = pd.qcut(df_all_imgs["percentile_value"], 4, labels=False)
    print(df_all_imgs)
    quartile_images = {f"quartile_{i}": df_all_imgs[df_all_imgs["quartile"] == i]["img_name"].tolist()
                       for i in range(4)}

    # Define the directory, target resolution, and any bad images to exclude
    bad_images_list = None  # Set to None, but could be a list of bad images if needed

    # Run mosaicking for each quartile
    for quartile, images in quartile_images.items():

        print(quartile)
        print(images)

        imgs_to_mosaic = [f"{pdir}prj/{bundle_adjust_prefix}/{x}_map.tif"
                          for x in images if len(glob.glob(f"{pdir}prj/{bundle_adjust_prefix}/{x}_map.tif")) > 0]

        # Create the max lit mosaic with optional exclusion of bad images
        max_lit_mosaic(imgs=imgs_to_mosaic,
                       dirnam=f"{pdir}",
                       tr=targetmpp,
                       max=None,
                       output_prefix=f"{pdir}max_lit_quartiles_{quartile}.tif",
                       tif_compress='Deflate',
                       bad_images=bad_images_list)


    exit()

    # first graph with all images
    pos = plot_graph(G, subsolar_data, residual_threshold=residual_threshold, min_matches=min_matches, pdir=pdir+"graph_0/")
    # print(df.sort_values(by='worst_edge_1'))

    # filtered graph with the same layout
    bad_nodes = load_bad_images(filename=f"{pdir}graph_0/bad_images_{tileid}.csv")
    print(f"- Removing {len(bad_nodes)} bad images. We are left with {len(G)-len(bad_nodes)}.")

    # print worst edges
    G = build_graph(df1, df2)
    df = get_largest_edge_values(G, top_n=3, bad_nodes=bad_nodes, pdir=pdir+"graph_1/")
    print(df.sort_values(by='percentile_value', ascending=False))
    print(df.sort_values(by='worst_edge_1', ascending=False)[:10])
    # filtered graph
    plot_graph(G, subsolar_data, residual_threshold=residual_threshold, bad_nodes=bad_nodes, min_matches=min_matches, pos=pos, pdir=pdir+"graph_1/")
