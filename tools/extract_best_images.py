import os
import shutil
import sys
import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

from asp.functions import dem_mosaic, mapproject
from sfs.preprocessing.preprocessing import load_project_img
from tools.general_util import replace_with_symlink
from tools.matches_network import process_section_1, process_section_2, parse_file, build_graph

import networkx as nx
import numpy as np

from tools.test_mapproj import prj_img_path


def extract_strict_subclusters(G, threshold=1.5, min_matches=100, top_n=3, percentile=85):
    """
    Extract clusters of images from the graph where all edges within each cluster are below a given threshold.

    Parameters:
    - G: NetworkX graph with nodes representing images and edge weights as residuals.
    - threshold: Maximum allowable residual value for edges to be included in clusters.
    - min_matches: Minimum number of matches required for an edge to be considered.
    - top_n: Number of worst edges to consider for each node in the sub-cluster.

    Returns:
    - valid_clusters: List of clusters, each containing nodes meeting the criteria.
    """
    # Step 1: Filter edges based on the threshold and minimum matches
    filtered_edges = [
        (u, v, d) for u, v, d in G.edges(data=True)
        if d['weight'] <= threshold and d['matches'] >= min_matches
    ]

    # Create a subgraph with only the edges below the threshold and with enough matches
    G_filtered = nx.Graph()
    G_filtered.add_edges_from([(u, v, d) for u, v, d in filtered_edges])

    # Identify connected components (clusters) in the filtered subgraph
    initial_clusters = [list(component) for component in nx.connected_components(G_filtered)]

    # Step 3: Finalize clusters where all edge weights are strictly within the threshold
    valid_clusters = []
    for cluster in initial_clusters:
        cluster_subgraph = G.subgraph(cluster).copy()

        # Keep only edges meeting the threshold and minimum matches
        cluster_edges = [
            (u, v, cluster_subgraph[u][v]) for u, v in cluster_subgraph.edges
            if cluster_subgraph[u][v]['weight'] <= threshold and cluster_subgraph[u][v]['matches'] >= min_matches
        ]

        # Rebuild the cluster subgraph with only valid edges
        valid_cluster = nx.Graph()
        valid_cluster.add_edges_from([(u, v, data) for u, v, data in cluster_edges])

        # Check if all edges meet the threshold, then add the valid cluster
        if all(data['weight'] <= threshold for _, _, data in cluster_edges):
            valid_clusters.append(valid_cluster)

    return valid_clusters


def save_cluster_data(valid_clusters, pdir, threshold, percentile, top_n=3):
    """
    Save clusters to files, including sorted clusters by size and unique image names as comma-separated values.
    """
    # Save clusters with unique images in comma-separated format (no spaces)
    unique_images_path = f"{pdir}unique_images_clusters_below_{threshold}m.csv"
    with open(unique_images_path, "w") as f_unique:
        clusters_sorted = []
        for cluster in valid_clusters:
            clusters_sorted.append(sorted(set(cluster.nodes)))
        clusters_sorted.sort(key=len, reverse=True)
        for cluster in clusters_sorted:
            print(cluster)
            f_unique.write(",".join(cluster) + "\n")  # No spaces after commas
    print(f"Unique image names saved to {unique_images_path}")
    unique_images_path_gen = unique_images_path.split('_below')[0] + ".csv"
    replace_with_symlink(unique_images_path_gen, unique_images_path)
    print(f"Unique clusters also linked to {unique_images_path_gen}.")
    clusters = pd.read_csv(unique_images_path, header=None)
    print(clusters)

    # Save detailed clusters with node, neighbor, weight, matches, and weighted percentile
    detailed_clusters_path = f"{pdir}detailed_clusters_below_{threshold}m.csv"
    with open(detailed_clusters_path, "w") as f_detailed:
        f_detailed.write("Cluster_ID,Node,Neighbor,Weight,Matches,Weighted_{}%-ile\n".format(percentile))
        for cluster_id, cluster in enumerate(valid_clusters):
            for node in cluster.nodes:
                edges = sorted(
                    [(neighbor, cluster[node][neighbor]['weight'], cluster[node][neighbor]['matches'])
                     for neighbor in cluster.neighbors(node)],
                    key=lambda x: x[1], reverse=True
                )
                relevant_edges = edges[:top_n]
                total_matches = sum(matches for _, _, matches in relevant_edges)
                weighted_percentile = (sum(weight * (matches / total_matches) for _, weight, matches in relevant_edges)
                                       if total_matches > 0 else np.nan)

                # Write only valid edges (recheck weights for safety)
                for neighbor, weight, matches in relevant_edges:
                    if weight <= threshold:
                        f_detailed.write(
                            f"{cluster_id + 1},{node},{neighbor},{weight},{matches},{weighted_percentile:.4f}\n")
    print(f"Detailed clusters saved to {detailed_clusters_path}.")
    detailed_clusters_path_gen = detailed_clusters_path.split('_below')[0] + ".csv"
    replace_with_symlink(detailed_clusters_path_gen, detailed_clusters_path)
    print(f"Detailed clusters also saved to {detailed_clusters_path_gen}.")

if __name__ == '__main__':
    siteid = str(sys.argv[1])
    tileid = int(sys.argv[2])

    # Define parameters
    threshold = 1.2 # 250 # Threshold in meters
    percentile = 85
    min_matches = 100
    mpp_out = 1 # 200

    pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/M2M/{siteid}/proc/tile_{tileid}/"
    # pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Mercury/{siteid}/proc/tile_{tileid}/"
    # pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/{siteid}/proc/tile_{tileid}/"
    bundle_adjust_prefix = 'ba_iter0'
    # final_selection = pd.read_csv(f"{pdir}final_selection_{tileid}_sel0.csv")
    # final_selection = pd.read_csv(f"{pdir}filtered_selection_{siteid}_{tileid}.csv")
    final_selection = pd.read_csv(f"{pdir}rough_selection_{tileid}.csv")
    final_selection = final_selection.img_name.values

    # Parse and process file sections
    file_path = f"{pdir}{bundle_adjust_prefix}/run-mapproj_match_offset_stats.txt"
    # ASP 3.4.0
    # df1, df2 = parse_file(file_path)
    # ASP 3.5.0
    df1, _ = parse_file(file_path)
    file_path = f"{pdir}{bundle_adjust_prefix}/run-mapproj_match_offset_pair_stats.txt"
    _, df2 = parse_file(file_path)
    # all
    df1 = process_section_1(df1)
    df2 = process_section_2(df2)

    print(df1)
    print(df2)

    # subset images
    df1 = df1.loc[df1.image_name.isin(final_selection)]
    df2 = df2.loc[df2.left_image.isin(final_selection)]
    df2 = df2.loc[df2.right_image.isin(final_selection)]

    print(df1)
    print(df2)

    # Build graph
    G = build_graph(df1, df2, min_matches, percentile)

    # Extract valid clusters
    valid_clusters = extract_strict_subclusters(G, threshold=threshold, min_matches=min_matches)

    # Save clusters data
    save_cluster_data(valid_clusters, pdir, threshold, percentile)

    for cluster in range(3):
        df = pd.read_csv(f"{pdir}unique_images_clusters_below_{threshold}m.csv", header=None)
        df1_in_selection = [x for x in df.iloc[cluster].values if x is not np.nan]
        print("potential:", cluster, len(df1_in_selection))

        best_in_selection_path = []
        for img in tqdm(df1_in_selection):
            prjdir = f"{pdir}prj/{bundle_adjust_prefix}/"
            prj_img_path = f"{prjdir}{img}_map.tif"

            if not os.path.exists(prj_img_path):
                #mapproject(from_=f"{pdir}{img}.cub", to=f"{prj_img_path}",
                #           tr=mpp_out,
                #           dem=f"{pdir}ldem_{tileid}.tif", dirnam=pdir,
                #           threads=4, use_csm=True,
                #           tif_compress='Deflate',
                #           stdout=f"{prjdir}tmp_{img}.log")
                #assert os.path.exists(prj_img_path), f"{img} not mapprojected. Check log file for details."
                continue
            else:
                best_in_selection_path.append(f"{pdir}prj/{bundle_adjust_prefix}/{img}_map.tif")
        print("mapproj available:", cluster, len(best_in_selection_path))

        # generate mosaic of meas_aligned
        maxlit_path = f"{pdir}max_lit_{tileid}_cluster_{cluster}_{threshold}m_{bundle_adjust_prefix}.tif"
        if not os.path.exists(maxlit_path):
            dem_mosaic(imgs=best_in_selection_path,
                       dirnam=pdir, tr=mpp_out,
                       max=None, output_prefix=maxlit_path,
                       tif_compress='Deflate')
