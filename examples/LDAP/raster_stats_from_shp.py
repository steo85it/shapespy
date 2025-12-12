import glob
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from scipy.ndimage import zoom
from shapely import box
from tqdm import tqdm
import rioxarray as rxr
import xarray as xr

crs_stereo_south = ("+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km "
              "+a=1737.4e3 +b=1737.4e3 +no_defs")
crs_stereo_north = ("+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=km "
              "+a=1737.4e3 +b=1737.4e3 +no_defs")
crs_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"

# Define function to calculate grades using vectorized operations
def calculate_grades(gdf):
    conditions = [
        (gdf['n_nac'] <= 3) | (gdf['sollon_rng'] <= 30) | (gdf['sollon_max'] > 170),
        (gdf['n_nac'] <= 6) | (gdf['sollon_rng'] > 30) & ((gdf['sollon_rng'] <= 90) | (gdf['sollon_max'] > 150)),
    ]
    choices = ['Bad', 'Average']
    gdf['Grade'] = np.select(conditions, choices, default='Excellent')
    return gdf


# Define function to calculate percentages of each grade
def calculate_statistics(gdf):

    total_pixels = len(gdf)
    if total_pixels == 0:
        grade_stats = pd.Series({'Bad': 0, 'Average': 0, 'Excellent': 0})
    else:
        grade_counts = gdf['Grade'].value_counts(normalize=True) * 100
        grade_stats = grade_counts.reindex(['Bad', 'Average', 'Excellent'], fill_value=0)

    # Calculate the bounding polygon for the entire shapefile
    bounding_polygon = gdf.unary_union.convex_hull
    grade_stats['geometry'] = bounding_polygon

    return grade_stats


def calculate_resolution(gdf):
    """
    Calculate the resolution of the raster based on the average size of the polygons in the GeoDataFrame.
    """
    widths = []
    heights = []

    for geom in gdf.geometry:
        bounds = geom.bounds
        width = bounds[2] - bounds[0]  # maxx - minx
        height = bounds[3] - bounds[1]  # maxy - miny
        widths.append(width)
        heights.append(height)

    # Average resolution
    resolution_x = np.mean(widths)
    resolution_y = np.mean(heights)

    # Use the smaller of the two resolutions to ensure all polygons fit within the grid
    # resolution = min(resolution_x, resolution_y)

    return resolution_x, resolution_y


def create_raster_from_gdf(gdf, output_path):
    """
    Create a raster file from the graded GeoDataFrame using polygon centroids.

    Args:
    - gdf: GeoDataFrame containing the grades.
    - output_path: Path to save the output raster file.

    Returns:
    - None: The raster is saved to the specified output path.
    """

    # Define the bounding box for the raster
    minx, miny, maxx, maxy = gdf.total_bounds

    # convert to projected CRS
    if np.abs(np.average([miny, maxy])) < 60:
        lon_0 = np.average([minx, maxx])
        lat_0 = np.average([miny, maxy])
        crs_proj = f"+proj=eqc +lat_0={lat_0} +lon_0={lon_0} +lat_ts={lat_0} +units=km +a=1737.4e3 +b=1737.4e3 +no_defs"
    elif np.average([miny, maxy]) >= 60:
        crs_proj = crs_stereo_north
    elif np.average([miny, maxy]) <= -60:
        crs_proj = crs_stereo_south
    else:
        print(miny, maxy)
        print("where are we??")
        exit()

    gdf = gdf.to_crs(crs_proj)

    # Redefine the bounding box for the proj raster
    minx, miny, maxx, maxy = gdf.total_bounds

    # Calculate the resolution
    resolution_x, resolution_y = calculate_resolution(gdf)

    # Calculate the number of pixels in each direction
    width = int(round((maxx - minx) / resolution_x))
    height = int(round((maxy - miny) / resolution_y))

    # Create an empty xarray DataArray
    raster = xr.DataArray(
        np.full((height, width), np.nan),  # Fill with NaNs initially
        dims=["y", "x"],
        coords={
            "y": np.linspace(maxy, miny, height),
            "x": np.linspace(minx, maxx, width),
        },
    )

    # Map the grades to numerical values
    grade_mapping = {'Bad': 0, 'Average': 1, 'Excellent': 2}
    gdf['Grade'] = gdf['Grade'].map(grade_mapping)

    # Calculate centroids of the polygons
    centroids = gdf.geometry.centroid

    # Convert centroids to pixel indices
    x_indices = ((centroids.x - minx) / resolution_x).astype(int)
    y_indices = ((maxy - centroids.y) / resolution_y).astype(int)

    # Assign grades to the corresponding pixels
    raster.values[y_indices, x_indices] = gdf['Grade'].values

    # Save the raster to a GeoTIFF
    raster.rio.write_crs(gdf.crs, inplace=True)
    raster.rio.to_raster(output_path)


# Function to bin data by latitude and longitude with normalization
def bin_lat_lon_data_weighted(gdf, lat_bin_size=30, lon_bin_size=60):

    # Initialize dictionaries to store weighted statistics
    overall_weighted_stats = {'Bad': 0, 'Average': 0, 'Excellent': 0, 'Total_Pixels': 0}

    lat_lon_bin_weighted_stats = {
        'lat_bin': [],
        'lon_bin': [],
        'Bad': [],
        'Average': [],
        'Excellent': [],
        'Total_Pixels': []
    }

    for lat_bin_start in range(-90, 90, lat_bin_size):

        # If latitude bin is near poles, don't split by longitude
        # lon_bin_start = -180
        if abs(lat_bin_start) >= 60:
            lon_bin_size = 360
        else:
            lon_bin_size = 30

        for lon_bin_start in range(-180, 180, lon_bin_size):

            lat_bin_end = lat_bin_start + lat_bin_size
            lon_bin_end = lon_bin_start + lon_bin_size

            # Create a bounding box for the bin
            lat_lon_bin = box(lon_bin_start, lat_bin_start, lon_bin_end, lat_bin_end)

            # Filter the GeoDataFrame within this bin
            gdf_bin = gdf[gdf.intersects(lat_lon_bin)]

            if not gdf_bin.empty:
                # Accumulate percentages weighted by the number of pixels in each shapefile
                total_pixels_bin = gdf_bin['Total_Pixels'].sum()
                weighted_bad = (gdf_bin['Bad'] * gdf_bin['Total_Pixels']).sum()
                weighted_average = (gdf_bin['Average'] * gdf_bin['Total_Pixels']).sum()
                weighted_excellent = (gdf_bin['Excellent'] * gdf_bin['Total_Pixels']).sum()

                lat_lon_bin_weighted_stats['lat_bin'].append((lat_bin_start, lat_bin_end))
                lat_lon_bin_weighted_stats['lon_bin'].append((lon_bin_start, lon_bin_end))
                lat_lon_bin_weighted_stats['Bad'].append(weighted_bad / total_pixels_bin)
                lat_lon_bin_weighted_stats['Average'].append(weighted_average / total_pixels_bin)
                lat_lon_bin_weighted_stats['Excellent'].append(weighted_excellent / total_pixels_bin)
                lat_lon_bin_weighted_stats['Total_Pixels'].append(total_pixels_bin)

                # Accumulate into overall weighted stats
                overall_weighted_stats['Bad'] += weighted_bad
                overall_weighted_stats['Average'] += weighted_average
                overall_weighted_stats['Excellent'] += weighted_excellent
                overall_weighted_stats['Total_Pixels'] += total_pixels_bin

    return overall_weighted_stats, lat_lon_bin_weighted_stats


if __name__ == '__main__':

    site = 'LUNAR_SWIRLS' # 'POLAR_SCARP_LOCATIONS' # 'CX_TARGETS' # 'ESM5PassiveRadiometryTargets' # 'WRINKLE_RIDGES' # 'LUNAR_IMP_LOCATIONS' # 'LOBATE_SCARPS' #

    # Read all shapefiles and compute grades
    pdir = f"/home/sberton2/Lavoro/projects/lroc_nac_cov/{site}/"
    filesin = glob.glob(f"{pdir}{site}_*.shp")

    filesin = sorted(filesin, key=lambda f: int(f.split('_')[-1].split('.shp')[0]))
    stats_list = []

    for f in tqdm(filesin):
        gdf = gpd.read_file(f)

        # Apply vectorized grading function
        gdf = calculate_grades(gdf)

        # Calculate the statistics for the current shapefile
        stats = calculate_statistics(gdf)
        stats['Total_Pixels'] = len(gdf)
        stats['file'] = f.split('/')[-1].split('.shp')[0]  # Get the filename
        # stats['geometry'] = gdf.geometry
        stats_list.append(stats)

        # Create and save raster from the GeoDataFrame
        output_raster_path = f.replace('.shp', '_grades.tif')
        create_raster_from_gdf(gdf, output_raster_path)

    # Convert the list of statistics to a DataFrame
    stats_df = pd.DataFrame(stats_list)

    # Convert the stats_df into a GeoDataFrame to include geometry
    stats_gdf = gpd.GeoDataFrame(stats_df, geometry='geometry')

    # Display the resulting statistics
    print(stats_gdf[['file', 'Bad', 'Average', 'Excellent', 'Total_Pixels']])

    # Plot histogram of the percentage of "pixels" that are bad/average/excellent across all patches
    sorted_stats_df = stats_df.set_index('file').sort_values(by=['Excellent', 'Average'], ascending=[False, False])

    # Plot stacked bar chart
    sorted_stats_df_mod = sorted_stats_df.copy()
    sorted_stats_df_mod['name'] = sorted_stats_df.index
    sorted_stats_df_mod['name'] = sorted_stats_df_mod['name'].apply(lambda x: x.split('COV_')[-1])
    sorted_stats_df_mod = sorted_stats_df_mod.set_index('name')
    sorted_stats_df_mod[['Bad', 'Average', 'Excellent']].plot(kind='bar', stacked=True, color=['red', 'yellow', 'green'])
    plt.title("Percentage of Bad/Average/Excellent Pixels per Patch")
    plt.ylabel("Percentage")
    plt.xlabel("Shapefile")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(f"{pdir}graded_stats_histo.png")
    plt.savefig(f"{pdir}graded_stats_histo.pdf")

    # Create a heatmap with the same data
    # Rescale the percentages to match 100 rows in the heatmap (for visualization)
    heatmap_data = sorted_stats_df[['Bad', 'Average', 'Excellent']].apply(lambda x: x.round().astype(int))

    # Create a heatmap-compatible array
    heatmap_array = np.zeros((len(heatmap_data), 100))

    print(heatmap_data)

    for i, col in enumerate(['Bad', 'Average', 'Excellent']):
        for j in range(len(heatmap_array)):
            start_idx = sum(heatmap_data.iloc[j, :i])
            end_idx = sum(heatmap_data.iloc[j, :(i + 1)])
            heatmap_array[j, start_idx:end_idx] = i

    pd.DataFrame(heatmap_array, index=sorted_stats_df.index).to_csv(f'{pdir}heatmap_array.csv')

    # Interpolate the heatmap array
    # zoom_factor = 5  # Adjust this factor for more or less interpolation
    # interpolated_heatmap = zoom(heatmap_array, (zoom_factor, 1), order=1)  # Order=1 for bilinear interpolation

    # Map 'Bad' to 0, 'Average' to 1, and 'Excellent' to 2
    cmap = sns.color_palette("RdYlGn", as_cmap=True)

    # Plot the heatmap
    plt.figure(figsize=(12, 6))
    sns.heatmap(heatmap_array.T, cmap=cmap, cbar=False, xticklabels=sorted_stats_df.index, yticklabels=False)
    plt.title("Heatmap of Grades Across Patches")
    plt.xlabel("Shapefile")
    plt.ylabel("Pixel Percentage")
    plt.savefig(f"{pdir}graded_stats_heatmap.png")
    plt.savefig(f"{pdir}graded_stats_heatmap.pdf")

    # Save the stats GeoDataFrame to a new shapefile (optional)
    stats_gdf.to_file(f"{pdir}graded_stats.shp")

    # Compute lat/lon binned statistics with weighted normalization
    overall_weighted_stats, lat_lon_bin_weighted_stats = bin_lat_lon_data_weighted(stats_gdf)

    # Convert lat_lon_bin_weighted_stats to a DataFrame
    lat_lon_bin_stats_df = pd.DataFrame(lat_lon_bin_weighted_stats)

    # Normalize the overall weighted statistics
    total_pixels_all = overall_weighted_stats['Total_Pixels']
    overall_stats_normalized = {key: value / total_pixels_all for key, value in overall_weighted_stats.items() if
                                key != 'Total_Pixels'}

    # Display and save the overall statistics
    print("Overall Weighted Statistics Across All Shapefiles:")
    print(overall_stats_normalized)
    pd.Series(overall_stats_normalized).to_csv(f"{pdir}overall_weighted_stats.csv")

    # Display and save the lat/lon binned statistics
    print("Latitude/Longitude Binned Weighted Statistics:")
    print(lat_lon_bin_stats_df)
    lat_lon_bin_stats_df.to_csv(f"{pdir}lat_lon_bin_weighted_stats.csv")