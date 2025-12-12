import os
import pandas as pd

# Define tile and sunbin values (can be extracted from the CSV path or set manually)
tile = 0  # Change as needed
sunbin = "180_210"  # Change as needed

# Read the CSV file into a DataFrame
#csv_path = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tile}/sunbin_1/max_lit_{sunbin}_CLR_{tile}_ba.csv"
csv_path = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Mercury/MSP/proc/tile_{tile}/sunbin_250/max_lit_{sunbin}_CLR_{tile}_ba.csv"
df = pd.read_csv(csv_path)

# Select only the relevant column that contains file paths
df = df[['0']]

# Set the destination directory as a subdirectory of where the CSV is located
dest_dir = os.path.join(os.path.dirname(csv_path), f"{sunbin}/")

# Ensure the destination directory exists (create it if necessary)
os.makedirs(dest_dir, exist_ok=True)

# Header information
print(f"Processing Tile: {tile}, Sunbin: {sunbin}")
print(f"CSV Path: {csv_path}")
print(f"Destination Directory: {dest_dir}")

# Loop through the DataFrame and create symbolic links for each file
for f in df.values:
    src_file = f[0]
    dest_file = os.path.join(dest_dir, os.path.basename(src_file))
    
    # Check if the source file exists before creating the symlink
    if os.path.exists(src_file):
        os.symlink(src_file, dest_file)
        print(f"Linked: {src_file} -> {dest_file}")
    else:
        print(f"Source file not found: {src_file}")

print(f"Symbolic links created successfully in {dest_dir}")

