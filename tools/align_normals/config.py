# config.py

# Directories
aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-2024-06-19-x86_64-Linux/"
isisdir = "/home/sberton2/nobackup/.conda/envs/isis72/"
isisdata = "/home/sberton2/nobackup/isis-data/"
pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"

# Image lists
extraction_images = [
    "M165647365RE", "M180936077RE", "M1312876876RE",
    "M1371614436LE", "M1371614436RE", "M1118637352RE",
    "M1299815827RE", "M1299815827LE", "M155015381RE"
]
validation_images = ["M180936077LE", "M150299440RE"]
csv_path = f"{pdir}filtered_selection_CH3v2_0.csv"
lima_align_dir = f"{pdir}lima_align/"
dem_path = f"{pdir}ldem_0.tif"
