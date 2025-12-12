import glob
import os

from asp import mapproject, set_asp, gdal_translate
from isis.functions import set_isis

# set soft paths and env vars
isisdir = "/home/sberton2/.local/share/spack/opt/spack/linux-linuxmint20-icelake/gcc-9.3.0/miniconda3-4.10.3-ianfrkasgbd4wyyr6ibwpsjlqpjyehbn/envs/isis/"
isisdata = f"{os.environ['HOME']}/Scaricati/ISIS3/ISISDATA/"
aspdir = f"{os.environ['HOME']}/.local/share/StereoPipeline-3.2.1-alpha-2023-01-22-x86_64-Linux/"

set_asp(aspdir)
set_isis(isisdir, isisdata)

# some useful (?) projections
crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
crs_stereo_meters = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000

# working directories
rootroot = '/home/sberton2/Lavoro/projects/SYLSFS/'
rootdir = f'{rootroot}root/'
procdir = f'{rootroot}proc/'
datadir = f'{rootroot}data/'

# input images
targetmpp = 2
input_imgs = glob.glob(f"{procdir}M*.red{targetmpp}.cub")
input_imgs = [x.split('/')[-1].split('.cal')[0] for x in input_imgs]

# import and rescale dem
prioridem = f"{datadir}SLDEM15_cut.tif" # lola_dm2-box2-dem_5mpp.tif"
gdal_translate(procdir, filin=prioridem,
               filout=f"{procdir}ldem_{targetmpp}mpp.tif",
               tr=f"{targetmpp} {targetmpp}", r='cubicspline')
prioridem = f"{procdir}ldem_{targetmpp}mpp.tif"

for img in input_imgs:

    if os.path.exists(f"{procdir}{img}.cub") or os.path.islink(f"{procdir}{img}.cub"):
        os.remove(f"{procdir}{img}.cub")
    os.symlink(f"{procdir}{img}.cal.echo.red{targetmpp}.cub", f"{procdir}{img}.cub")

    mapproject(from_=f"{procdir}{img}.cub", to=f"{procdir}prj/ba_align/{img}_map.tif",
            bundle_adjust_prefix=f"{procdir}ba_align/run",
            dem=prioridem, dirnam=procdir)
