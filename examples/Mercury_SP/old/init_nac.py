import pandas as pd

from examples.Mercury_SP.old.config import import_index, rootdir, filnam, datadir, isisdir, aspdir
from sfs.preprocessing import pds3_to_df
from utils.slurm_tools import call_script

def calibrate(imgnam):
    # calibrate images using isis routines
    call_script(dirnam=datadir, script=f'{isisdir}bin/mdis2isis',
                args=[f"from={imgnam}.IMG", f"to={imgnam}.cub"], is_slurm=False)
    call_script(dirnam=datadir, script=f'{isisdir}bin/spiceinit',
                args=[f"from={imgnam}.cub", "spksmithed=true", "cksmithed=true"], is_slurm=False)
    call_script(dirnam=datadir, script=f'{isisdir}bin/mdiscal',
                args=[f"from={imgnam}.cub", f"to={imgnam}.cal.cub"], is_slurm=False)


def project(imgnam, dem, dirnam=datadir, in_ext=".cal.cub", out_prefix='prj/', **kwargs):
    args = [dem, f"{imgnam}{in_ext}", f"{out_prefix}{imgnam}_map.tif"]

    print(kwargs)
    for key, value in kwargs.items():
        args = args + [f"--{key.replace('_', '-')}", str(value)]

    # get map-projected images with asp
    call_script(dirnam=dirnam, script=f'{aspdir}bin/mapproject',
                args=args, is_slurm=False)


if __name__ == '__main__':

    # input images
    input_imgs = pd.read_csv("/home/sberton2/Lavoro/projects/DDAP22/root/mdis_0.in", sep="\s+", header=None).loc[:,0].values

    # only needed once, to import index
    if import_index:
        df = pds3_to_df(rootdir, filnam)
    # just read pkl
    else:
        df = pd.read_pickle(rootdir + filnam + '.pkl')

    # select input_images and download them
    # str.contains would be better to avoid blanks
    df = df[df["PRODUCT_ID"].isin([" " + f for f in input_imgs])]


    # download_img(df.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().values[:],
    #              source_url='http://pds.lroc.asu.edu/data/', out=datadir)


    # process all images
    for img in input_imgs:
        try:
            calibrate(img)
            project(img, dem="../proc/hurley_250mpp.tif")
        except:
            print(f"Issue with {img}.")
            continue
