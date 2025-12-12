from dem_reader import read_dem
import pandas as pd
from matplotlib import pyplot as plt
import pyproj
import os

outnam_template = 'MLAvsDEMs'

def getstats(filin=outnam_template,demnames='', **kwargs):

    if os.path.exists(f'{filin}.out'):
        os.remove(f"{filin}.out")
    
    # if 'basedir' in kwargs:
    #     basedir = kwargs['basedir']
    # else:
    #     basedir = './'

    df_ = pd.read_pickle(f'{filin}.pkl')
    diff_cols = df_.loc[:,df_.columns.str.contains('zdiff')]

    if demnames == '':
        demnames = diff_cols.columns

    # print stat
    for idx,col in enumerate(diff_cols):
        # print(col)
        # remove outliers
        y = diff_cols[col].abs()
        removed_outliers = y.between(y.quantile(.00), y.quantile(.95))

        outstr=f"diff for {filin.split('/')[-1]}-{demnames[idx]} (m): nfilt={len(diff_cols[col].loc[removed_outliers].dropna())},"\
              f"mean={diff_cols[col].loc[removed_outliers].dropna().mean():.2f},"\
              f"median={diff_cols[col].loc[removed_outliers].dropna().median():.2f},"\
              f"max={diff_cols[col].loc[removed_outliers].dropna().max():.2f}"+'\n'
        
        with open(f"{filin}.out", "a") as myfile:
                myfile.write(outstr)

        print(outstr)
                              
def plot(filin=outnam_template,demnames='',**kwargs):

    # if 'basedir' in kwargs:
    #     basedir = kwargs['basedir']
    # else:
    #     basedir = './'

    df_ = pd.read_pickle(f'{filin}.pkl')
    diff_cols = df_.loc[:,df_.columns.str.contains('zdiff')]

    if demnames == '':
        demnames = diff_cols.columns

    fig, axs = plt.subplots(1, len(diff_cols.columns))

    # print stat
    for idx,col in enumerate(diff_cols):
        # remove outliers
        y = diff_cols[col].abs()
        removed_outliers = y.between(y.quantile(.00), y.quantile(.95))

        df_.loc[removed_outliers].plot.scatter(x='xi', y='yi', c=col, cmap='Reds', ax=axs[idx], vmin=0, vmax=40,
                                              s=0.2)
        axs[idx].set_title(demnames[idx])

    plt.tight_layout()
    plt.savefig(f"{filin}.png", dpi=300)

def run(demlist, altdata, crs, **kwargs):
    """
    Check input DEM against altimetry ranges
    :param demlist: list of DEM files to test
    :param altdata: altimetry ranges (lat, lon, R)
    :param crs: proj4 string with reference frame to use
    :param kwargs: basedir: path where to save plot and pkl (if not specified, defaults to cwd)
                outnam: name of output pkl file
    """

    # if 'basedir' in kwargs:
    #     basedir = kwargs['basedir']
    # else:
    #     basedir = './'

    if 'outnam' in kwargs:
        outnam = kwargs['outnam']
    else:
        outnam = outnam_template

    MLA_df = pd.read_csv(altdata,sep='\t',header=None)
    MLA_df.columns = ['lat','lon','R_meters']
    lonlat = (MLA_df.lon.values,MLA_df.lat.values)

    dfl = []

    for idx,dem in enumerate(demlist):
        df_, dum = read_dem(dem, method='xarray', lonlat=lonlat)

        # print(df_)
        df_['zdiff'] = (df_.z * 1000. - MLA_df.R_meters).abs()
        # print(MLA_df.dropna())

        # crs_merc_lonlat = "+proj=longlat +units=m +a=2440e3 +b=2440e3 +no_defs"

        p = pyproj.Proj(crs)
        df_['xi'], df_['yi'] = p(df_.lon.values, df_.lat.values, inverse=False)
        # print(MLA_df)

        dfl.append(df_)

    # save differences to pkl
    df = dfl[0].copy().drop('zdiff',axis=1)
    for idx in range(len(dfl)):
        df[f'zdiff{idx}'] = dfl[idx].zdiff
    df.to_pickle(f'{outnam}.pkl')
    # MLA_df['ddiff'] = (dfl[0]['z']-dfl[1]['z'])*1.e3 # to meters
    # y = MLA_df['ddiff'].abs()
    # removed_outliers = y.between(y.quantile(.05), y.quantile(.95))
    # MLA_df.loc[removed_outliers].plot.scatter(x='xi', y='yi', c='ddiff', cmap='viridis', ax=axs[-1], s=0.1)

    # plt.show()

if __name__ == '__main__':

    import sys
    import os

    if len(sys.argv) == 4:
        idxtil = sys.argv[1]
        w = sys.argv[2]
        l = sys.argv[3]

        print("Start processing...")
        cwd = os.getcwd()
#        dirnam_root = 'tile_'

#        os.chdir(f"{cwd}/{dirnam_root}{idxtil}")
        basedir = "/att/nobackup/sberton2/RING/proc/NP_sfs/dems2/" # f"{cwd}/{dirnam_root}{idxtil}/"
#        sfs_outdir = f"{basedir}sfs_run{w}{l}/"
#        pc_align_outdir = f"{basedir}pc_align_MLA/{w}{l}"
        preDEM = f'{basedir}mla_dem_16.tif'
        postDEM = f'{basedir}sfs_dem_16.tif'  # f'{pc_align_outdir}-alignedMLA-DEM.tif'

        outnam = f'{basedir}MLAvsDEM'
    else:
        print('Using default arguments')
        basedir = '/home/sberton2/tmp/'
        preDEM = f'{basedir}run-DEM-final.tif'
        postDEM = f'{basedir}-alignedMLA-DEM.tif'
        outnam = f"{basedir}{outnam_template}"

    MLAdata = f'{basedir}mladata_latlonrad.csv'
    crs_merc_np_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440e3 +b=2440e3 +no_defs'  # km, else for meters a*1000, b*1000

    run(altdata=MLAdata,demlist=[preDEM,postDEM], crs= crs_merc_np_stereo, outnam=outnam)
    getstats(outnam)
    plot(outnam)
