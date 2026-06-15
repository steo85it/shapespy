# import os
import pandas as pd
import pyproj

from utils.slurm_tools import check_output_script


# TODO set crs and MLA data source as argument
def run(dirnam):

    vals = {}
    name = ['x0','y0','hx','hy']
    with open(f'{dirnam}/clip.in', 'r') as f:
        for idx,line in enumerate(f):
            val = line
            vals[name[idx]] = float(val)

    print(vals['x0'],vals['hx'],vals['y0'],vals['hy'])
    print(vals['x0']-vals['hx'],vals['y0']-vals['hy'],vals['x0']+vals['hx'],vals['y0']+vals['hy'])
            
    crs_merc_np_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440e3 +b=2440e3 +no_defs'
    p = pyproj.Proj(crs_merc_np_stereo)
    lon0,lat0 = p(vals['x0']-vals['hx'],vals['y0']-vals['hy'],inverse=True)
    lon1,lat1 = p(vals['x0']+vals['hx'],vals['y0']+vals['hy'],inverse=True)

    print(lon0,lat0)
    print(lon1,lat1)
    
    # increasing order for lon/lat to avoid issues with gmtselect
    if dirnam.split('_')[-1]=='0': # hack for tile 0
        lons = sorted([lon0,lon1],key = float)
    else:
        lons = sorted([lon0% 360,lon1% 360],key = float)
    lats = sorted([lat0,lat1],key = float)

    print(lons)
    print(lats)

#def test():
    
    # launch doAllcal slurm script
    out = check_output_script(dirnam=dirnam,prefix='gmt', script="gmtselect",args=["-bi3",'/att/nobackup/emazaric/ASP/MDIS_slurm/allMLApoints.xyz',
                                                                                f'-R{lons[0]}/{lons[1]}/{lats[0]}/{lats[1]}'])
    #    df = pd.DataFrame([x.split('\t') for x in out.decode('ascii').split('\n')],columns=['LON','LAT','R']).apply(pd.to_numeric).dropna()
    df = pd.DataFrame([x.split('\t') for x in out.decode('ascii').split('\n')],columns=['LON','LAT','R','dum']).drop('dum',axis=1).apply(pd.to_numeric).dropna()
    df['R'] *= 1.e3
    df[['LAT','LON','R']].to_csv(f'{dirnam}/mladata_latlonrad.csv',index=False,sep='\t',header=False)

if __name__ == '__main__':

    run()
