import matplotlib.pyplot as plt
import pandas as pd

#rootdir = "/home/sberton2/Lavoro/projects/EUROLIB/"
rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"

mosaic_list = ["E4ESGLOMAP01", "14ESGLOCOL01", "14ESGLOCOL01", "14ESGLOCOL01"]
img_list = ["e4_c037464_9052r", "e14_c044098_4852r", "e14_c044098_4878r", "e14_c044098_4926r"]


for mosaic, img in zip(mosaic_list, img_list):
            
    new_9052 = pd.read_csv(f"{rootdir}proc/{mosaic}/landmarks_xy_{img}.txt")
    old_9052 = pd.read_csv(f"{rootdir}proc_old/{mosaic}/landmarks_xy_{img}.txt")

    new_9052 = new_9052.loc[:, ['et_sec_j2000', 'pds_lon', 'pds_lat', 'smithed_lon', 'smithed_lat']]
    old_9052 = old_9052.loc[:, ['et_sec_j2000', 'pds_lon', 'pds_lat', 'smithed_lon', 'smithed_lat']]

    old_9052['lon_diff'] = old_9052['pds_lon'] - old_9052['smithed_lon']
    old_9052['lat_diff'] = old_9052['pds_lat'] - old_9052['smithed_lat']

    new_9052['lon_diff'] = new_9052['pds_lon'] - new_9052['smithed_lon']
    new_9052['lat_diff'] = new_9052['pds_lat'] - new_9052['smithed_lat']

    print(old_9052)
    print(new_9052)
            
    fig, axes = plt.subplots(1, 2)
    old_9052.plot.scatter(x='et_sec_j2000', y='lon_diff', ax=axes[0], c='r')
    new_9052.plot.scatter(x='et_sec_j2000', y='lon_diff', ax=axes[0], c='g')
    old_9052.plot.scatter(x='et_sec_j2000', y='lat_diff', ax=axes[1], c='r')
    new_9052.plot.scatter(x='et_sec_j2000', y='lat_diff', ax=axes[1], c='g')
    axes[0].set_title('lon_diff')
    axes[1].set_title('lat_diff')
    plt.suptitle(f"{mosaic}_{img}")

    # plt.savefig(f"/home/sberton2/Lavoro/projects/EUROLIB/proc2/lonlat_diff_{mosaic}_{img}.png")
    plt.savefig(f"{rootdir}lonlat_diff_{mosaic}_{img}.png")
