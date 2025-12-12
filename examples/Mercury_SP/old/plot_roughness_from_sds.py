import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

model = 'usgs'
wins = [3, 4, 5, 6, 9, 12, 15, 20]


mean_rough = {}
median_rough = {}
std_rough = {}
max_rough = {}

for winsize in wins:

    datafil = f"/home/sberton2/Scaricati/crop_{model}_rough_{winsize}.tif"
    ds = xr.open_dataset(datafil).band_data.isel(band=0)

    # print average roughness
    mean_rough[winsize] = ds.mean().values
    median_rough[winsize] = ds.median().values
    std_rough[winsize] = ds.std().values
    max_rough[winsize] = ds.max().values

plt.scatter(x=np.array(list(mean_rough.keys()))*50,y=mean_rough.values(), label='mean')
plt.scatter(x=np.array(list(median_rough.keys()))*50,y=median_rough.values(), label='median')
plt.scatter(x=np.array(list(std_rough.keys()))*50,y=std_rough.values(), label='std')
# plt.scatter(x=np.array(list(max_rough.keys()))*50,y=max_rough.values(), label='max')
plt.xlabel("baseline (meters)")
plt.ylabel("slope-detrended terrain std (meters)")
plt.legend()
plt.savefig(f"/home/sberton2/Scaricati/crop_{model}_rough_vs_baseline.png")
plt.show()
exit()