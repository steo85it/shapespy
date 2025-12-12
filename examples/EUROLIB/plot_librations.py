import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pdir = "/home/sberton2/Lavoro/projects/EUROLIB/"

mcmc = glob.glob(f"{pdir}sample_outputs/frame_99.out")[0]
pds = glob.glob(f"{pdir}sample_outputs/frame_100.out")[0]
B22 = glob.glob(f"{pdir}sample_outputs/frame_B22.out")[0]

d = np.arange(0, 100000, 1)
T = d / 36525.
W0, W1, W2 = (36.022, 101.3747235, 0.)

fig, axes = plt.subplots(1, 4)

Wtot = {}
for i, (idx, fil) in enumerate({'iau': pds, 'Bills+22': B22, 'Rambaux+11': mcmc}.items()):
    lib_input = pd.read_csv(fil, comment='#', header=None)
    lib_input.columns = ['freq', 'phase', 'ampl']

    if idx == 'Rambaux+11':
        lib_input = lib_input.loc[(lib_input.freq <= 1.3e-8)] # 5.5e-1)] #
        # set up rotation matrix with new amplitudes
        lib_input = lib_input.apply(np.rad2deg)
        lib_input['freq'] = lib_input['freq'].map(lambda x: x * 86400. * 36525.)

    print(idx)
    print(lib_input)

    freq = lib_input.values[:, 0]
    phase = lib_input.values[:, 1]
    ampl = lib_input.values[:, 2]

    axes[-1].scatter(x=freq, y=np.abs(ampl), color=['r', 'c', 'k'][i], label=idx)
    # axes[2].loglog()
    # axes.scatter(x=freq, y=ampl, color=['k', 'g'][i])

    amplibtmp = np.dot(ampl, np.transpose([np.sin(np.deg2rad(phase + freq * t)) for t in T]))
    print(amplibtmp)

    ## Longitude of the prime meridian
    # print("prime mer",W0,W1,W2,d, amplibtmp)
    W = W0 + W1 * d + W2 * np.square(d) / 2 + amplibtmp
    W = amplibtmp
    Wtot[idx] = W

axes[0].plot(Wtot['iau'])
axes[0].set_title('IAU')
axes[1].plot(Wtot['Bills+22'])
axes[1].set_title('Bills+22')
axes[2].plot(Wtot['Rambaux+11'])
axes[2].set_title('Rambaux+11')

for i in range(3):
    axes[i].set_xlabel('days')
    axes[i].set_ylabel('degrees')

axes[-1].legend()
axes[-1].semilogy()
axes[-1].set_xlabel('deg/cent')
axes[-1].set_ylabel('degrees')
axes[-1].set_title('Ampl vs Freq')

plt.suptitle("Comparison of Europa's librations")
# plt.semilogy()
plt.show()

# for ax, idx in zip(axes, ['pds', 'mcmc']):
#     ax.plot.scatter()