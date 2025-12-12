import matplotlib.pyplot as plt
import pandas as pd

procdir = "/home/sberton2/Lavoro/projects/EUROLIB/proc_vger/"
df = pd.read_parquet(f"{procdir}angdist_voy.parquet")

print(list(df.columns))


for i in range(100):
    fig, ax = plt.subplots(1, 1)
    df.plot.scatter(x='et_sec_j2000', y='angdist_smith_pds', ax=ax, color='k', label='smithed')
    df.plot.scatter(x='et_sec_j2000', y=f'angdist_fr{i}_pds', ax=ax, color='r', label=f'libmod #{i}')
    plt.title('Voyager(s) flybys of Europa')
    plt.xlabel('seconds from J2000')
    plt.ylabel('angular distance, from s/c (arcsec)')
    plt.legend()
    plt.xlim([-6.4635e8, -6.4633e8])
    plt.show()
    plt.close()
