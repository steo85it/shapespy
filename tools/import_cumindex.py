import pandas as pd
from sfs.preprocessing.import_cumindex import pds3_to_df

in_tab_path = "/explore/nobackup/people/sberton2/RING/data/LROC/"
in_tab_name = "LROC_CUMINDEX_EDR_20250206"
out_parquet = "/explore/nobackup/people/sberton2/RING/data/LROC/LROC_CUMINDEX_EDR_20250206.parquet"

pds3_to_df(in_tab_path, in_tab_name,
                       save_to=out_parquet)

df = pd.read_parquet(out_parquet)
print(df.sort_values(by='START_TIME')[['ORIGINAL_PRODUCT_ID', 'PRODUCT_ID','START_TIME']])
print(df.columns)
