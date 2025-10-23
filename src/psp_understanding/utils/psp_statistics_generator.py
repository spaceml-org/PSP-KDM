from dask.distributed import Client
client = Client("tcp://127.0.0.1:8786")  # Use the IP/hostname and port of the scheduler



from dask import array as da


import zarr


#zarr_path = "/mnt/disks/solar_wind_balanced_disk/" + "psp_sorted_files.zarr"
zarr_path = "/mnt/disks/solar-wind-joseph/" + "psp_sorted_files.zarr"

 
#


root =  zarr.group(zarr_path)


list(root.group_keys())


#instrument = 'fields'
instrument = 'spc'


years = list(root[instrument].keys())
years


keys = root[instrument]['2018'].attrs['description']
keys = keys.split(" ")


year_list = [] 
for year in years:
    year_list.append(da.from_zarr(root[instrument][year]))


concatenated_data = da.concatenate(year_list, axis=0)

 
# # List of operations
# mean
# std
# median
# min
# max
# # using quantile
# p0.1
# p1
# p5
# p10
# p25
# p75
# p90
# p95
# p99
# p99.9
#
#


import numpy as np
import pandas as pd

fill_values_df = pd.read_csv("runs/psp_statistics_spc_fill_values.csv", dtype={'min':np.float64, 'max':np.float64}, index_col=0)


nan_keys = [
    "na_fit",
    "na_fit_uncertainty",
    "wa_fit",
    "wa_fit_uncertainty",
    "va_fit_SC_0",
    "va_fit_SC_1",
    "va_fit_SC_2",
    "va_fit_SC_uncertainty_0",
    "va_fit_SC_uncertainty_1",
    "va_fit_SC_uncertainty_2",
    "va_fit_RTN_0",
    "va_fit_RTN_1",
    "va_fit_RTN_2",
    "va_fit_RTN_uncertainty_0",
    "va_fit_RTN_uncertainty_1",
    "va_fit_RTN_uncertainty_2"]

computations = []
results = {}
df = None
for index, key in enumerate(keys):
    if key in nan_keys:
        continue

    indexed_concatenated_data = concatenated_data[:, index]

    fill_df = fill_values_df.loc[fill_values_df.index == key, :]

    if fill_df.shape[0] != 0:
        minimum_value = fill_df['min'].iloc[0]
        maximum_value = fill_df['max'].iloc[0]

        indexed_concatenated_data = indexed_concatenated_data[indexed_concatenated_data > minimum_value]
        indexed_concatenated_data = indexed_concatenated_data[indexed_concatenated_data < maximum_value]

    computations.append(indexed_concatenated_data.max())
    computations.append(indexed_concatenated_data.min())
    computations.append(indexed_concatenated_data.mean())
    computations.append(indexed_concatenated_data.std())
    computations.append(da.percentile(indexed_concatenated_data, 0.1)[0])
    computations.append(da.percentile(indexed_concatenated_data, 1)[0])
    computations.append(da.percentile(indexed_concatenated_data, 5)[0])
    computations.append(da.percentile(indexed_concatenated_data, 10)[0])
    computations.append(da.percentile(indexed_concatenated_data, 25)[0])
    computations.append(da.percentile(indexed_concatenated_data, 50)[0])
    computations.append(da.percentile(indexed_concatenated_data, 75)[0])
    computations.append(da.percentile(indexed_concatenated_data, 90)[0])
    computations.append(da.percentile(indexed_concatenated_data, 95)[0])
    computations.append(da.percentile(indexed_concatenated_data, 99)[0])
    computations.append(da.percentile(indexed_concatenated_data, 99.9)[0])

    results = da.compute(*computations)

    array = np.array(results)
    array = array.reshape(-1, 15)

    if df is None: 
        df = pd.DataFrame(array, columns=['max', 'min', 'mean', 'std', 'p0.1', 'p1', 'p5', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99', 'p99.9'], index=keys[:index+1])
    else:
        new_df = pd.DataFrame(array, columns=['max', 'min', 'mean', 'std', 'p0.1', 'p1', 'p5', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99', 'p99.9'], index=keys[:index+1])
        df = pd.concat([df, new_df], axis=0)
    df.to_csv(f"runs/psp_statistics_{instrument}.csv")
        


# results


# import numpy as np
# array = np.array(results)
# array = array.reshape(-1, 15)

# import pandas as pd

# df = pd.DataFrame(array, columns=['max', 'min', 'mean', 'std', 'p0.1', 'p1', 'p5', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99', 'p99.9'], index=keys)
# df.to_csv("../runs/psp_statistics_{instrument}.csv")



