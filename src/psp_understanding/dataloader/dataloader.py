import zarr
from loguru import logger
import numpy as np
import tensorflow as tf
import pandas as pd
import dask.array as da
import psp_understanding.utils.astronomical_units as psp_au

def dataloader_generator(zarr_path, parameters , instruments, year=None, heliocenter_distance=None):

    chunks_per_dim, data, indices, parameter_min, parameter_max, min_fill_value, max_fill_value, heliocenter_distance_index = read_zarr_file(zarr_path, parameters, instruments, year, heliocenter_distance=heliocenter_distance)
         
    zarr_generator = function_zarr_generator(chunks_per_dim=chunks_per_dim, data=data, indices=indices, min_fill_value=min_fill_value, max_fill_value=max_fill_value, heliocenter_distance=heliocenter_distance, heliocenter_distance_index=heliocenter_distance_index)

    #dataset_generator = tf.data.Dataset.from_generator(zarr_generator, output_types=tf.float32, output_shapes=data.chunks)
    number_of_generated_elements = len(parameters)
    dataset_generator = tf.data.Dataset.from_generator(zarr_generator, output_types=tf.float32, output_shapes=(None, number_of_generated_elements))

    logger.info(f"One value from the dataset{dataset_generator.take(1)}")

    first_batch = next(iter(dataset_generator))
    tf.math.reduce_max(first_batch), tf.math.reduce_min(first_batch)

    return dataset_generator, parameter_min, parameter_max

def read_zarr_file(zarr_path, parameters, instruments, year=None, heliocenter_distance=None):
    
        root = zarr.group(zarr_path)

        # You can obtain the information of any hierarchical level in the zarr file by using the info property.
        logger.info(f"Zarr info: {root.info}")

        # You can get the groups stored in the root with the `group_keys` function.
        logger.info(f"Group keys: {list(root.group_keys())}")


        da_data = []
        data = []
        added_instruments = []
        for parameter in parameters:
            instument = instruments[parameter]
            
            if instument not in added_instruments:
                # You can get the keys stored at any particular level with keys. We are accesing here the fields folder at the root level
                logger.info(f"Keys at the {instument} level: {list(root[instument].keys())}")

                # You can get the information also at every level with the info property
                logger.info(f"Group info at the {instument} level: {root[instument].info}")


                if year == None: 
                    year = '2018'
                    data.append(root[instument][str(int(heliocenter_distance*10)/10)])
                    da_data.append(da.from_zarr(data[-1]))

                else:
                    data.append(root[instument][year])
                    da_data.append(da.from_zarr(data[-1]))

                added_instruments.append(instument)
        
        # TODO: fix to accept multiple instruments
        if len(added_instruments) == 1:
            da_data = da_data[0] 
            data = data[0]

        
        
        logger.info(f"Data at level {year}: {data.shape}") 

        data.blocks[0, 0:1]

        logger.info(f"One block of {year}: {data.info}")
        logger.info(f"Description attribute of {year}: {data.attrs['description']}")

        columns = data.attrs['description'].split()

        indices = []
        for parameter in parameters:
            index = columns.index(parameter)
            logger.info(f"Index in description of {parameter}: {index}")
            indices.append(index)

        heliocenter_distance_index = columns.index('sc_pos_HCI_r')
        logger.info(f"Index in description of heliocenter distance: {heliocenter_distance_index}")

        chunks_per_dim = da_data.numblocks[0]
        logger.info(f"chunks_per_dim")

        
        maximum = {}
        minimum = {}

        statistics_df = pd.read_csv("runs/psp_statistics_spc.csv", index_col=0)

        for parameter in parameters: 
            df = statistics_df.loc[statistics_df.index == parameter, :]


            minimum[parameter] = df['p5'].iloc[0]
            maximum[parameter] = df['p95'].iloc[0]

            range = maximum[parameter] - minimum[parameter]

            minimum[parameter] = minimum[parameter] - range * 0.4
            maximum[parameter] = maximum[parameter] + range * 0.4

        min_fill_value = {}
        max_fill_value = {}

        fill_values_df = pd.read_csv("runs/psp_statistics_spc_fill_values.csv", index_col=0)
        for parameter in parameters: 
            df = fill_values_df.loc[fill_values_df.index == parameter, :]

            min_fill_value[parameter] = df['min'].iloc[0]
            max_fill_value[parameter] = df['max'].iloc[0]

        return chunks_per_dim, da_data, indices, minimum, maximum, min_fill_value, max_fill_value, heliocenter_distance_index



def function_zarr_generator(chunks_per_dim, data, indices, min_fill_value = -999.0, max_fill_value = 9.99e+30, heliocenter_distance=None, heliocenter_distance_index=None):
    def zarr_generator():
        for i in np.arange(int(chunks_per_dim)):
            # TODO: use all the datapoints
            #if(i<3):
                tf.print(f"Using chunk {i} of {chunks_per_dim} {i/chunks_per_dim:.2%}")
                data_slice = data.blocks[i]
                for index, min_fill, max_fill in zip(indices, min_fill_value.values(), max_fill_value.values()):
                    min_fill = -999.00 # TODO: this is an error in the data
                    data_slice = data_slice[data_slice[:, index] > min_fill]
                    data_slice = data_slice[data_slice[:, index] < max_fill]
                if(heliocenter_distance != None):
                    au_distance_slice = (data_slice[:, heliocenter_distance_index] / psp_au.AU_DISTANCE) * 10
                    filter = (au_distance_slice >= heliocenter_distance*10) &  (au_distance_slice < (heliocenter_distance+0.1)*10)
                    data_slice = data_slice[filter]
                
                
                yield data_slice[:, indices]
    return zarr_generator