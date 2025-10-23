import kdm
from kdm.models import KDMDenEstModel
import numpy as np

import keras

import tensorflow as tf
import tensorflow_probability as tfp


def kdm(dataset_generator,
            sigma=0.1,
            n_comp=20,
            learning_rate=1e-3):

    batch = next(iter(dataset_generator))
    dim_x = batch.shape[-1]

    # Create the KDM density model
    kdmdensity = KDMDenEstModel(
                                dim_x=dim_x,
                                sigma=sigma,
                                n_comp=n_comp)
    
    # Initialize train density matrix component
    idx = np.random.randint(batch.shape[0], size=n_comp)
    kdmdensity.init_components(tf.gather(batch, idx), init_sigma=True, sigma_mult=0.05)
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    kdmdensity.compile(optimizer=optimizer)
    kdmdensity.build(batch.shape)
    
    ## Plot the initial position of the KDM components
    #centroids = kdmdensity.kdmproj.c_x.numpy()
    #plt.scatter(centroids[:, 0], centroids[:, 1])
    #plt.show()
    return kdmdensity