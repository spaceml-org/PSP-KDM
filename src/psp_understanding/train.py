import kdm
from kdm.models import KDMDenEstModel
import numpy as np

import keras
from keras import optimizers
from keras import losses
from keras import metrics
from keras.callbacks import ModelCheckpoint

import tensorflow as tf
import tensorflow_probability as tfp


def train_de(
            kdmdensity,
            dataset_generator,
            batch_size=256,
            epochs=10):

    # Train the KDM density model
    sigmas = []
    losses = []
    for i in range(epochs):
        history = kdmdensity.fit(dataset_generator,
                        epochs=1, batch_size=batch_size, verbose=0)
        sigmas.append(kdmdensity.kdmproj.kernel.sigma.numpy())
        losses.append(history.history['loss'][0])

    ## Plot the final position of the KDM components
    #centroids = kdmdensity.kdmproj.c_x.numpy()
    #plt.scatter(centroids[:, 0], centroids[:, 1])
    #plt.show()
    
    return kdmdensity, sigmas , losses