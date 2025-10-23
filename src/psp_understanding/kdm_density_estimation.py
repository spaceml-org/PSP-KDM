
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import numpy as np
import scipy
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

import tensorflow as tf
import tensorflow_probability as tfp

import matplotlib.pyplot as plt
import numpy as np



import hydra

from omegaconf import DictConfig, OmegaConf

from loguru import logger

import hashlib 


from psp_understanding.models.kdm import kdm
from psp_understanding.visualization.plot_cdf import plot_cdf
from psp_understanding.visualization.plot_pdf import plot_pdf
from psp_understanding.visualization.plot_losses import plot_losses
from psp_understanding.visualization.plot_sigma import plot_sigma
from psp_understanding.dataloader.dataloader import dataloader_generator
from psp_understanding.train import train_de

from matplotlib.backends.backend_pdf import PdfPages

from itertools import combinations

def run_experiment(cfg_dict: DictConfig):

    parameter_options = cfg_dict['parameters']
    parameter_dict = cfg_dict['parameters']


    if cfg_dict['type'] == 'joint_distribution':
        parameter_options = combinations(cfg_dict['parameters'].keys(), 2)
        

    for parameters in parameter_options:
        if cfg_dict['type'] == 'univariate_distribution':
            parameters = [parameters]
    

        #cols_hash = hashlib.md5(str(parameters).encode()).hexdigest()[:7]

        raw_run_prefix = f"INST_{cfg_dict['dataset']}_type_{cfg_dict['type']}_parameters_{'_'.join(parameters)}"

        #pdf_file_c =  f"{raw_run_prefix}_{parameter}_yearly_function.pdf"
        #pdf_c = PdfPages('runs/' + pdf_file_c)
        #for year in cfg_dict['years']:
        #    run_experiment_by_type(raw_run_prefix, cfg_dict, parameter, pdf_c, year)
        #pdf_c.close()    

        pdf_file_c =  f"{raw_run_prefix}_heliocentric_distance_function.pdf"
        pdf_c = PdfPages('runs/' + pdf_file_c)
        for heliocenter_distance in np.arange(0, 1, 0.1):
            run_experiment_by_type(raw_run_prefix, cfg_dict, parameters, pdf_c, parameter_dict, year=None, heliocenter_distance=heliocenter_distance, type=cfg_dict['type'])
        pdf_c.close()    



def run_experiment_by_type(raw_run_prefix, cfg_dict, parameters, pdf_c, parameter_dict, year=None, heliocenter_distance=None, type='univariate_distribution'):
    logger.info(f"Running experiment for column {parameters} and type {type}")


    if year != None:
        display_name = f"year: {year}"
        file_name = f"year_{year}"
    else:
        display_name = f"heliocenter_distance: {heliocenter_distance}"
        file_name = f"hd_{heliocenter_distance}"


    run_prefix = f"{raw_run_prefix}_{file_name}"

    zarr_path = cfg_dict['input_file']

    dataset_generator, parameter_min, parameter_max = dataloader_generator(zarr_path=zarr_path, parameters =parameters, instruments=parameter_dict, year=year, heliocenter_distance=heliocenter_distance)

    batch = next(iter(dataset_generator))
    #if batch.shape[0] == 0:
    #    logger.warning(f" There are not data for {heliocenter_distance}")
    #    return

    # # Train KDM
    #
    # Now, we train the KDM model with the data. 
    de_kdm = kdm(dataset_generator, n_comp=int(cfg_dict['model']['n_comp']),  learning_rate=cfg_dict['model']['learning_rate'],
                 sigma=cfg_dict['model']['sigma'],)

    model_file_name = f"runs/{run_prefix}_{type}_model.keras"

    if os.path.exists(model_file_name):
        de_kdm.load_weights(model_file_name)
    else:
        de_kdm, sigmas, losses = train_de(de_kdm, dataset_generator, epochs=5)

        # The training process reorganizes the KDM components to better represent the data distribution. Simultaneously, the model learns the optimal sigma for each component.

        # Plot the evolution of the sigma and the loss
        plot_sigma(sigmas, run_prefix, parameters)
        plot_losses(losses, run_prefix, parameters)

    # From the the resulting KDM model, we can obtain the probability distribution of the data.
    distrib = de_kdm.get_distrib()

    if type == "univariate_distribution":
        univariate_plotting(distrib, parameter_min, parameter_max, pdf_c, run_prefix, parameters, display_name)
    else:
        bivariate_plotting(distrib, parameter_min, parameter_max, pdf_c, run_prefix, parameters, display_name, heliocenter_distance)
        


    de_kdm.save(model_file_name)
    ## We use the obtained probability distribution to calculate the probability density plot.

    #pred_prob = np.exp(distrib.log_prob(next(iter(dataset_generator))))
    #plt.axes(frameon = 0)
    #plt.grid()
    #plt.scatter(x, y, c = pred_prob.reshape([500,300]) , alpha = .2, s = 3, linewidths= 0.0000001)
    #plt.colorbar()
    #plt.title('ARC')

    ##plt.savefig('alldensities_arc.png',dpi = 300)
    #plt.show()

def univariate_plotting(distrib, parameter_min, parameter_max, pdf_c, run_prefix, parameter, display_name):

    # We can get an specific probability distribution for a given point using tensorflow probability and the cdf function
    #x = 400
    #p_gt_x = 1.0 - distrib.cdf(x)
    #p_gt_x

    #x = 450
    #p_gt_x = 1.0 - distrib.cdf(x)
    #p_gt_x

    parameter = parameter[0]
    parameter_min = parameter_min[parameter]
    parameter_max = parameter_max[parameter]
            

    # Grid for CDF plot
    x_grid = tf.linspace(parameter_min - parameter_min*.2, parameter_max + parameter_max *0.2, 500)
    x_grid = tf.expand_dims(x_grid, 1)
    x_grid = tf.cast(x_grid, tf.float32)
    cdf_vals = distrib.cdf(x_grid)

    fig = plot_cdf(x_grid, cdf_vals, run_prefix, parameter, display_name)

    pdf_c.savefig(fig, bbox_inches='tight', dpi=200)
    plt.close(fig)


    # Grid for CDF plot
    x_grid = tf.linspace(parameter_min - parameter_min*.2, parameter_max + parameter_max * 0.2, 500)
    x_grid = tf.expand_dims(x_grid, 1)
    x_grid = tf.cast(x_grid, tf.float32)
    pdf_vals = distrib.prob(x_grid)

    fig = plot_pdf(x_grid, pdf_vals, run_prefix, parameter, display_name)

    pdf_c.savefig(fig, bbox_inches='tight', dpi=200)
    plt.close(fig)


def bivariate_plotting(distrib, parameter_min, parameter_max, pdf_c, run_prefix, parameter, display_name, heliocenter_distance):

    
    x = 400
    p_gt_x = 1.0 - distrib.cdf(x)
    p_gt_x
    x = 450
    p_gt_x = 1.0 - distrib.cdf(x)
    p_gt_x

    

    x, y = np.mgrid[parameter_min[parameter[0]]:parameter_max[parameter[0]]:(parameter_max[parameter[0]]-parameter_min[parameter[0]])/300,parameter_min[parameter[1]]:parameter_max[parameter[1]]:(parameter_max[parameter[1]]-parameter_min[parameter[1]])/300]
    pos = np.dstack((x, y))
    X_plot = pos.reshape([-1, 2])
    x.shape

    # Grid for CDF plot
    cdf_vals = distrib.cdf(X_plot)
    fig = plt.figure(figsize=(6,6))
    plt.rcParams["figure.figsize"] = (20*0.25,15*0.25)
    plt.axes(frameon = 0)
    plt.grid()
    plt.scatter(x, y, c = cdf_vals.numpy().reshape(x.shape) , alpha = .2, s = 3, linewidths= 0.0000001)
    plt.colorbar()
    plt.title(f"CDF for {display_name}")
    plt.savefig(f"runs/{run_prefix}_cdf.png")

    plt.show()

    # Grid for PDF plot
    pdf_vals = distrib.prob(X_plot)
    fig = plt.figure(figsize=(6,6))
    plt.rcParams["figure.figsize"] = (20*0.25,15*0.25)
    plt.axes(frameon = 0)
    plt.grid()
    plt.scatter(x, y, c = pdf_vals.numpy().reshape(x.shape) , alpha = .2, s = 3, linewidths= 0.0000001)
    plt.colorbar()
    plt.title(f"PDF for {display_name}")

    plt.savefig(f"runs/{run_prefix}_pdf.png")

    pdf_c.savefig(fig, bbox_inches='tight', dpi=200)
    plt.close(fig)

    

    # Step 2: Evaluate PDF on a grid
    grid_size = 300
    xlin = np.linspace(parameter_min[parameter[0]], parameter_max[parameter[0]], grid_size)
    ylin = np.linspace(parameter_min[parameter[1]], parameter_max[parameter[1]], grid_size)
    X, Y = np.meshgrid(xlin, ylin)
    xy = np.stack([X.ravel(), Y.ravel()], axis=-1)

    pdf_vals = distrib.prob(xy).numpy().reshape(grid_size, grid_size)

    # Step 3: Plot samples + contour lines
    fig = plt.figure(figsize=(6,6))
    #plt.scatter(x, y, alpha=0.3, s=5)
    plt.contourf(X, Y, pdf_vals, levels=100, cmap='Blues')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(f'Density Contours of Joint Distribution {heliocenter_distance}-{heliocenter_distance+0.1:0.1F} AU')

    plt.savefig(f"runs/{run_prefix}_joint_distribution.png")

    pdf_c.savefig(fig, bbox_inches='tight', dpi=200)
    plt.close(fig)

    

@hydra.main(version_base=None, config_path="../../conf", config_name="defaults")
def main(cfg: DictConfig):
    logger.info(OmegaConf.to_yaml(cfg))
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    logger.info("Starting experiment...")
    logger.info(f"Experiment parameters: {cfg_dict}")

    run_experiment(cfg_dict)

    return 0.0


if __name__ == "__main__":
    main()
    
