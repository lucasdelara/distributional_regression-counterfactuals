import torch
import random

import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss, mean_squared_error

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TABLEAU_COLORS
from scipy.stats import laplace

from utils.distributional_regression import *
from utils.data import *
from utils.basics import *

# Input parameter of the script: the number of training samples
n_samples = 5000

# Reproducibility
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

# Setup
n_datasets = 10
quantiles = [0.05,0.25,0.5,0.75,0.95]
colors = list(TABLEAU_COLORS.keys())[:len(quantiles)]
# Parameters varying across DR models
DR_param_grid = {'U+RBF' : ['Uniform', gaussian_kernel()],
                 'U+RQ' : ['Uniform', rational_quadratic_kernel()],
                 'N+RBF' : ['Gaussian', gaussian_kernel()],
                 'N+RQ' : ['Gaussian', rational_quadratic_kernel()]}
## Parameters common to all GBR models
gbr_common_params = dict(learning_rate=0.05,n_estimators=200,max_depth=2,min_samples_leaf=5,min_samples_split=20,)

# Train all models
DR_models = {(i,config) : None for i in range(n_datasets) for config in DR_param_grid.keys()}
GBR_models = {(i,quantile) : None for i in range(n_datasets) for quantile in quantiles}
for i in range(n_datasets):
    # Generate a new dataset
    dataset = ToyDataSet(n_samples=n_samples)
    x_train, y_train = dataset[:,:]
    # Train the distributional regression models. They are the same for the three quantiles.
    for config, params in DR_param_grid.items(): 
        DR_model = distributional_regression_model(n_inputs=1,n_layers=4,hidden_size=64,input_noise=params[0])
        DR_model.optimize(dataset=dataset, kernel=params[1], epochs=40, batch_size=64, lr=1e-4, scale=True) #epoch=40
        DR_models[(i,config)] = DR_model
    # Train the GBR models
    gbr_models = []
    for quantile in quantiles:
        # Train the regression model
        gbr = GradientBoostingRegressor(loss="quantile", alpha=quantile, **gbr_common_params)
        gbr.fit(x_train, y_train.ravel())
        GBR_models[(i,quantile)] = gbr

# Test all models on the data
pinball_losses = {config : np.zeros((n_datasets,len(quantiles))) for config in DR_param_grid.keys()}
pinball_losses['GBR'] = np.zeros((n_datasets,len(quantiles)))
pinball_losses['True'] = np.zeros((n_datasets,len(quantiles)))
# Generate test data
dataset = ToyDataSet(n_samples=n_samples)
x_test, y_test = dataset[:,:]
for i in range(n_datasets):
    for j in range(len(quantiles)):
        # Test the DR models
        e_j = quantiles[j]*torch.ones_like(x_test)
        for config in DR_param_grid.keys():
            if config[0]=='N':
                e = uniform_to_normal(e_j)
            else:
                e = e_j
            DR_model = DR_models[(i,config)]
            y_pred = DR_model.det_forward(e,x_test,rescale=True).detach()
            pinball_losses[config][i,j] = mean_pinball_loss(y_test, y_pred, alpha=quantiles[j])
        # Test the GBR models
        gbr = GBR_models[(i,quantiles[j])]
        y_pred = gbr.predict(x_test)
        pinball_losses['GBR'][i,j] = mean_pinball_loss(y_test, y_pred, alpha=quantiles[j])
        # Test the true functions
        y_true = mean_signal(x_test[:,0])+laplace.ppf(quantiles[j])
        pinball_losses['True'][i,j] = mean_pinball_loss(y_test, y_true, alpha=quantiles[j])

# Store the test metrics
## Means
df = pd.DataFrame(columns=quantiles, index=pinball_losses.keys())
for model_name in df.index:
    df.loc[model_name] = np.mean(pinball_losses[model_name],axis=0)
df['Avg'] = df.mean(axis=1)
df = df.round(3)
df.to_csv(f'outputs/graphics/toy_quantile_regression/toy_quantile_pinball-means_n{n_samples}.csv')
## Standard deviations
df = pd.DataFrame(columns=quantiles, index=pinball_losses.keys())
for model_name in df.index:
    df.loc[model_name] = np.std(pinball_losses[model_name],axis=0)
df['Avg'] = df.mean(axis=1)
df = df.round(3)
df.to_csv(f'outputs/graphics/toy_quantile_regression/toy_quantile_pinball-stds_n{n_samples}.csv')

# Compare models with the true curves on a data-agnostic grid
n_steps = 50
x_grid = torch.linspace(start=0, end=10, steps=n_steps).reshape(-1,1)
## Comparison metrics
mean_squared_errors = {config : np.zeros((n_datasets,len(quantiles))) for config in DR_param_grid.keys()}
mean_squared_errors['GBR'] = np.zeros((n_datasets,len(quantiles)))
for j in range(len(quantiles)):
    y_true = mean_signal(x_grid[:,0])+laplace.ppf(quantiles[j])
    for i in range(n_datasets):
        # Test the DR models
        e_j = quantiles[j]*torch.ones_like(x_grid)
        for config in DR_param_grid.keys():
            if config[0]=='N':
                e = uniform_to_normal(e_j)
            else:
                e = e_j
            DR_model = DR_models[(i,config)]
            y_pred = DR_model.det_forward(e,x_grid,rescale=True).detach()
            mean_squared_errors[config][i,j] = mean_squared_error(y_true, y_pred)
        # Test the GBR models
        gbr = GBR_models[(i,quantiles[j])]
        y_pred = gbr.predict(x_grid)
        mean_squared_errors['GBR'][i,j] = mean_squared_error(y_true, y_pred)

# Store the comparison metrics
## Means
df = pd.DataFrame(columns=quantiles, index=mean_squared_errors.keys())
for model_name in df.index:
    df.loc[model_name] = np.mean(mean_squared_errors[model_name],axis=0)
df['Avg'] = df.mean(axis=1)
df = df.round(3)
df.to_csv(f'outputs/graphics/toy_quantile_regression/toy_quantile_mse-means_n{n_samples}.csv')
## Standard deviations
df = pd.DataFrame(columns=quantiles, index=mean_squared_errors.keys())
for model_name in df.index:
    df.loc[model_name] = np.std(mean_squared_errors[model_name],axis=0)
df['Avg'] = df.mean(axis=1)
df = df.round(3)
df.to_csv(f'outputs/graphics/toy_quantile_regression/toy_quantile_mse-stds_n{n_samples}.csv')

# Visualize means+variability
path = f"outputs/graphics/toy_quantile_regression/toy_mean_quantiles_curves_n{n_samples}.png"
fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(9, 8))
fig_pos = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)]
# DR models
for k, config in enumerate(DR_param_grid.keys()):
    row, col = fig_pos[k]
    for j in range(len(quantiles)):
        e_j = quantiles[j]*torch.ones_like(x_grid)
        if config[0]=='N':
            e = uniform_to_normal(e_j)
        else:
            e = e_j
        i_curves = [DR_models[(i,config)].det_forward(e,x_grid,rescale=True).detach()[:,0] for i in range(n_datasets)]
        mean_effect = np.mean(i_curves, axis=0)
        std_effect = np.std(i_curves,axis=0)
        axs[row,col].scatter(x_grid[:,0], mean_effect, alpha=1, s=0.5, marker='*', label="$q=${}".format(quantiles[j]), color=colors[j])
        axs[row,col].fill_between(x_grid[:,0], mean_effect+0.5*std_effect,mean_effect-0.5*std_effect,alpha=0.2,color=colors[j])
        axs[row,col].set_title(f"Distributional regression {config}")
# GBR models
k += 1
row, col = fig_pos[k]
for j in range(len(quantiles)):
    i_curves = [GBR_models[(i,quantiles[j])].predict(x_grid) for i in range(n_datasets)]
    mean_effect = np.mean(i_curves, axis=0)
    std_effect = np.std(i_curves,axis=0)
    axs[row,col].scatter(x_grid[:,0], mean_effect, alpha=1, s=0.5, marker='*', label="$q=${}".format(quantiles[j]), color=colors[j])
    axs[row,col].fill_between(x_grid[:,0], mean_effect+0.5*std_effect,mean_effect-0.5*std_effect,alpha=0.2,color=colors[j])
    axs[row,col].set_title("Gradient Boosting")
# True curves
k += 1
row, col = fig_pos[k]
for j in range(len(quantiles)):
    y_true = mean_signal(x_grid[:,0])+laplace.ppf(quantiles[j])
    axs[row,col].scatter(x_grid[:,0], y_true, alpha=1, s=0.5, marker='*', label="$q=${}".format(quantiles[j]), color=colors[j])
    axs[row,col].set_title("True curves")
# Add data in the background and place legends
for row in range(axs.shape[0]):
    for col in range(axs.shape[1]):
        axs[row,col].scatter(x_test, y_test, alpha=0.005, color='grey')
        axs[row,col].set_xlabel('$x$')
        axs[row,col].set_ylabel('$y$')
        axs[row,col].set_xlim(0,10)
        axs[row,col].set_ylim(-5,19)
leg = axs[row,col].legend()
for lh in leg.legend_handles:
    lh.set_alpha(1)
    lh._sizes = [8]
fig.tight_layout()
plt.savefig(path)
plt.close()

# Visualize single curves
path = f"outputs/graphics/toy_quantile_regression/toy_single_quantiles_curves_n{n_samples}.png"
fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(9, 8))
# DR models
for k, config in enumerate(DR_param_grid.keys()):
    row, col = fig_pos[k]
    for j in range(len(quantiles)):
        e_j = quantiles[j]*torch.ones_like(x_grid)
        if config[0]=='N':
            e = uniform_to_normal(e_j)
        else:
            e = e_j
        y_pred = DR_models[(n_datasets-1,config)].det_forward(e,x_grid,rescale=True).detach()
        axs[row,col].scatter(x_grid[:,0], y_pred[:,0], alpha=1, s=0.5, marker='*', label="$q=${}".format(quantiles[j]), color=colors[j])
        axs[row,col].set_title(f"Distributional regression {config}")
# GBR models
k += 1
row, col = fig_pos[k]
for j in range(len(quantiles)):
    y_pred = GBR_models[(n_datasets-1,quantiles[j])].predict(x_grid)
    axs[row,col].scatter(x_grid[:,0], y_pred, alpha=1, s=0.5, marker='*', label="$q=${}".format(quantiles[j]), color=colors[j])
    axs[row,col].set_title("Gradient Boosting")
# True curves
k += 1
row, col = fig_pos[k]
for j in range(len(quantiles)):
    y_true = mean_signal(x_grid[:,0])+laplace.ppf(quantiles[j])
    axs[row,col].scatter(x_grid[:,0], y_true, alpha=1, s=0.5, marker='*', label="$q=${}".format(quantiles[j]), color=colors[j])
    axs[row,col].set_title("True curves")
# Add data in the background and place legends
for row in range(axs.shape[0]):
    for col in range(axs.shape[1]):
        axs[row,col].scatter(x_test, y_test, alpha=0.005, color='grey')
        axs[row,col].set_xlabel('$x$')
        axs[row,col].set_ylabel('$y$')
        axs[row,col].set_xlim(0,10)
        axs[row,col].set_ylim(-5,19)
leg = axs[row,col].legend()
for lh in leg.legend_handles:
    lh.set_alpha(1)
    lh._sizes = [8]
fig.tight_layout()
plt.savefig(path)
plt.close()
