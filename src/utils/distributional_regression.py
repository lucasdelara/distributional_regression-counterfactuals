import torch
import copy

import numpy as np
import matplotlib.pyplot as plt

from itertools import product
from torch.utils.data import DataLoader

from utils.kernels import *
from utils.neural_networks import * 
from utils.data import *
from utils.basics import *
from utils.metrics import *

## EXPERIMENTAL
from sklearn.metrics import mean_pinball_loss


class NOTNEEDED_distributional_regression_model:

    def init(self, input_noise="Gaussian", eval_kernel=RBF_plus_RQ_kernel()):
        self.input_scaler = None
        self.output_scaler = None
        self.score_function = MMD_loss(eval_kernel)
        self.input_noise = input_noise
      
    def det_forward(self,e,x,rescale=True):
        raise NotImplementedError
      
    def sto_forward(self,x,rescale=True):
        raise NotImplementedError
    
    def sample(self,x,n_sample,rescale=True):
        raise NotImplementedError
    
    def optimize(self,x,y):
        raise NotImplementedError
    
    def score(self,x,y,repeats=10):
        raise NotImplementedError

# Distributional regression model
class distributional_regression_model:

    def __init__(self,n_inputs,n_layers=1,hidden_size=128,monotonic=True,input_noise="Gaussian"):
        """
        Initialize a distributional regression model

        Parameters:
        - n_inputs: int, dimension of the x-input (without the noise input)
        - n_layers: int, number of hidden layers in the neural network.
        - hidden_size: int, dimension of the hidden layers in the neural network.
        - monotonic: boolean, whether the model is increasing in the noise input.
        - scalers: list, scalers to normalize the inputs and the outputs.
        - input_noise: "Gaussian" or "Uniform", distribution of the noise input.
        """
        if monotonic:
            monotonicity_indicator = torch.zeros((n_inputs+1,))
            monotonicity_indicator[0] = 1
            network = MonoNet(n_inputs=n_inputs+1,n_layers=n_layers,hidden_size=hidden_size,monotonicity_indicator=monotonicity_indicator)
        else:
            network = Net(n_inputs=n_inputs+1,layers=n_layers,hidden_size=hidden_size)
        self.network = network
        self.input_scaler = None
        self.output_scaler = None
        self.input_noise = input_noise
        self.score_function = MMD_loss(RBF_plus_RQ_kernel())
    
    def det_forward(self,e,x,rescale=True):
        if self.input_scaler is None or self.output_scaler is None:
            raise ValueError('Model must be fitted once first.')
        x = self.input_scaler.transform(x)
        inputs = torch.hstack([e,x])
        outputs = self.network(inputs)
        if rescale:
          outputs = self.output_scaler.inv_transform(outputs)
        return outputs
    
    def sto_forward(self,x,rescale=True):
        if self.input_scaler is None or self.output_scaler is None:
            raise ValueError('Model must be fitted once first.')
        if self.input_noise == "Gaussian":
            e = torch.normal(mean=0,std=1,size=(x.shape[0],1))
        else:
            e = torch.rand(size=(x.shape[0],1)) 
        x = self.input_scaler.transform(x)
        inputs = torch.hstack([e,x])
        outputs = self.network(inputs)
        if rescale:
          outputs = self.output_scaler.inv_transform(outputs)
        return outputs
    
    def sample(self,x,n_sample,rescale=True):
        """
        Draw a sample from Y|X=x

        Inputs:
        - x: (n x d) torch.tensor, list of points at which samples are drawn
        - n_samples: int, number of samples to draw at each x-point

        Output:
        - y: (n x n_samples) torch.tensor 
        """
        # If scalers are stored, then automatically scales the input
        if self.input_scaler is None or self.output_scaler is None:
            raise ValueError('Model must be fitted once first.')
        x = self.input_scaler.transform(x)
        eye = torch.ones((n_sample,1))
        x_repeated = torch.kron(x,eye)
        if self.input_noise == "Gaussian":
          e = torch.normal(mean=0,std=1,size=(len(x_repeated),1))
        else:
          e = torch.rand(size=(len(x_repeated),1))
        inputs = torch.hstack([e,x_repeated])
        outputs = self.network(inputs)
        # If demanded, then rescales the output
        if rescale:
          outputs = self.output_scaler.inv_transform(outputs)
        return outputs.reshape(len(x),n_sample)
    
    def optimize(self,dataset,kernel=rational_quadratic_kernel(),epochs=40,batch_size=64,lr=1e-3,show=False):
        """
        Train the model on a datatset.

        Parameters:
        - dataset: DataSet, training data X,Y.
        - epochs: int, number of learning steps involving the whole training set.
        - batch_size: int, number of samples in the mini batches.
        - lr: float, learning rate.
        - show: boolean, whether to show the learning curve
        """
        # Load train data
        dataloader = DataLoader(dataset, batch_size=batch_size,shuffle=True)

        # Optimizer
        optimizer = torch.optim.Adam(self.network.parameters(),lr=lr)

        # Initialization
        X,Y=dataset[:][:]
        # Scale the data
        self.input_scaler = StandardScaler()
        self.output_scaler = StandardScaler()
        X = self.input_scaler.fit_transform(X)
        Y = self.output_scaler.fit_transform(Y)
        # Set up the bandwidth of the MMD
        self.loss_function = MMD_loss(kernel)
        self.loss_function.median_heuristic(Y,subsamples=1e4)
        self.score_function.kernel.lengthscale = self.loss_function.kernel.lengthscale
        # Compute the initial loss
        idx = get_subsample_index(X,subsamples=1000)
        X, Y = X[idx], Y[idx]
        loss = self.loss_function(self,X,Y)
        list_epoch = [0]
        list_loss = [loss.detach().numpy()]
        best_network = copy.deepcopy(self.network)
        best_loss_value = list_loss[-1]
        print(f"Epoch 0/{epochs}, Loss: {loss.detach().numpy()}")

        #Traing loop
        for epoch in range(1,epochs+1):
            for i, (x,y) in enumerate(dataloader):
                y = self.output_scaler.transform(y) # The output data is scaled for training purposes
                #Generator update
                loss = self.loss_function(self,x,y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_value = loss.detach().numpy()

            # At the end of one epoch
            if loss_value < best_loss_value:
                best_network = copy.deepcopy(self.network)
                best_loss_value = loss_value
            list_loss.append(loss_value)
            list_epoch.append(epoch)
            if epoch % 20 == 0:
                print(f"Epoch {epoch}/{epochs}, Loss: {loss.detach().numpy()}")

        # At the end of all epoches
        if show:
            plt.plot(list_epoch,list_loss)
            plt.plot(list_epoch,np.zeros_like(list_epoch),color='red')
            plt.xlabel("Training steps")
            plt.ylabel("Training loss")
            plt.show()

        print(f"Best loss value: {best_loss_value}")
        self.network = best_network
        self.network.eval()
    
    def score(self,x,y,repeats=10):
        if self.loss_function is None:
            raise ValueError('Model must be fitted once first.')
        scores = [self.score_function.score(self,x,y) for r in range(repeats)]
        return np.mean(scores), np.std(scores)
    
    def score_2(self,x,y,q_grid=np.linspace(0.01,0.99,10)):
        scores = []
        for q in q_grid:
            e = q*torch.ones_like(x)
            if self.input_noise == "Gaussian":
                e = uniform_to_normal(e)
            y_pred = self.det_forward(e,x,rescale=True).detach()
            scores.append(mean_pinball_loss(y, y_pred, alpha=q))
        return np.mean(scores), np.std(scores)
    

def grid_search(model_class, train_dataset, val_dataset, param_grid, verbose=True):
    """
    Exhaustive grid search over model and optimization hyperparameters.

    Parameters
    ----------
    model_class : class
        Predictive model class to instantiate.
    train_dataset : tuple
        Training dataset (X_train, y_train).
    val_dataset : tuple
        Validation dataset (X_val, y_val).
    param_grid : dict
        Dictionary containing two sub-dictionaries:
        - model_params: model initialization parameters.
        - optim_params: optimization parameters.
    verbose : bool, default=True
        Whether to display progress and validation scores.

    Returns
    -------
    best_model : object
        Trained model with the best validation score.
    best_params : dict
        Parameter combination associated with the best model.
    best_score : float
        Best validation score obtained.
    """

    model_params_grid = param_grid["model_params"]
    optim_params_grid = param_grid["optim_params"]

    # Generate all parameter combinations
    model_keys = list(model_params_grid.keys())
    optim_keys = list(optim_params_grid.keys())

    model_combinations = list(product(*model_params_grid.values()))
    optim_combinations = list(product(*optim_params_grid.values()))

    total_combinations = len(model_combinations) * len(optim_combinations)

    best_model = None
    best_params = None
    best_score = float("inf")

    X_val, y_val = val_dataset[:,:]

    # Explore all parameter combinations
    iteration = 0

    for model_values in model_combinations:
        model_params = dict(zip(model_keys, model_values))

        for optim_values in optim_combinations:
            optim_params = dict(zip(optim_keys, optim_values))
            iteration += 1

            # Initialize model
            model = model_class(**model_params)

            # Train model
            model.optimize(train_dataset, **optim_params)

            # Evaluate model
            score, std = model.score_2(X_val, y_val)

            # Update best model
            if score < best_score:
                best_score = score
                best_std = std
                best_model = model
                best_params = {
                    "model_params": model_params.copy(),
                    "optim_params": optim_params.copy()
                }

            if verbose:
                print(
                    f"[{iteration}/{total_combinations}] "
                    f"Model params: {model_params} | "
                    f"Optim params: {optim_params} | "
                    f"Validation score: {score:.6f} | "
                    f"Best score: {best_score:.6f}"
                )

    if verbose:
        print("\nGrid search completed.")
        print(f"Best validation score: {best_score:.6f}")
        print(f"Best parameters: {best_params}")

    return best_model, best_params, best_score, best_std

