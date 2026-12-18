import torch

import numpy as np

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss
from utils.data import normal_to_uniform, StandardScaler
from utils.metrics import *
from utils.kernels import *

# Linear-interpolation strategy

def make_interpolated_model(models, e_grid):

    e_grid = np.asarray(e_grid)
    m = len(e_grid)

    def predict(e, x):
        e = np.asarray(e)
        x = np.asarray(x)

        if e.ndim==2:
            if e.shape[1] != 1:
                raise ValueError("e must have 1 column")
            e = e.ravel()

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        if x.ndim != 2 or x.shape[0] != len(e):
            raise ValueError("x and e must have the same number of rows")

        n = len(e)

        # Identification of the bounding models
        idx = np.clip(np.searchsorted(e_grid, e), 1, m - 1)
        j0 = idx - 1
        j1 = idx

        # Interpolation weights
        alpha = (e - e_grid[j0]) / (e_grid[j1] - e_grid[j0])

        # Storing predictions
        f0 = np.empty(n)
        f1 = np.empty(n)

        # Grouping observations by models
        model_idx = np.concatenate((j0, j1))
        obs_idx = np.concatenate((np.arange(n), np.arange(n)))
        side = np.concatenate((
            np.zeros(n, dtype=bool),
            np.ones(n, dtype=bool)
        ))

        # Sorting by model indices
        order = np.argsort(model_idx)
        model_idx = model_idx[order]
        obs_idx = obs_idx[order]
        side = side[order]

        # Start-end of groups
        starts = np.r_[0, np.flatnonzero(np.diff(model_idx)) + 1]
        ends = np.r_[starts[1:], 2*n]

        # Only one predict per model
        for start, end in zip(starts, ends):
            j = model_idx[start]

            obs = obs_idx[start:end]
            is_right = side[start:end]

            pred = np.asarray(models[j].predict(x[obs, :])).reshape(-1)

            # n first positions correspond to the left bounds
            f0[obs[~is_right]] = pred[~is_right]
            f1[obs[is_right]] = pred[is_right]
        
        f = (1 - alpha) * f0 + alpha * f1

        return f.reshape(-1,1)

    return predict

gbr_common_params = dict(learning_rate=0.05,n_estimators=200,max_depth=2,min_samples_leaf=5,min_samples_split=20,)

class approximate_distributional_regression_model:

    def __init__(self, n_steps, params=gbr_common_params, input_noise='Gaussian'):
        self.n_steps = n_steps
        self.input_noise = input_noise
        self.quantiles = np.linspace(0.05, 0.95, n_steps)
        self.quantile_regressors = [GradientBoostingRegressor(loss="quantile", alpha=quantile, **params) for quantile in self.quantiles]
        self.predict = make_interpolated_model(self.quantile_regressors, self.quantiles)
        self.output_scaler = None
        self.score_function = MMD_loss(RBF_plus_RQ_kernel())
    
    def det_forward(self,e,x,rescale=True):
        if self.input_noise=="Gaussian":
            e = normal_to_uniform(e)
        outputs = self.predict(e,x)
        if not rescale: # In contrast to standard DR, the outputs are naturally at the data scale.
            outputs = self.output_scaler.transform(outputs)
        return torch.tensor(outputs)
    
    def sto_forward(self,x,rescale=True):
        e = torch.rand(size=(x.shape[0],)) 
        outputs = self.predict(e,x)
        if not rescale:
            outputs = self.output_scaler.transform(outputs)
        return torch.tensor(outputs)
    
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
        eye = torch.ones((n_sample,1))
        x_repeated = torch.kron(x,eye)
        e = torch.rand(size=(len(x_repeated),))
        outputs = self.predict(e,x_repeated)
        if not rescale:
            outputs = self.output_scaler.transform(outputs)
        outputs = outputs.reshape(len(x),n_sample)
        return torch.tensor(outputs)
    
    def optimize(self, dataset):
        X, y = dataset[:,:]
        # The first part of the fit only serves for comparison with standard DR and evaluation
        self.output_scaler = StandardScaler()
        self.output_scaler.fit(y.ravel())
        self.score_function.median_heuristic(y.reshape(-1,1))
        # The second part actually optimizes the model
        for model in self.quantile_regressors:
            model.fit(X, y.ravel())
        self.predict = make_interpolated_model(self.quantile_regressors, self.quantiles)
    
    def score(self,x,y,repeats=10):
        if self.output_scaler is None:
            raise ValueError('Model must be fitted once first.')
        scores = [self.score_function.score(self,x,y) for r in range(repeats)]
        return np.mean(scores), np.std(scores)
    
    def score_2(self,x,y,q_grid=np.linspace(0.01,0.99,10)):
        scores = []
        for q in q_grid:
            e = q*torch.ones_like(x)
            y_pred = self.predict(e,x)
            scores.append(mean_pinball_loss(y, y_pred, alpha=q))
        return np.mean(scores), np.std(scores)
