import os
import torch
import random

import numpy as np
import matplotlib.pyplot as plt

from torch.distributions.multivariate_normal import MultivariateNormal
from sklearn.metrics import mean_squared_error

from utils.distributional_regression import *
from utils.approximate_distributional_regression import *
from utils.kernels import *
from utils.data import *
from utils.basics import *

# FUNCTIONS
## Evaluations
def eval0_train_validate_and_evaluate(model,model_params,optim_params,train_dataset,val_dataset,test_dataset,score_path, param_path):
    param_grid = {"model_params" : model_params, "optim_params" : optim_params}
    DR_model, best_params, best_score, best_std = grid_search(model, train_dataset, val_dataset, param_grid, verbose=True)
    x_train, y_train = train_dataset[:,:]
    x_test, y_test = test_dataset[:,:]
    scores = [f'Training score: {DR_model.score(x_train,y_train)}',
              '\n',
              f'Validation score: {best_score,best_std}',
              '\n',
              f'Testing score: {DR_model.score(x_test,y_test)}']
    with open(score_path, 'w') as f:
        f.writelines(scores)
    with open(param_path, 'w') as f:
        f.write(str(best_params))
    return DR_model, best_params

def eval1_joint_distribution(DR_model, dataset, path):
    x_test, y_test = dataset[:,:]
    # Ev 1: Ability to generate the joint distribution
    generated_y = DR_model.sto_forward(x_test, rescale=True).detach()
    plt.scatter(x_test[:,0], y_test[:,0], alpha=0.5, label="True samples")
    plt.scatter(x_test[:,0], generated_y[:,0], alpha=0.2, label="Generated samples")
    plt.xlabel("$x$")
    plt.ylabel("$y$")
    leg = plt.legend()
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    plt.title("$P_{\mathtt{x,y}}$")
    plt.savefig(path)
    plt.close()

def eval2_conditional_distribution(DR_model, dataset, cond_path, hist_path):
    x_test, y_test = dataset[:,:]
    # Ex 2: Ability to generate the conditional distribution for x=5
    x = torch.tensor([5.0])
    generated_y = DR_model.sample(x,1000, rescale=True).detach() # GERER LE DETACH AVEC ADR

    # From above
    plt.scatter(x_test, y_test, alpha=0.5, label="True samples")
    plt.scatter(x*torch.ones((1000,1)), generated_y[0], alpha=0.5, label="Generated samples at $x=5$")
    plt.xlabel("$x$")
    plt.ylabel("$y$")
    leg = plt.legend()
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    plt.savefig(cond_path)
    plt.close()

    # Histogram
    mean = mean_signal(5)
    bins = 20
    out = torch.histogram(generated_y, bins=bins, density=True)
    hist = out.hist
    bin_edges = out.bin_edges
    bin_coord = hist_coord(bin_edges)
    x2_axis = torch.linspace(-10 + mean,10 + mean,100)
    true_curve = (1/(np.sqrt(2*np.pi)))*np.exp(-(x2_axis-mean)**2/2)

    
    plt.bar(bin_coord, hist, label="Estimated density", color="orange", align='center')
    plt.plot(x2_axis, true_curve, alpha=0.8, label="True density", color='blue')
    plt.xlabel("$y$")
    plt.ylabel("$Density$")
    leg = plt.legend()
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    plt.title("$P_{\mathtt{y}|\mathtt{x}}(\cdot|x)$ at $x=5$")
    plt.savefig(hist_path)
    plt.close()

def eval3_x_functions(DR_model, dataset, path):
    x_test, y_test = dataset[:,:]
    # Ev 3: Plotting as a function of x for a single e
    e0 = torch.zeros_like(x_test)
    generated_y0 = DR_model.det_forward(e0,x_test,rescale=True).detach()
    em = -0.5*torch.ones_like(x_test)
    generated_ym = DR_model.det_forward(em,x_test,rescale=True).detach()
    ep = torch.ones_like(x_test)
    generated_yp = DR_model.det_forward(ep,x_test,rescale=True).detach()

    plt.scatter(x_test, y_test, alpha=0.5, label="True samples")
    plt.scatter(x_test[:,0], generated_yp[:,0], alpha=0.5, s=0.5, color="purple", label="Generated samples for $e=1$")
    plt.scatter(x_test[:,0], generated_y0[:,0], alpha=0.5, s=0.5, color="red", label="Generated samples for $e=0$")
    plt.scatter(x_test[:,0], generated_ym[:,0], alpha=0.5, s=0.5, color="pink", label="Generated samples for $e=-0.5$")
    plt.xlabel("$x$")
    plt.ylabel("$y$")
    leg = plt.legend()
    for lh in leg.legend_handles:
        lh.set_alpha(1)
        lh._sizes = [8]
    plt.title("Deterministic curves")
    plt.savefig(path)
    plt.close()

def eval4_e_functions(DR_model, dataset, path):
    x_test, y_test = dataset[:,:]
    ## Ev 4: Plotting as a function of e for x=5
    e_grid = torch.linspace(start=-5, end=5, steps=100).reshape(-1,1)
    x_val = 5.0*torch.ones_like(e_grid)

    generated_y = DR_model.det_forward(e_grid,x_val,rescale=True).detach()
    expected_y = mean_signal(5.0) + normal_to_laplace(e_grid)
    mse = mean_squared_error(generated_y,expected_y)

    plt.plot(e_grid,generated_y, label="$\hat{\psi}^{\mathcal{C}}_{\mathtt{y}}(\cdot|x)$")
    plt.plot(e_grid,expected_y, label="$\psi^{\mathcal{C}}_{\mathtt{y}}(\cdot|x)$")
    plt.xlabel("Input noise $e$")
    plt.ylabel("Output $y$")
    leg = plt.legend()
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    plt.title(f'Increasing transport at $x=5$ (MSE={mse:.2f})')
    plt.savefig(path)
    plt.close()

### Intervention
def phi(x):
    return torch.min(x+1,10*torch.ones_like(x))
### Causal effect
def phi_effect(DR_model, x,n_samples=2000):
    y = DR_model.sample(x,n_samples,rescale=True).detach()
    y_phi = DR_model.sample(phi(x),n_samples,rescale=True).detach()
    return (y_phi - y).mean(dim=1), (y_phi - y).std(dim=1)

def eval5_causal_effect(DR_model, path):
    x_grid = torch.linspace(start=0, end=10, steps=100).reshape(-1,1)
    true_effect = mean_signal(phi(x_grid))-mean_signal(x_grid)
    mean_effect, std_effect = phi_effect(DR_model, x_grid)
    x_grid = x_grid.ravel()
    plt.plot(x_grid,true_effect,label="True function",color='blue')
    plt.plot(x_grid,mean_effect,label='Estimated function',color='orange')
    plt.fill_between(x_grid,mean_effect+0.5*std_effect,mean_effect-0.5*std_effect,color='orange',alpha=0.2)
    plt.xlabel("x")
    plt.ylabel("CATE($x$)")
    plt.legend()
    plt.savefig(path)
    plt.close()
## Experiments
def individual_curve(x_grid,concept,DR_model):
    n_steps = x_grid.size()[0]
    if concept=="Comonotonic":
        # Normalization
        e = torch.normal(mean=0, std=1, size=(1,))
        E = e*torch.ones_like(x_grid)
        # Transport of the normalization
        Y_curve = DR_model.det_forward(E,x_grid,rescale=True).detach()
    elif concept=="Stochastic":
        sigma = 0.8
        K = gaussian_kernel(lengthscale=sigma)
        eps = 1e-5 # To force the covariance matrix to be positive definite
        x_grid = torch.linspace(start=0, end=10, steps=n_steps).reshape(-1,1)
        m_grid = torch.zeros(n_steps)
        K_grid = K.get_gram(x_grid,x_grid) + eps * torch.eye(n_steps)
        # Normalization
        normalized_process = MultivariateNormal(loc=m_grid,covariance_matrix=K_grid)
        E_indiv = normalized_process.sample().reshape(-1,1)
        # Transport of the normalization
        Y_curve = DR_model.det_forward(E_indiv,x_grid,rescale=True).detach()
    else:
        raise Exception("This concept is not implemented. Choose between 'Comonotonic' and 'Stochastic'.")
    return Y_curve

def plot_individual_curves(x_data,y_data,x_grid,concept,model,n_indiv,path):
    # Data
    plt.scatter(x_data, y_data, alpha=0.02, color='blue', label="Population",s=10)
    # Individual
    for i in range(n_indiv):
        y_curve = individual_curve(x_grid,concept,model)
        if i==0:
            plt.plot(x_grid, y_curve, linestyle='solid', marker='o', alpha=1,linewidth=0.5, markersize=0.5, color='red',label='Individual')
        else:
            plt.plot(x_grid, y_curve, linestyle='solid', marker='o', alpha=1,linewidth=0.5, markersize=0.5)
    # Plot
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(0,10)
    plt.ylim(-8,18)
    leg = plt.legend()
    for lh in leg.legend_handles:
        lh.set_alpha(1)
        lh._sizes = [8]
    plt.savefig(path)
    plt.close()

def exp1_individual_curves(DR_model, dataset, com_path, sto_path):
    x_test, y_test = dataset[:,:]
    # Process parameters
    n_steps = 50 # Number of parallel worlds
    x_grid = torch.linspace(start=0, end=10, steps=n_steps).reshape(-1,1)
    n_indiv = 10 # Number of individuals
    # Plot and save
    plot_individual_curves(x_test,y_test,x_grid,"Comonotonic",DR_model,n_indiv,com_path)
    plot_individual_curves(x_test,y_test,x_grid,"Stochastic",DR_model,n_indiv,sto_path)

def counterfactual_coupling(x_l,x_r,n_samples,model,concept):
    if concept=="Comonotonic":
        E = torch.normal(mean=0,std=1,size=(n_samples,1))
        x_r = x_r*torch.ones((n_samples,1))
        Y_r = model.det_forward(E,x_r,rescale=True).detach()
        x_l = x_l*torch.ones((n_samples,1))
        Y_l = model.det_forward(E,x_l,rescale=True).detach()
    elif concept=='Stochastic':
        sigma = 0.8
        K = gaussian_kernel(lengthscale=sigma)
        x_lr = torch.tensor([x_l,x_r]).reshape(-1,1)
        m_lr = torch.zeros(2)
        K_lr = K.get_gram(x_lr,x_lr)
        normalized_coupling = MultivariateNormal(loc=m_lr,covariance_matrix=K_lr)
        E_lr = normalized_coupling.sample((n_samples,))
        E_l, E_r = E_lr[:,0].reshape(-1,1), E_lr[:,1].reshape(-1,1)
        x_l = x_l*torch.ones_like(E_l)
        x_r = x_r*torch.ones_like(E_r)
        Y_l = model.det_forward(E_l,x_l,rescale=True).detach()
        Y_r = model.det_forward(E_r,x_r,rescale=True).detach()
    else:
        raise Exception("This concept is not implemented. Choose between 'Comonotonic' and 'Stochastic'.")
    return Y_l,Y_r

def plot_counterfactual_couplings(x_data,y_data,x_l,x_r,n_samples,model,concept,path):
    Y_l,Y_r = counterfactual_coupling(x_l,x_r,n_samples,model,concept)
    ## Observational
    plt.scatter(x_data[:,0], y_data[:,0], alpha=0.05, color='blue', label="True data", s=10)
    ## Interventional
    plt.scatter(np.repeat(x_l,20,axis=0), Y_l[:], alpha=0.6, color = 'purple', label="Obs/Int",s=10)
    plt.scatter(np.repeat(x_r,20,axis=0), Y_r[:], alpha=0.6, color = 'purple',s=10)
    ## Counterfactual
    plt.arrow(x_l, Y_l[0,0], x_r-x_l, Y_r[0,0]-Y_l[0,0], alpha=0.4, color='red', label="Ctf")
    for i in range(1,n_samples):
        plt.arrow(4, Y_l[i,0], x_r-x_l, Y_r[i,0]-Y_l[i,0], alpha=0.4, color='red')
    plt.xlabel("$x$")
    plt.ylabel("$y$")
    plt.xlim(0,10)
    plt.ylim(-8,18)
    leg = plt.legend()
    for lh in leg.legend_handles:
        lh.set_alpha(1)
        lh._sizes = [8]
    plt.savefig(path)
    plt.close()

def exp2_counterfactual_couplings(DR_model, dataset, com_path, sto_path):
    x_test, y_test = dataset[:,:]
    # Coupling parameters
    x_l = 4.0 # Left marginal at x=4
    x_r = 6.0 # Right marginal at x=6
    n_samples = 20
    # Plot and save
    plot_counterfactual_couplings(x_test,y_test,x_l,x_r,n_samples,DR_model,"Comonotonic",com_path)
    plot_counterfactual_couplings(x_test,y_test,x_l,x_r,n_samples,DR_model,"Stochastic",sto_path)

## Complete simulation
def run_simulation(model, model_params, optim_params, train_dataset, val_dataset, test_dataset, folder_path, keyword):
    ## Distributional regression on training data
    score_path = os.path.join(folder_path,f"eval0_scores_{keyword}.txt")
    param_path = os.path.join(folder_path,f"eval0_params_{keyword}.txt")
    DR_model, best_params = eval0_train_validate_and_evaluate(model,model_params,optim_params,train_dataset,val_dataset,test_dataset,score_path,param_path)
    ## Evaluation of the DR model for statistics
    path = os.path.join(folder_path,f"eval1_joint_{keyword}")
    eval1_joint_distribution(DR_model, test_dataset, path)
    ###
    cond_path = os.path.join(folder_path,f"eval2_conditional_{keyword}")
    hist_path = os.path.join(folder_path, f"eval2_hist_{keyword}")
    eval2_conditional_distribution(DR_model, test_dataset, cond_path, hist_path)
    ###
    path = os.path.join(folder_path, f"eval3_e_curves_{keyword}")
    eval3_x_functions(DR_model, test_dataset, path)
    ###
    path = os.path.join(folder_path, f"eval4_psi_{keyword}")
    eval4_e_functions(DR_model, test_dataset, path)
    ## Evaluation of the DR model for general causation
    path = os.path.join(folder_path, f"eval5_causal_effect_{keyword}")
    eval5_causal_effect(DR_model, path)
    ## Experiments : Trying two counterfactual conceptions. This does not require any inferential step: it only demands to specify a concept.
    com_path = os.path.join(folder_path, f"exp1_comonotonic_indiv_{keyword}")
    sto_path = os.path.join(folder_path, f"exp1_gaussian_indiv_{keyword}")
    exp1_individual_curves(DR_model, test_dataset, com_path, sto_path)
    ###
    com_path = os.path.join(folder_path, f"exp2_comonotonic_coupling_{keyword}")
    sto_path = os.path.join(folder_path, f"exp2_gaussian_coupling_{keyword}")
    exp2_counterfactual_couplings(DR_model, test_dataset, com_path, sto_path)

# GENERAL PARAMETERS
## Reproducibility
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
## Number of samples
n_samples = 5000


# MAIN
## Generate the training data
train_dataset = ToyDataSet(n_samples=n_samples)
## Generate the validation data
val_dataset = ToyDataSet(n_samples=n_samples)
## Generate the testing data
test_dataset = ToyDataSet(n_samples=n_samples)

## MMD-REGRESSION
run_DR_reg = True
## Model
model = distributional_regression_model
model_params = dict(n_inputs=[1], n_layers=[2,4,6], hidden_size=[64], input_noise=["Gaussian"]) #n_layers=[2,4,6]
optim_params = dict(kernel=[gaussian_kernel(), rational_quadratic_kernel()], batch_size=[64], lr=[1e-4])
## Outputs
folder_path = "outputs/toy_counterfactuals/DR_models/"
keyword = 'regMMD'
## Run
if run_DR_reg:
    run_simulation(model, model_params, optim_params, train_dataset, val_dataset, test_dataset, folder_path, keyword)

# LINEAR-INTERPOLATION-REGRESSION PARAMETERS
run_ADR_reg = True
## Model
model = approximate_distributional_regression_model
model_params = dict(n_steps=[5,10,50],
                    params=[dict(learning_rate=0.05,n_estimators=200,max_depth=2,min_samples_leaf=5,min_samples_split=20,)],
                    input_noise=["Gaussian"])
optim_params = dict()
## Outputs
folder_path = "outputs/toy_counterfactuals/ADR_models/"
keyword = 'Approx'
## Run
if run_ADR_reg:
    run_simulation(model, model_params, optim_params, train_dataset, val_dataset, test_dataset, folder_path, keyword)