import torch

import numpy as np

# Distributional regression loss
# Adapted from: https://github.com/HWDance/Cocycles/blob/main/Package/causal_cocycle/loss_functions.py

class MMD_loss:
    
    def __init__(self,kernel):
        """
        Parameters
        ----------
        kernel : kernel
            Kernel function in the MMD.
        """
        self.kernel = kernel
        
    def get_subsample(self,inputs,subsamples=[]):
        ind_list = np.linspace(0,len(inputs)-1,len(inputs)).astype(int)
        batch_inds = torch.tensor(np.array([np.random.choice(ind_list,subsamples)])).long().view(subsamples,)
        inputs_batch = inputs[batch_inds]
        return inputs_batch
                
    def median_heuristic(self,inputs,subsamples = 1000):
        """
        Return the median heuristic lengthscale for compatible kernels.

        Parameters
        ----------
        inputs : torch.tensor
            Y-data on which to estimate the median.
        subsamples : int (default=1000)
            Number of samples to consider from the inputs.
        """
        
        # Subsampling
        if subsamples < len(inputs):
                inputs_batch = self.get_subsample(inputs,subsamples)
        else:
            inputs_batch = inputs
        
        # Median heurstic for inputs
        Dist = torch.cdist(inputs_batch,inputs_batch, p = 2.0)**2
        Lower_tri = torch.tril(Dist, diagonal=-1).view(len(inputs_batch)**2).sort(descending = True)[0]
        Lower_tri = Lower_tri[Lower_tri!=0]
        self.kernel.lengthscale =  (Lower_tri.median()/2).sqrt()
    
    def __call__(self,model,x,y,n_gen=64):
        """
        Compute the empirical distributional regression loss for training.

        Parameters
        ----------
        model: distributional regression model
            Model on which to evaluate the loss.
        x : torch.tensor (n_batch x d)
            Model inputs.
        y : torch.tensor (n_batch x 1)
            Targets.
        n_samples : int (default=64)
            Number of samples drawn from the model at each x-value.
        
        Return
        ------
        loss : float
            Loss value.
        """

        # Dimensions
        n_batch = len(y)
        y_hat = model.sample(x,n_gen,rescale=False)
        if len(y_hat.size())<3:
            y_hat = y_hat[...,None] # adding extra dimension to make sure output is N x N x 1 here

        # Computing kernels in batches to avoid memory overload
        K = 0
        if n_batch**3 >= 10**8:
            batchsize = max(1,min(n_batch,int(10**8/n_batch**2)))
        else:
            batchsize = n_batch
        n_subbatch = int(n_batch/batchsize)
        for i in range(n_subbatch):
            # Get gram matrices
            K += self.kernel.get_gram(y_hat[i*batchsize:(i+1)*batchsize],y_hat[i*batchsize:(i+1)*batchsize]).sum()/n_gen**2 # Typo in Latex
            K += -2*self.kernel.get_gram(y[i*batchsize:(i+1)*batchsize,None,:],y_hat[i*batchsize:(i+1)*batchsize]).sum()/n_gen
        
        return K/n_batch
    
    def score(self,model,x,y,n_gen=64):
        """
        Compute the empirical distributional-regression loss for scoring.
        The output belongs to [0,1] if the kernel is bounded by 1.

        Parameters
        ----------
        model: distributional regression model
            Model on which to evaluate the loss.
        x : torch.tensor (n x d)
            Model inputs.
        y : torch.tensor (n x 1)
            Targets.
        n_gen : int (default=64)
            Number of samples drawn from the model at each x-value.
        
        Return
        ------
        loss : float
            Loss value.
        """

        # Dimensions
        n = len(y)
        y_hat = model.sample(x,n_gen,rescale=False)
        if len(y_hat.size())<3:
            y_hat = y_hat[...,None] # adding extra dimension to make sure output is N x N x 1 here
        y_hat = y_hat.float()

        # Computing kernels in batches to avoid memory overload
        K = 0
        if n**3 >= 10**8:
            batchsize = max(1,min(n,int(10**8/n**2)))
        else:
            batchsize = n
        n_subbatch = int(n/batchsize)
        for i in range(n_subbatch):
            # Get gram matrices
            K += self.kernel.get_gram(y_hat[i*batchsize:(i+1)*batchsize],y_hat[i*batchsize:(i+1)*batchsize]).sum()/n_gen**2 # Typo in Latex
            K += -2*self.kernel.get_gram(y[i*batchsize:(i+1)*batchsize,None,:],y_hat[i*batchsize:(i+1)*batchsize]).sum()/n_gen
            K += self.kernel.get_gram(y[i*batchsize:(i+1)*batchsize],y[i*batchsize:(i+1)*batchsize]).sum()
        
        return K.sqrt().detach().numpy()/(np.sqrt(2)*n) # the sqrt(2) normalizing constant guarantees that the score is upper bounded by 1 for some kernels