# Generalized Adjusted Probabilistic Classify and Count 

Here we present a generalization of the "Adjusted Probabilistic Classify and Count" method for learning the prevalence of an outcome in a binary dataset. GAPCC is constructed to directly estimate the counts of a binary outcome in a dataset, treating the prevalence as an intermediary nuisance parameter. The main idea is to use the confusion matrix of the test dataset as an $L_1$-rotation, evaluated at the threshold where the number of counts in the data equals the sum of the confusion matrix adjusted probabilities. Formally, this threshold is determined by the following objective function:

$$ t^* = \underset{t}{\text{argmin}}\left( N_{test} - \sum_x \sum_{Y_p}P(Y_r = 1 |t, Y_p) P(Y_p|x) \right)^2 $$

The main crux of GAPCC is a binary segmentation algorithm whereby the threshold defined above is used as the split point in each segment until a stopping criteria is met (see [PAPER] for more information of the stopping criteria). This generates a series of bins, with a unique local threshold for each bin. GAPCC then estimates the local prevalence in each threshold and construct a "confusion matrix"-like object per bin. On a new dat set, these local prevalence are estimated, the matrix are constructed, and then multiplied by the model outputs to get adjusted probabilities which can be summed to obtain the new estimates. 

These probabilities can also be used to compute the variance of the estimate under a Poisson-Binomial model. 


## General Usage
A simple, worked example can be found in the tutorial.ipynb Jupyter notebook. However, the usage boils down to two functions: 

### Calibration step

After training a binary classification model using whatever model you want, the calibration step is achieve by the following function call: 

```
out = gapcc.build_gapcc(
                        Y,                   ## Real labels of the test data
                        Y_probs,             ## model output of the test data
                        lower_recur=0.05,    ## lower bound for threshold probabilities 
                        upper_recur=0.94,    ## upper bound for threshold probabilities
                        n_times=100,         ## number of iterations for threshold tuning 
                        N_rec=30,            ## max number of recursive steps (if stopping criteria is not met)
                        depth=0,             ## initialization of the number of recursive steps 
                        min_bin_size=50,     ## minimum number of entries per bin
                        lower_alpha=0.05,    ## lower bound for prevalence estimations
                        upper_alpha=0.95,    ## upper bound for prevalence estimations
                        n_alpha=1000,        ## size of grid for prevalence estimation
                        n_cpus=2,            ## number of CPUs to use for parallelization 
                        n_runs=50,           ## number of iterations for local prevalence estimation
                        N_perm=500,          ## number of permutations for the null model in stopping criteria
                    )
```
The output is a dictionary of the form:

```
out = {lower_bound_bin : (threshold,
                          row normalized confusion matrix,
                          local vs. global prevalence function)
                          }

```

where the local vs global prevalence is a linear interpolation of the local prevalence in the given bin vs. the global prevalence of the entire dataset. 

### Adjustment step

Next comes the adjustment step:

```
Q = gap.adjust_probabilities(
                        Y_probs,         ## model outputs on the new data set
                        alpha_out,       ## output of build_gapcc function
                        Y=None,          ## true labels of the new data set (primarily for experimentation
                        norm=False)      ## whether to normalize the confusion matrix prior to adjusting

```

The output is a numpy array, where the first column is the model output probabilities, and the second column is the adjusted probabilities. One can then estimate the counts, and compute the variance as:

```
q = Q[:,1]
N_counts = q.sum()
var = (q*(1-q)).sum()
```

One can use these outputs Q to calculate the counts and variance of the counts on any arbitrary subset of the data. 
