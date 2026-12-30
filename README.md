# Generalized Adjusted Probabilistic Classify and Count 

Here we present a generalization of the "Adjusted Probabilistic Classify and Count" method for learning the prevalence of an outcome in a binary dataset. GAPCC is constructed to directly estimate the counts of a binary outcome in a dataset, treating the prevalence as an intermediary nuisance parameter. The main idea is to use the confusion matrix of the test dataset as an $L_1$-rotation, evaluated at the threshold where the number of counts in the data equals the sum of the confusion matrix adjusted probabilities. Formally, this threshold is determined by the following objective function:

$$ t^* = \underset{t}{\text{argmin}}\left( N_{test} - \sum_x \sum_{Y_p}P(Y_r = 1 |t, Y_p) P(Y_p|x) \right)^2 $$

The main crux of GAPCC is a binary segmentation algorithm whereby the threshold defined above is used as the split point in each segment until a stopping criteria is met (see [PAPER] for more information of the stopping criteria). This generates a series of bins, with a unique local threshold for each bin. GAPCC then estimates the local prevalence in each threshold and construct a "confusion matrix"-like object per bin. On a new dat set, these local prevalence are estimated, the matrix are constructed, and then multiplied by the model outputs to get adjusted probabilities which can be summed to obtain the new estimates. 

These probabilities can also be used to compute the variance of the estimate under a Poisson-Binomial model. 

## Repository Structure

* `Doc/` -- Documentation.
* `Scripts/` -- Miscellaneous, possibly useful, standalone scripts.
* `archive/` -- A folder contains past test scripts and shell commands
* `cell_tests/` -- A folder contains codes to load cell images and run a CNN model on those images
* `data/` -- A folder contains a zip file of raw data
* `testing/` -- A folder contains a use case of using the UCI adult dataset with 100 REP, 10 train, 50 test
* `CONTRIBUTOR.md` -- An (incomplete) list of people who helped GAPCC in one way or another.
* `LICENSE.txt` -- What you can do with the code.
* `README.md` -- This file.
* `RELEASE_NOTE.md` -- Release notes and news.
* `environment_requirement.yaml` -- Environment requirement file that lists the software packages and versions a project needs to run. See Doc/Reproduce_documentation on how to reproduce the GAPCC manuscript virtual environment and experiments
* `gapcc.py` -- main code, contains the function of estimated count and confidence interval for each subset of the deployment set
* `gapcc_validation.ipynb` -- notebook validating the GAPCC pipeline and its subset intervals using simulated data: two overlapping Gaussian classes in 5 dimensions, an XGBoost classifier, calibration data at prevalence 0.80, and deployment data at 0.15 (so only the class prevalence shifts, i.e., exact label shift). Conclusions hold for this toy only.
* `tutorial.ipynb` -- a tutorial notebook on how to use GAPCC

## Citation

[![arXiv](https://img.shields.io/badge/arXiv-2612.23455-b31b1b.svg)](https://arxiv.org/abs/2612.23455)

If you use our code, please cite our preprint as shown below:

> Baumgartner, A., Roach, J. C., Ralevski, A., Molani, S., Wei, Q., Odia, T.,
> Rappaport, N., Pflieger, L., Hood, L., Tarczy-Hornoch, P., & Hadlock, J. (2026).
> *Estimating counts and their uncertainty with generalized adjusted
> probabilistic classify and count*. arXiv:2612.23455.
> https://arxiv.org/abs/2612.23455

```bibtex
@misc{baumgartner2026gapcc,
  title         = {Estimating counts and their uncertainty with generalized adjusted probabilistic classify and count},
  author        = {Baumgartner, Andrew and Roach, Jared C. and Ralevski, Alexandra and Molani, Sevda and Wei, Qi and Odia, Trust and Rappaport, Noa and Pflieger, Lance and Hood, Leroy and Tarczy-Hornoch, Peter and Hadlock, Jennifer},
  year          = {2026},
  eprint        = {2612.23455},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  url           = {https://arxiv.org/abs/2612.23455}
}
```

## Licensing, IP, and institutional clearance statement
The accompanying GAPCC software is separately licensed under the Institute for Systems Biology Noncommercial Research Software License and is not covered by the article’s CC BY license. See the repository LICENSE file `LICENSE.txt` for terms.
For commercial licensing or other permissions, contact Dr. Jennifer Hadlock of the Institute for Systems Biology [https://hadlock.isbscience.org/contact/].


## General Usage
A simple, worked example can be found in the tutorial.ipynb Jupyter notebook. However, the usage boils down to two functions: 

### Calibration step

After training a binary classification model using whatever model you want, the calibration step is achieved by the following function call: 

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
out = {lower_bound_bin : (threshold, row normalized confusion matrix, local vs. global prevalence function)}

```

where the local vs global prevalence is a linear interpolation of the local prevalence in the given bin vs. the global prevalence of the entire dataset, estimated as the sum of the output probabilities.

### Adjustment step

Next comes the adjustment step:

```
Q, (estimate, CI_lower, CI_upper) = gap.adjust_probabilities(
                                    Y_probs,              ## model output probabilities
                                    alpha_out,            ## output of build_gapcc
                                    Y = None,             ## real class assignments, if available (for testing purposes only)
                                    norm = True,          ## whether to normalize the output (always pick true)
                                    verbose = True,       ## prints information about each bin's estimate
                                    global_est = 'apccv', ## change the global estimate
                                    anchor = True,        ## anchor the total output to the estimated global prevalence
                                    return_CI = True      ## whether to return the count estimate with the 95% confidence interval 
                                    ) 
```

The output is a numpy array, where the first column is the model output probabilities, and the second column is the adjusted probabilities. If one picks return_CI = True, then it also returns the global count estimates and the 95% confidence interval associated to the global counts. If return_CI = False, it returns Q only 

To estimate counts and confidence intervals on arbitrary subsets of the data, use the subset_intervals function

```


output_dictionary = gap.subset_intervals(
                                     out,          ## output of build_gapcc
                                     Y_probs,      ## P(Y = 1|x) for the whole data set
                                     masks,        ## boolean vector or list of boolean vectors for the subsets of interest
                                     anchor=True,  ## anchor total output to the estimate global prevalence
                                     level=0.95    ## level of the confidence interval
                                      )
```

The confidence interval utilizes a negative binomial count model due to inherently noisy estimates of the mean $\sum_{I\in S} Q_i together with Poisson counts. If the estimated variance is greater than the mean, it falls back to a normal approximation of the underlying Poisson count distribution. Confidence intervals are built using a combination of the variance of the underlying count model, imperfect estimates of the global prevalence, and bin-specific prevalence. The output is a dictionary of the form: 

```
output_dictionary = {T : estimate of the counts on each provided subset,
                    lo: lower bound for the CI for each subset,
                    hi: upper bound for the CI for each subset,
                    sd: total standard deviation for each subset,
                    V_alea : contribution to the variance from the count model for each subset.
                    V_cal : contribution to the variance from the calibration dataset for each subset, 
                    V_dep : contribution to the variance from each subset,
                    alpha : estimate of the prevalence for each subset
                    Q : adjusted probabilities for each subset
                    }
```

## Bug reports
To report issues and bugs, please check opened issues in the GitHub repo issues page first to see if the issue has been reported. Then create a new issue if needed.
