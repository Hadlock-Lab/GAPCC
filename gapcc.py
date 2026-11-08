import numpy as np
import polars as pl
import scipy.interpolate as interp
import multiprocessing as mp
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from scipy import stats
import xgboost as xgb
import argparse
import os
import logging
import matplotlib.pyplot as plt
from time import time
from numba import jit
logging.getLogger().setLevel(logging.INFO)

def reasmple_empty_bins(bins, Y, Y_probs, sel_pos, sel_neg, pos_idx, neg_idx, bin_floor = 10):
    # side='right' to match adjust_probabilities. With the default ('left'),
    # a score lying exactly on a bin edge is assigned to a DIFFERENT bin here
    # than at adjustment time, and a score equal to bins[0] maps to index -1.
    # XGBoost emits repeated identical probabilities, so such ties do occur.
    bin_assign_full = np.searchsorted(bins, Y_probs[:,1], side = 'right') - 1

    n_bins = len(bins) - 1 
    idx = np.concatenate([sel_pos, sel_neg])

    Y_use = Y[idx]
    Y_probs_use = Y_probs[idx, 1]
    
    bin_assign = np.searchsorted(bins, Y_probs_use, side = 'right') - 1
    bin_assign = np.clip(bin_assign, 0, n_bins - 1)

    bad_bins = [b for b in range(n_bins) if (bin_assign == b).sum() == 0]

    

    if len(bad_bins) == 0:
        return np.concatenate([sel_pos, sel_neg])
    else: 
        print('Empty bins: ',  bad_bins)

    bad_bin_idx = [(bin_assign_full == b) for b in bad_bins]
    
    pos_new_idx = []
    neg_new_idx = []

    for bin_mask in bad_bin_idx:
        len_bin = bin_mask.sum()

        bin_idx = np.where(bin_mask == True)[0]
        #print(len_bin)

        # `len(bin)` called len() on Python's BUILT-IN `bin` function, which
        # raised TypeError on exactly the sparse bins this branch exists to
        # handle. `high` must also be an int and strictly greater than `low`,
        # or np.random.randint raises ValueError('low >= high').
        if 2 * bin_floor >= len_bin:
            high = int(len_bin)
        else:
            high = int(len_bin // 2)

        low = int(min(bin_floor, max(1, high - 1)))
        if high <= low:
            n_resample = max(1, min(int(len_bin), low))
        else:
            n_resample = int(np.random.randint(low, high))
        n_resample = int(min(n_resample, len_bin))

        #print(n_resample)
        bin_sample = np.random.choice(bin_idx, size = n_resample, replace = False)
        #print(bin_sample)

        pos_new_idx.extend([b for b in bin_sample if b in pos_idx])
        neg_new_idx.extend([b for b in bin_sample if b in neg_idx])
    #print(np.unique(pos_new_idx, return_counts = True))#, print(len(neg_new_idx))
    
    # Budget-neutral swap: drop as many existing picks as we add. If a sparse
    # bin contributes MORE new indices than the class currently holds,
    # len(sel) - len(new) goes NEGATIVE and np.random.choice raised
    # ValueError('Negative dimensions are not allowed'). This is reachable at
    # small n_cal with low p_train, i.e. exactly when reducing n_cal for speed.
    def _swap(sel, new):
        sel = np.asarray(sel, dtype=np.int64)
        new = np.asarray(new, dtype=np.int64)
        if new.size == 0:
            return sel
        keep_n = sel.size - new.size
        if keep_n <= 0:
            # Cannot stay budget-neutral; keep the class size fixed by taking
            # as many of the new indices as will fit.
            return new[:sel.size] if sel.size else new
        kept = np.random.choice(sel, size=keep_n, replace=False)
        return np.concatenate([kept, new])

    sel_pos = _swap(sel_pos, pos_new_idx)
    sel_neg = _swap(sel_neg, neg_new_idx)

    return np.concatenate([sel_pos, sel_neg])



def generate_data(dist1, dist0, N = 10_000, alpha = .5, train_test = True, test_size = .25, seed = None):
                  
    X1 = dist1.rvs(size = int(alpha*N))
    X0 = dist0.rvs(size = int((1-alpha)*N))

    Y1 = [1 for i in range(int(alpha*N))]
    Y0 = [0 for i in range(int((1-alpha)*N))]

    X = np.concatenate([X1,X0], axis = 0)
    Y = np.concatenate([Y1,Y0])
     
    if train_test == True:
        X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=test_size, random_state=seed)
        return (X_train, Y_train), (X_test, Y_test)
    else:
        return (X,Y)

def adjust_probabilities(Y_probs, alpha_out, Y = None, norm = False, eps = 1e-12):
    """Apply per-bin GAPCC corrections to new-data probabilities.

    `Y` is OPTIONAL and is used only for diagnostic printing when available
    (e.g. benchmarking against held-out truth). It never enters the
    arithmetic: the production path is Y=None, where the new data is
    unlabelled. That is the case GAPCC exists to serve.
    """
    alpha_out, (tpr_s, fpr_s) = alpha_out

    bins = np.array([x for x in alpha_out.keys()])
    bin_idx = np.searchsorted(bins, Y_probs[:,1], side = 'right') - 1
    # A score below bins[0] would otherwise index bin -1 and be silently
    # adjusted with the TOP bin's confusion matrix.
    bin_idx = np.clip(bin_idx, 0, len(bins) - 1)
    adjusted_probs = np.zeros_like(Y_probs)

    # NOTE: pos_idx/neg_idx were computed here from Y and never used. With the
    # default Y=None, `None == 1` is the Python scalar False and np.where(False)
    # raises on numpy >= 1.25, so every production call crashed. Removed.

    alpha_global = (Y_probs[:,1].mean() - fpr_s)/(tpr_s - fpr_s)

    for b in range(len(bins)):
        thresh, cm_true, interp = alpha_out[bins[b]]
        idx = (bin_idx == b)
        N_bin = idx.sum()

        Y_probs_bin = Y_probs[idx,:]

        # An empty bin has no samples to adjust; .mean() of an empty slice is
        # NaN and the B matrix below is singular. Skip it.
        if N_bin == 0:
            continue

        Z_bin = Y_probs_bin[:,1].mean()
        alpha_new, oor = interp(alpha_global)
        lam = cm_true[1,1]

        if Y is not None:
            N_pos = Y[idx].sum()
            

        print('bin :', b), print('Bin size : ',N_bin)
        print('alpha_local :',alpha_new), print('alpha global:', alpha_global), print('OOR : ', oor)
        #print('TPR : ', tpr), print('FPR : ', fpr), print('lambda : ', lam)
        print(' ')

        N_p1 = Z_bin * N_bin
        #print(alpha_new, Z_bin)

        # B = diag(N_bin/(N_bin - N_p1), N_bin/N_p1) is singular when a bin's
        # probability mass is all-zero (N_p1 == 0) or all-one (N_p1 == N_bin).
        # Pass such bins through unadjusted: no local information exists to
        # correct with, so the raw probabilities are the honest answer.
        if (not np.isfinite(N_p1)) or N_p1 < eps or (N_bin - N_p1) < eps \
                or not np.isfinite(alpha_new):
            adjusted_probs[idx,0] = Y_probs_bin[:,1]
            adjusted_probs[idx,1] = Y_probs_bin[:,1]
            print('bin %d: degenerate probability mass -> passed through '
                  'unadjusted' % b)
            print(' ')
            continue

        A = np.diag([1 - alpha_new, alpha_new])
        B = np.diag([ N_bin / (N_bin - N_p1), N_bin / N_p1])
        M = A @ cm_true @ B

        #N0, N1 = 1 / M.sum(axis=0)
        if norm:
            col_sums = M.sum(axis=0)
            # A zero column sum would make 1/col_sums infinite.
            col_sums = np.where(np.abs(col_sums) < eps, 1.0, col_sums)
            M = M / col_sums[None, :]

        #alpha_adj = alpha_new / (N1 * lam + N0 * (1 - lam))

        # Step 4: REBUILD the matrix using alpha_adj (not alpha_apcc) as the final alpha^new
        # A_final = np.diag([1 - alpha_adj, alpha_adj])
        # M_final = A_final @ cm_true @ B          # B stays the same — it only depends on N_bin, N_p1, not on alpha
        # norm_final = 1 / M_final.sum(axis=0)
        # M_final = M_final * norm_final[None, :]

        Q = M @ Y_probs_bin.T

        adjusted_probs[idx,0] = Y_probs_bin[:,1]
        adjusted_probs[idx,1] = Q[1,:]


        #print("M_final:", M_final)
        #print("M_final column sums:", M_final.sum(axis=0))

        # pick up to 5 actual sample points from this bin
        # np.arange(5) raised IndexError on any bin holding < 5 samples.
        sample_idx = np.arange(min(5, N_bin))
        p_i = Y_probs_bin[sample_idx, 1]   # raw P(Y=1) for these samples
        #print("raw p_i:", p_i)

        # hand-compute Q_i using the ascending-index convention:
        # Q_i = M_final[1,1]*p_i + M_final[1,0]*(1-p_i)
        #Q_i_manual = M_final[1,1]*p_i + M_final[1,0]*(1-p_i)
        #print("manually computed Q_i:", Q_i_manual)

        # compare against what the actual code produces for these same 5 samples
        #print("code's Q for these samples:", Q[1, sample_idx])  # or however Q is indexed in your actual code

        # finally, the aggregate check against ground truth
        #print("M:", M)
        print("Estimate counts in bin:", Q[1,:].sum())
        if Y is not None:
            print("TRUE known count for this bin set:", N_pos)
          # you have this, it's synthetic data
        #print("N_bin:", N_bin)
        print(' ')
        print(' ')


    return adjusted_probs 


def _estimate_imbalance_per_bin(Y_probs_full, Y, bins, pos_idx, neg_idx, alpha, n_runs=50):
    Y = np.asarray(Y)

    n_pos, n_neg = len(pos_idx), len(neg_idx)
    n_bins = len(bins) - 1

    # NaN-filled, not zero-filled: a bin unrepresented in a given run must not
    # contribute a spurious 0.0 to the mean below.
    outs = np.full((n_runs, n_bins, 2), np.nan)

    if n_pos <= n_neg:
        n_draw_pos = int(alpha * n_pos)
        n_draw_neg = int((1 - alpha) * n_pos)
    else:
        n_draw_neg = int((1 - alpha) * n_neg)
        n_draw_pos = int(alpha * n_neg)
    #print(f'alpha : {alpha}, N_pos: {n_draw_pos}, N_neg: {n_draw_neg}')

    # At extreme alpha one of these rounds to 0, making np.random.choice draw
    # nothing and the local prevalence undefined.
    n_draw_pos = int(np.clip(n_draw_pos, 1, n_pos))
    n_draw_neg = int(np.clip(n_draw_neg, 1, n_neg))

    for k in range(n_runs):

        sel_pos = np.random.choice(pos_idx, size=n_draw_pos, replace=False)
        sel_neg = np.random.choice(neg_idx, size=n_draw_neg, replace=False)

        idx = reasmple_empty_bins(bins, Y, Y_probs_full, sel_pos, sel_neg, pos_idx, neg_idx, bin_floor = 10)

        if idx is None or len(idx) == 0:
            # Defensive: never let a None reach the indexing below.
            idx = np.concatenate([sel_pos, sel_neg]).astype(np.int64)

        Y_sub = Y[idx]
        Y_probs = Y_probs_full[idx]        # <-- reuse, no model call here

        bin_assign = np.searchsorted(bins, Y_probs[:,1], side = 'right') - 1
        bin_assign = np.clip(bin_assign, 0, n_bins - 1)
        for b in range(n_bins):
            #print(k,b)
            idx_bin = (bin_assign == b)
            n_b = int(idx_bin.sum())

            # cnts/idx_bin.sum() was 0/0 -> NaN for an unrepresented bin, and
            # that NaN propagated through outs.mean() into the interpolator,
            # silently poisoning every later alpha lookup for this bin.
            if n_b == 0:
                continue

            alpha_bin = Y_sub[idx_bin].sum() / n_b
            Z_bin = Y_probs[idx_bin,1].mean()

            outs[k, b, :] = [Z_bin,
                        alpha_bin
                        ]

    # nanmean: a bin missing from SOME runs still gets an estimate from the
    # runs where it was present.
    with np.errstate(invalid='ignore'):
        result = np.nanmean(outs, axis=0)

    # A bin missing from EVERY run has no information from subsampling. Use
    # its own full-calibration-set values so the interpolator receives a
    # finite number rather than NaN.
    if not np.isfinite(result).all():
        full_assign = np.searchsorted(bins, Y_probs_full[:,1], side = 'right') - 1
        full_assign = np.clip(full_assign, 0, n_bins - 1)
        for b in range(n_bins):
            if np.isfinite(result[b]).all():
                continue
            m = (full_assign == b)
            if m.sum() > 0:
                result[b, 0] = Y_probs_full[m, 1].mean()
                result[b, 1] = Y[m].mean()
            else:
                result[b, 0] = (bins[b] + bins[b + 1]) / 2.0
                result[b, 1] = float(Y.mean())

    return result



def build_gapcc(Y, Y_probs,
                lower_recur=.05, upper_recur=.94, n_times=100, N_rec=30, depth=0, min_bin_size=50, # params for threshold recursion
                lower_alpha=.05, upper_alpha=.95, n_alpha=1000, n_cpus=2, # params for estimate alpha
                n_runs = 50, N_perm = 500
                ):
    print('Generating thresholds...')
    print('NOTE: this may take a minute')
    print(' ')
    bins, t_stars = threshold_recursion(Y, Y_probs, lower=lower_recur, upper=upper_recur, n_times=100, N_rec=N_rec, depth=depth, min_bin_size=min_bin_size, N_perm = N_perm)
    #print(len(bins), bins)
    print('Generating class imbalance curves...')
    print('NOTE: this also may take a minute')

    #alpha_out = np.zeros(shape = (len(t_stars), n_alpha, 3))
    alpha_out = {}
    out, (tpr_s, fpr_s) = estimate_alpha_bins(Y, Y_probs, bins, lower=lower_alpha, upper=upper_alpha, n_alpha=n_alpha, n_runs=n_runs, n_cpus=n_cpus)
    for i, upper in enumerate(bins[1:]):
        #print(Y.shape, Y_probs.shape)
        t = t_stars[i]
        lower = bins[i]
        indx = (Y_probs[:,1] >= lower)*( Y_probs[:,1] < upper)
        #print(indx.shape)
        Y_use = Y[indx]
        Y_probs_use = Y_probs[indx,:]

        interp = out[lower]
        
        _, cm_true, __ = confusion_matrix_jit(Y_use, Y_probs_use, thresh = t)

        alpha_out[lower] = (t, cm_true, interp)

    
    return alpha_out, (tpr_s, fpr_s)


def estimate_alpha_bins(Y, Y_probs_full, bins, lower=.01, upper=.99,
                         n_alpha=1000, n_runs=50, n_cpus=2):
    Y = np.asarray(Y)
    Y_probs_full = np.asarray(Y_probs_full)

    pos_idx = np.where(Y == 1)[0]
    neg_idx = np.where(Y == 0)[0]
    tpr_s = Y_probs_full[pos_idx,1].mean()
    fpr_s = Y_probs_full[neg_idx,1].mean()

    alpha_lst = np.linspace(lower, upper, n_alpha)

    if n_cpus > 1:
        inputs = [
            (Y_probs_full, Y, bins, pos_idx, neg_idx, alpha, n_runs)
            for alpha in alpha_lst
        ]
        with mp.Pool(n_cpus) as pool:
            results = pool.starmap(_estimate_imbalance_per_bin, inputs)
        Zs = np.array(results)  # shape (n_alpha, len(bins)-1, 2)
    else:
        Zs = np.zeros((n_alpha, len(bins) - 1, 2))
        for i, alpha in enumerate(alpha_lst):
            Zs[i, :, :] = _estimate_imbalance_per_bin(
                Y_probs_full, Y, bins, pos_idx, neg_idx, alpha, n_runs=n_runs
            )

    out = {}
    for i, b in enumerate(bins[:-1]):
        Y_curve = Zs[:, i, 1]
        interp = make_interp(alpha_lst, Y_curve)
        out[b] = interp

    return out, (tpr_s, fpr_s)



def interp_with_flag(x, xp, fp):
    out_of_range = (x < xp.min()) | (x > xp.max())
    result = np.interp(x, xp, fp)
    return result, out_of_range

def make_interp(Xx_sorted, Yy_sorted):
    def interp(x):
        return interp_with_flag(x, Xx_sorted, Yy_sorted)
    return interp


@jit(nopython = True)
def confusion_matrix_jit(Y_real, Y_pred_probs, thresh = .5):
    Y_pred = (Y_pred_probs[:,1] >= thresh).astype(np.int64)
    Y_real = Y_real.astype(np.int64)
    cm = np.zeros((2,2))
    for I, N in enumerate(Y_real):
        row_idx = N
        col_idx = Y_pred[I]
        cm[row_idx, col_idx] +=1

    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    if (row_sum[0] == 0):
        cm_true = cm/(np.array([1, row_sum[1]])[:,None])
    elif (row_sum[1] == 0):
        cm_true = cm/(np.array([row_sum[0], 1])[:,None])
    else:
        cm_true = cm/row_sum[:,None]

    if (col_sum[0] == 0):
        cm_pred = cm/(np.array([1, col_sum[1]])[None,:])
    elif (col_sum[1] == 0):
        cm_pred = cm/(np.array([col_sum[0], 1])[None,:])
    else:
        cm_pred = cm/col_sum[None,:]
        
    return (cm, cm_true, cm_pred)  


@jit(nopython=True)
def tune_threshold(Y, Y_probs, lower=.05, upper=.95, n=100):
    p = Y_probs[:, 1]
    order = np.argsort(p)
    p_sorted = p[order]
    Y_sorted = Y[order].astype(np.int64)
    N = len(Y)
    N_0, N_1 = Y_probs.sum(axis = 0)

    # cumulative positives from the left (predicted-negative side, p < t)
    cum_Y = np.zeros(N + 1)
    cum_p = np.zeros(N + 1)
    cum_Y[1:] = np.cumsum(Y_sorted)
    cum_p[1:] = np.cumsum(p_sorted)

    N_targ = cum_Y[N]
    total_p = cum_p[N]
    #print(total_p)

    best_diff = 1e18
    t_star = lower
    for t in np.linspace(lower, upper, n):
        # find split index via searchsorted (p_sorted is sorted, so this is O(log N))
        idx = np.searchsorted(p_sorted, t)
        # predicted-negative group: [0, idx), predicted-positive: [idx, N)
        K_pos_side = N_targ - cum_Y[idx]          # true positives among predicted-positive
        p_sum_pos_side = total_p - cum_p[idx]     # sum of p among predicted-positive
        n_pos_side = N - idx

        n_neg_side = idx
        K_neg_side = cum_Y[idx]

        if n_pos_side == 0 or n_neg_side == 0:
            continue

        a_pos = K_pos_side / n_pos_side   # P(Yr=1 | Yp=1)
        a_neg = K_neg_side / n_neg_side   # P(Yr=1 | Yp=0)

        est = a_pos * N_1 + a_neg * N_0  # rough eq.7-style estimate; adjust to match your exact eq.10 objective
        
        diff = abs(N_targ - est)
        if diff < best_diff:
            best_diff = diff
            t_star = t
        #print(t, t_star, diff)

    return t_star


#@jit(nopython = True)
def _threshold_recursion(Y, Y_probs, lower=.05, upper=.94, n_times=100,
                         N_rec=10, depth=0, min_bin_size=50, alpha = .05, N_perm = 1_000, k_mi = 5):
    #print(f"depth={depth}, N={len(Y)}, lower={lower:.3f}, upper={upper:.3f}")
    # base case: stop if too few samples or too deep — replace/extend with FIC test
    #print(depth)
    if len(Y) < 2 * min_bin_size or depth >= N_rec:
        return []

    t_star = tune_threshold(Y, Y_probs, lower=lower, upper=upper, n=n_times)

    margin = 0.05 * (upper - lower)
    if (t_star - lower) < margin or (upper - t_star) < margin:
        return []

    indx_low = (Y_probs[:,1] < t_star)
    indx_high = ~indx_low

    # guard against a degenerate split (e.g. all samples land on one side)
    if indx_low.sum() < min_bin_size or indx_high.sum() < min_bin_size:
        return []

    Y_low, Y_probs_low = Y[indx_low], Y_probs[indx_low,:]
    Y_high, Y_probs_high = Y[indx_high], Y_probs[indx_high,:]

    # This call was duplicated verbatim; the first result was discarded.
    llr = split_and_return_ll(Y, Y_probs, t_star)
    if np.isnan(llr):
        print("NaN in llr! t_star:", t_star, "len(Y):", len(Y), "Y.sum():", Y.sum())
        # Previously fell through and compared NaN against the null quantile.
        # NaN <= thresh is False, so the split was ACCEPTED on a failed
        # statistic. Reject instead.
        return []

    null_dist = binomial_null_model(Y, Y_probs, n_times = n_times, M = N_perm, lower = lower, upper = upper)
    # null_per = mi_null_model(Y, Y_probs, M = N_perm, k = k_mi)
    # print(alpha, null_per)
    # print((Y_probs[:,1].min(), Y_probs[:,1].max(), t_star))
    thresh = np.quantile(null_dist, 1-alpha)
    #print(llr, thresh)

    if llr <= thresh:
        return []
    
    #print(llr, thresh)



    #criteria = check_split_supported(Y, Y_probs, t_star, indx_low, indx_high)  # <- FIC test goes here

    

    # if not criteria:
    #     return [t_star]  # accept as a leaf boundary, stop recursing further

    eps_low = 0.01 * (Y_probs_low[:,1].max() - Y_probs_low[:,1].min())
    eps_high = 0.01 * (Y_probs_high[:,1].max() - Y_probs_high[:,1].min())
    #print(eps_low, eps_high)

    left = _threshold_recursion(Y_low, Y_probs_low,
                                lower=Y_probs_low[:,1].min() + eps_low,
                                upper=Y_probs_low[:,1].max() - eps_low,
                                n_times=n_times, N_rec=N_rec, depth=depth + 1,
                                min_bin_size=min_bin_size,
                                alpha=alpha, N_perm=N_perm)
    right = _threshold_recursion(Y_high, Y_probs_high,
                                 lower=Y_probs_high[:,1].min() + eps_high,
                                 upper=Y_probs_high[:,1].max() - eps_high,
                                 n_times=n_times, N_rec=N_rec, depth=depth + 1,
                                 min_bin_size=min_bin_size, 
                                alpha=alpha, N_perm=N_perm)

    return [t_star] + left + right


def enforce_odd_count(t_stars):
    """Ensure the number of interior thresholds is odd by merging
    the two closest ones together, if needed."""
    t_stars = sorted(t_stars)
    if len(t_stars) % 2 == 0:
        if len(t_stars) == 0:
            # No thresholds at all — nothing to merge, this is a
            # separate degenerate case (see note below).
            return t_stars
        diffs = np.diff(t_stars)
        idx = np.argmin(diffs)
        merged = (t_stars[idx] + t_stars[idx+1]) / 2
        t_stars = t_stars[:idx] + [merged] + t_stars[idx+2:]
    return t_stars


def threshold_recursion(Y, Y_probs, lower=.05, upper=.94, n_times=100,
                         N_rec=10, depth=0, min_bin_size=50, N_perm = 1000):
                         
    lst_out = _threshold_recursion(Y, Y_probs, lower=lower, upper=upper, n_times=n_times,
                         N_rec=N_rec, depth=depth, min_bin_size=min_bin_size, N_perm = N_perm)

    lst_out = enforce_odd_count(lst_out)
    lst_out = np.sort(np.append(lst_out, [0,1]))
    return (lst_out[0::2],lst_out[1::2])


@jit(nopython = True)
def split_and_return_ll(Y, Y_probs, t_star):
    indx_low = (Y_probs[:,1] < t_star)
    indx_high = ~indx_low
    Y_low, Y_probs_low = Y[indx_low], Y_probs[indx_low,:]
    Y_high, Y_probs_high = Y[indx_high], Y_probs[indx_high,:]


    if len(Y_low) == 0 or len(Y_high) == 0:
        return 0.0   # degenerate split under this null draw contributes zero evidence for splitting

    ll_low = binomial_ll(Y_low, Y_probs_low[:,1])
    ll_high = binomial_ll(Y_high, Y_probs_high[:,1])
    ll  = binomial_ll(Y, Y_probs[:,1])

    llr = ll - (ll_low + ll_high)

    return llr
    

@jit(nopython = True) 
def binomial_ll(Y, Y_probs):
    N = len(Y_probs)
    K = Y.sum()
    p = K/N
    eps = 1e-10
    if p < eps:
        p = eps
    elif p > 1 - eps:
        p = 1 - eps
    
    ll = - K*np.log(p) - (N-K)*np.log(1-p)
    return ll

@jit(nopython = True)
def binomial_null_model(Y, Y_probs, n_times = 100, M = 1_000, lower = .05, upper = .95):
    p = Y.mean()
    N = len(Y)
    V_null_dist = np.zeros(M)

    for sim in range(M):
        Y_sim = np.random.binomial(1, p, size=N)
        t_sim = tune_threshold(Y_sim, Y_probs, lower=lower, upper=upper, n=n_times)
        V_sim = split_and_return_ll(Y_sim, Y_probs, t_sim)
        if np.isnan(V_sim):
            print("NaN at sim", sim, "t_sim:", t_sim, "Y_sim.sum():", Y_sim.sum(), "N:", N)
        V_null_dist[sim] = V_sim
    # for sim in range(M):
    #     Y_sim = np.random.binomial(1, p, size = N)   # same n, same p_i's, new random labels
    #     t_sim = tune_threshold(Y_sim, Y_probs, lower=lower, upper=upper, n=n_times)
    #     V_sim = split_and_return_ll(Y_sim, Y_probs, t_sim)   # your LR statistic
    #     V_null_dist[sim] = V_sim
    return V_null_dist
