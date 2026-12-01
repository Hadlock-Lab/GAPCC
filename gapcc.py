import numpy as np 
from numba import jit

from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split
from scipy.stats import norm, nbinom


def _lg(s, eps=1e-9): return logit(np.clip(s, eps, 1 - eps))

def _as_masks(masks, N):
    """Accepts: a list of boolean arrays, a 2-D boolean array (one row per subset), a single 1-D boolean or 0/1 array, or index arrays."""
    if isinstance(masks, np.ndarray) and masks.ndim == 1: masks = [masks]           # a single subset
    out = []
    for j, m in enumerate(masks):
        m = np.asarray(m)
        if m.dtype == bool:
            if m.shape != (N,): raise ValueError(f"subset {j}: a boolean mask must have length len(z) = {N}, got shape {m.shape}")
        elif np.issubdtype(m.dtype, np.number) and m.ndim == 1 and m.shape == (N,) and set(np.unique(m)) <= {0, 1}: m = m.astype(bool)     # 0/1 mask, e.g. np.ones_like(z)
        elif np.issubdtype(m.dtype, np.integer) and m.ndim == 1 and m.size > 0 and m.min() >= 0 and m.max() < N:                           # an array of row indices
            b = np.zeros(N, bool); b[m] = True; m = b
        else: raise ValueError(f"subset {j}: expected a boolean mask of length {N}, a 0/1 array of length {N}, or an integer index array; got dtype {m.dtype}, shape {m.shape}")
        out.append(m)
    return out

def subset_intervals(out, z, masks, anchor=True, level=0.95, global_est='apccv'):
    """Estimated count and confidence interval for each subset of the deployment set.

    out         : output of build_gapcc, i.e. (alpha_dict, (p1, p0)); p1 / p0 are the calibration scores of the true positives / negatives
    z           : scores P(Y=1) of ALL deployment points (the global prevalence is estimated from the whole set)
    masks       : the subsets: a list of boolean arrays over z, a 2-D boolean array, or index arrays (see _as_masks)
    anchor      : True -> item estimates are rescaled to sum to N * alpha_hat, exactly as adjust_probabilities(anchor=True)
    level       : coverage of the interval
    global_est  : 'apccv' or 'apcc'. Use the same value you pass to adjust_probabilities.

    How it works
      1. Global prevalence alpha_hat compares the mean of h(z) on the deployment set with the mean of h among calibration positives (e1)
         and negatives (e0): alpha_hat = (mean h(z) - e0) / (e1 - e0).  h is the raw score for APCC and a logit-shifted score for APCCv.
      2. Every bin has two cells (scores below / at-or-above its threshold).  With r1 / r0 the share of calibration positives / negatives in a cell,
         the cell posterior is alpha*r1 / (alpha*r1 + (1-alpha)*r0).
      3. Item estimate Q_i = cell posterior below * (1 - s_i) + cell posterior above * s_i, where s_i is the membership shift of adjust_probabilities.
         A subset's estimate T is the sum of Q_i over its points.
      4. Uncertainty: T is a smooth function of a parameter vector phi = (calibration cell shares and class means of h, deployment mean of h).
         The delta method gives its variance as J Sigma J', with J the numerical Jacobian and Sigma the covariance of phi.
      5. Interval: total variance = label noise + calibration noise + deployment noise.  A negative binomial with that variance is used
         (a normal if the variance is below the mean).  It conditions on the bins and thresholds in `out`.

    Returns a dict: T, lo, hi, sd, V_alea (label noise), V_cal (calibration noise), V_dep (deployment noise), alpha, Q (item estimates), global_est.
    """
    global_est = str(global_est).lower()
    if global_est.lower() not in ('apccv', 'apcc'):
        raise ValueError(f"global_est must be 'apccv' or 'apcc', got {global_est!r}")

    # ---- 1. inputs and the bin / cell structure ----
    alpha_dict, (p1, p0) = out
    z = np.asarray(z, float)
    n_dep = len(z)
    masks = _as_masks(masks, n_dep)
    bin_lows = np.array(list(alpha_dict.keys()))                          # lower edge of every bin
    thresholds = np.array([alpha_dict[low][0] for low in bin_lows])       # tuned threshold of every bin
    n_bins = len(bin_lows)
    n_cells = 2 * n_bins                                                  # cell 2k = below the threshold of bin k, cell 2k+1 = at or above it

    def bin_of(scores):
        return np.clip(np.searchsorted(bin_lows, scores, side='right') - 1, 0, n_bins - 1)

    def cell_of(scores):
        b = bin_of(scores)
        return 2 * b + (scores >= thresholds[b])

    # ---- 2. global prevalence estimate, and the transform h it is built on ----
    if global_est == 'apccv':
        alpha_hat, pi_star = apccv(z, p1, p0)
        logit_shift = logit(pi_star) - logit(len(p1) / (len(p1) + len(p0)))
        h = lambda scores: expit(_lg(scores) + logit_shift)
    else:
        alpha_hat = (z.mean() - p0.mean()) / (p1.mean() - p0.mean())
        h = lambda scores: scores

    # ---- 3. calibration summaries: per class, the mean of [cell indicators, h] and the covariance of that mean ----
    scores_cal = np.concatenate([p1, p0])
    is_positive = np.concatenate([np.ones(len(p1), bool), np.zeros(len(p0), bool)])
    cell_cal, h_cal = cell_of(scores_cal), h(scores_cal)
    class_mean, class_cov = [], []
    for in_class in (is_positive, ~is_positive):                          # positives first, then negatives
        n_class = int(in_class.sum())
        per_point = np.zeros((n_class, n_cells + 1))                      # one row per calibration point of this class
        per_point[np.arange(n_class), cell_cal[in_class]] = 1.0           # 1 in the point's cell
        per_point[:, n_cells] = h_cal[in_class]                           # last column: the transformed score
        class_mean.append(per_point.mean(axis=0))
        class_cov.append(np.cov(per_point, rowvar=False) / n_class)       # covariance of the class mean

    # ---- 4. deployment quantities that do not depend on the calibration noise ----
    bin_dep = bin_of(z)
    s = np.zeros(n_dep)                                                   # membership shift (as in adjust_probabilities)
    for k in range(n_bins):
        in_bin = bin_dep == k
        if in_bin.any():
            n_above = int((z[in_bin] >= thresholds[k]).sum())
            s[in_bin] = shift_membership(z[in_bin], n_above)
    h_dep = h(z)
    zbar = h_dep.mean()                                                   # deployment mean of h
    var_zbar = h_dep.var(ddof=1) / n_dep

    # ---- 5. the estimator as a function of phi = [positives: cell shares, e1 | negatives: cell shares, e0 | deployment mean of h] ----
    def item_estimates(phi, anchored):
        share_pos, e1 = phi[:n_cells], phi[n_cells]
        share_neg, e0 = phi[n_cells + 1:2 * n_cells + 1], phi[2 * n_cells + 1]
        alpha = float(np.clip((phi[-1] - e0) / (e1 - e0), 0.0, 1.0))
        denominator = alpha * share_pos + (1 - alpha) * share_neg
        cell_posterior = np.divide(alpha * share_pos, denominator, out=np.zeros(n_cells), where=denominator > 0)
        Q = cell_posterior[2 * bin_dep] * (1 - s) + cell_posterior[2 * bin_dep + 1] * s
        return rescale_to_total(Q, n_dep * alpha) if anchored else Q

    def subset_totals(phi, anchored):
        Q = item_estimates(phi, anchored)
        return np.array([Q[m].sum() for m in masks])

    phi_hat = np.concatenate([class_mean[0], class_mean[1], [zbar]])
    n_par = len(phi_hat)
    Q = item_estimates(phi_hat, anchor)

    # ---- 6. numerical Jacobian of the subset totals with respect to phi ----
    cell_share_entry = np.zeros(n_par, bool)                              # cell shares cannot go below zero
    cell_share_entry[:n_cells] = True
    cell_share_entry[n_cells + 1:2 * n_cells + 1] = True
    J = np.zeros((len(masks), n_par))
    for j in range(n_par):
        step = max(1e-7, 1e-6 * abs(phi_hat[j]))
        up, down = phi_hat.copy(), phi_hat.copy()
        up[j] += step
        down[j] -= step
        if cell_share_entry[j]:
            down[j] = max(down[j], 0.0)
        J[:, j] = (subset_totals(up, anchor) - subset_totals(down, anchor)) / (up[j] - down[j])

    # ---- 7. variances ----
    cov_phi = np.zeros((n_par - 1, n_par - 1))                            # covariance of the calibration part of phi (positives and negatives are independent)
    cov_phi[:n_cells + 1, :n_cells + 1] = class_cov[0]
    cov_phi[n_cells + 1:, n_cells + 1:] = class_cov[1]
    J_cal, J_dep = J[:, :-1], J[:, -1]
    V_cal = np.einsum('ij,jk,ik->i', J_cal, cov_phi, J_cal)               # calibration noise
    V_dep = J_dep ** 2 * var_zbar                                         # noise of alpha_hat from which deployment points happen to be in the set
    if anchor:
        # Anchoring pins sum(Q) to N * alpha_hat.  alpha_hat's sampling wobble is shared with the true expected count given the scores,
        # so only the unshared part is error: subtract what the anchored total does not track.
        Q_free = item_estimates(phi_hat, False)                           # item estimates without anchoring
        var_h, var_q, cov_hq = h_dep.var(ddof=1), Q_free.var(ddof=1), np.cov(h_dep, Q_free)[0, 1]
        share = np.array([(Q[m] * (1 - Q[m])).sum() for m in masks]) / (Q * (1 - Q)).sum()     # share of the anchoring adjustment landing on each subset
        V_dep = np.maximum(J_dep ** 2 * var_h / n_dep + share ** 2 * n_dep * var_q - 2 * J_dep * share * cov_hq, 0.0)
    V_alea = np.array([(Q[m] * (1 - Q[m])).sum() for m in masks])         # label noise given the item probabilities (Poisson-binomial variance)
    T = np.array([Q[m].sum() for m in masks])
    V = V_alea + V_cal + V_dep

    # ---- 8. interval: negative binomial with mean T and variance V (normal if V is not above T) ----
    z_crit = norm.ppf(0.5 + level / 2)
    lo, hi = T - z_crit * np.sqrt(V), T + z_crit * np.sqrt(V)
    overdispersed = V > T * 1.0001
    r = T[overdispersed] ** 2 / (V[overdispersed] - T[overdispersed])
    p = r / (r + T[overdispersed])
    lo[overdispersed] = nbinom.ppf(0.5 - level / 2, r, p)
    hi[overdispersed] = nbinom.ppf(0.5 + level / 2, r, p)
    lo = np.maximum(lo, 0)
    return dict(T=T, lo=lo, hi=hi, sd=np.sqrt(V), V_alea=V_alea, V_cal=V_cal, V_dep=V_dep, alpha=alpha_hat, Q=Q, global_est=global_est)



def rescale_to_total(Q, target, eps=1e-12):
    """Shift Q on the logit scale so sum(Q) = target. Keeps ordering and (0,1)."""
    Q = np.clip(Q, eps, 1 - eps)
    target = float(np.clip(target, eps * len(Q), (1 - eps) * len(Q)))
    L = logit(Q)
    d = brentq(lambda d: expit(L + d).sum() - target, -50, 50)
    return expit(L + d)


def shift_membership(p, n1, eps=1e-12):
    """s_i = expit(logit(p_i) + delta) with sum(s_i) = n1."""
    n1 = float(np.clip(n1, eps * len(p), (1 - eps) * len(p)))
    L = logit(np.clip(p, eps, 1 - eps))
    d = brentq(lambda d: expit(L + d).sum() - n1, -60, 60)
    return expit(L + d)

def generate_data(dist1, dist0, N = 10_000, alpha = .5, train_test = True, test_size = .25, seed = None):

    rng = np.random.default_rng(seed)    # CHANGED: one generator for both classes (a shared integer seed coupled the two samples)
    X1 = dist1.rvs(size = int(alpha*N), random_state = rng)
    X0 = dist0.rvs(size = int((1-alpha)*N), random_state = rng)

    Y1 = [1 for i in range(int(alpha*N))]
    Y0 = [0 for i in range(int((1-alpha)*N))]

    X = np.concatenate([X1,X0], axis = 0)
    Y = np.concatenate([Y1,Y0])

    if train_test == True:
        X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=test_size, random_state=seed)
        return (X_train, Y_train), (X_test, Y_test)
    else:
        return (X,Y)

def adjust_probabilities(Y_probs, alpha_out, Y = None, norm = True, verbose = True, global_est = 'apccv', anchor = True, return_CI = True):    # CHANGED: anchor, return_alpha

    alpha_out, (p1, p0) = alpha_out

    bins = np.array([x for x in alpha_out.keys()])
    bin_idx = np.searchsorted(bins, Y_probs[:,1], side = 'right') - 1
    adjusted_probs = np.zeros_like(Y_probs)

    if global_est.lower() == 'apccv':
        alpha_global, pi_star = apccv(Y_probs[:,1], p1, p0)
    elif global_est.lower() == 'apcc':
        alpha_global = (Y_probs[:,1].mean() - p0.mean())/(p1.mean() - p0.mean())
    else:
        raise ValueError('Support only for APCC and APCCv global estimates.')

    for b in range(len(bins)):
        thresh, cm_true, interp = alpha_out[bins[b]]
        idx = (bin_idx == b)
        N_bin = idx.sum()
        if N_bin == 0:    # CHANGED: skip bins with no deployment points
            continue

        Y_probs_bin = Y_probs[idx,:]
        Z_bin = Y_probs_bin[:,1].mean()
        alpha_new, oor = interp(alpha_global)

        if Y is not None:
            N_pos = Y[idx].sum()

        if verbose: 
            print(' ')
            print('bin :', b), print('Bin size : ',N_bin)
            print('alpha_local :',alpha_new), print('alpha global:', alpha_global), print('OOR : ', oor)
            print(' ')

        N_p1 = Z_bin * N_bin

        A = np.diag([1 - alpha_new, alpha_new])
        B = np.diag([ N_bin / (N_bin - N_p1), N_bin / N_p1])
        M = A @ cm_true @ B

        if norm:
            norm_ =  M.sum(axis=0)
            if (norm_[0] == 0):
                M = M/(np.array([1, norm_[1]])[None,:])
            elif (norm_[1] == 0):
                M = M/(np.array([norm_[0], 1])[None,:])
            else:
                M = M/norm_[None,:]

        Q = M @ Y_probs_bin.T

        p_bin = Y_probs_bin[:, 1]
        nh1 = int((p_bin >= thresh).sum())

        s = shift_membership(p_bin, nh1)

        adjusted_probs[idx, 1] = M[1, 0] * (1 - s) + M[1, 1] * s                        # logit-shift fallback

        adjusted_probs[idx,0] = Y_probs_bin[:,1]

        if verbose:
            print("Estimate counts in bin:", Q[1,:].sum())
            if Y is not None:
                print("TRUE known count for this bin set:", N_pos)
            print(' ')
            print(' ')

    
    z = Y_probs[:,1]
    
    if return_CI:
        z = Y_probs[:, 1]
        out_dict = subset_intervals((alpha_out, (p1, p0)), z, [np.ones(len(z), bool)], anchor=anchor, level=0.95, global_est = global_est.lower())

    if anchor:
        adjusted_probs[:, 1] = rescale_to_total(adjusted_probs[:, 1], len(Y_probs) * alpha_global)

    if return_CI:
        return adjusted_probs, (out_dict['T'][0], out_dict['lo'][0], out_dict['hi'][0])
    return adjusted_probs




def closed_form_interp(Y, Y_probs, bins):
    Y = np.asarray(Y); p = np.asarray(Y_probs)[:, 1]
    K = len(bins) - 1
    b = np.clip(np.searchsorted(bins, p, side='right') - 1, 0, K - 1)    # right-open bins, same as adjust_probabilities
    pi1 = np.bincount(b[Y == 1], minlength=K) / (Y == 1).sum()           # fraction of calibration positives in bin k
    pi0 = np.bincount(b[Y == 0], minlength=K) / (Y == 0).sum()           # fraction of calibration negatives in bin k
    out = {}
    for k in range(K):
        def f(alpha, k=k):
            raw = np.asarray(alpha, dtype=float)
            a = np.clip(raw, 0.0, 1.0)
            D = a * pi1[k] + (1 - a) * pi0[k]
            val = np.divide(a * pi1[k], D, out=np.zeros_like(D, dtype=float), where=D > 0)
            return val, (raw != a)
        out[bins[k]] = f
    return out

def bin0_subedges(p_bin, y_bin, m=2, n_sub=4, min_zero_frac=0.25):
    pos = np.sort(p_bin[y_bin == 1])
    if len(pos) <= m + n_sub:
        return np.array([])
    T = pos[m]                                            # at most m positives strictly below T
    if (p_bin < T).mean() < min_zero_frac:                # no meaningful positive-free region: leave bin alone
        return np.array([])
    inner = np.quantile(pos[m:], np.linspace(0, 1, n_sub + 1)[1:-1])
    return np.unique(np.concatenate([[T], inner]))


def bin_end_subedges(p_bin, y_bin, end='top', m=2, n_sub=4, min_pure_frac=0.0):
    """Mirror of bin0_subedges. end='bottom': minority = positives, pure region below the (m+1)-th lowest positive.
       end='top': minority = negatives, pure region above the (m+1)-th highest negative.
       Sub-bin edges are quantiles of the minority class's calibration scores (equal minority mass per sub-bin)."""
    p_bin, y_bin = np.asarray(p_bin), np.asarray(y_bin)
    if end == 'bottom':
        s = np.sort(p_bin[y_bin == 1])
        if len(s) <= m + n_sub: return np.array([])
        T = s[m]
        inner = np.quantile(s[m:], np.linspace(0, 1, n_sub + 1)[1:-1])
        if (p_bin < T).mean() < min_pure_frac: return np.unique(inner)
    else:
        s = np.sort(p_bin[y_bin == 0])
        if len(s) <= m + n_sub: return np.array([])
        T = np.nextafter(s[-(m + 1)], np.inf)                   # at most m negatives at or above T
        inner = np.quantile(s[:len(s) - m], np.linspace(0, 1, n_sub + 1)[1:-1])
        if (p_bin >= T).mean() < min_pure_frac: return np.unique(inner)
    return np.unique(np.concatenate([inner, [T]]))


def build_gapcc(Y, Y_probs,
                lower_recur=.05, upper_recur=.94, n_times=100, N_rec=30, depth=0, min_bin_size=50, # params for threshold recursion
                lower_alpha=.05, upper_alpha=.95, n_alpha=1000, n_cpus=2, # params for estimate alpha
                n_runs = 50, N_perm = 500, top_subbins=True, rec=None, split_bins = True, alpha=.05, rec_log=None
                ):
    print('Generating thresholds...')
    print('NOTE: this may take a minute')
    print(' ')

    if rec is None:
        bins, t_stars = threshold_recursion(Y, Y_probs, lower=lower_recur, upper=upper_recur, n_times=100, N_rec=N_rec,
                                    depth=depth, min_bin_size=min_bin_size, N_perm=N_perm, alpha=alpha, log=rec_log)
    else: 
        bins, t_stars = rec 

    bins0 = np.array(bins)    # CHANGED: original bins, used below for the end sub-bin regions
    if not split_bins:
        bins = np.concat([bins, t_stars])
        bins.sort()
    print('Generating class imbalance curves...')
    print('NOTE: this also may take a minute')

    print(bins)
    p = Y_probs[:, 1]

    top_lo = bins0[-2]                                   # CHANGED: from the original bins; lower edge of the top bin, taken BEFORE any sub-edges are added
    idx0 = (p >= bins0[0]) & (p < bins0[1])
    idx_top = p >= top_lo

    new_edges = [bin0_subedges(p[idx0], Y[idx0])]
    if top_subbins:
        new_edges.append(bin_end_subedges(p[idx_top], Y[idx_top], end='top'))

    bins = np.sort(np.unique(np.concatenate([bins] + new_edges)))              # unique: no zero-width bins

    out = closed_form_interp(Y, Y_probs, bins)

    alpha_out = {}
    for i, upper in enumerate(bins[1:]):
        lower = bins[i]
        indx = (Y_probs[:,1] >= lower)*( Y_probs[:,1] < upper)
        Y_use = Y[indx]
        Y_probs_use = Y_probs[indx,:]

        t = tune_threshold(Y_use, Y_probs_use, lower=Y_probs_use.min(), upper=Y_probs_use.max(), n=n_times)

        interp = out[lower]

        _, cm_true, __ = confusion_matrix_jit(Y_use, Y_probs_use, thresh = t)

        alpha_out[lower] = (t, cm_true, interp)

    return alpha_out, (p[Y==1], p[Y==0])


PIS = np.arange(0.05, 0.96, 0.05)


def apccv(z, x1, x0, pis=PIS, p_cal=None):
    """APCCv (Tasche 2019, eq. A.10) on a logit-shifted score. z: deployment scores; x1, x0: calibration scores of positives / negatives.
       Returns (alpha_hat clipped to [0,1], pi*)."""
    eps = 1e-9; L = lambda s: logit(np.clip(s, eps, 1 - eps))
    p_cal = len(x1) / (len(x1) + len(x0)) if p_cal is None else p_cal
    Lz, L1, L0 = L(z), L(x1), L(x0); best, out = np.inf, (np.nan, np.nan)
    for pi in pis:
        d = logit(pi) - logit(p_cal); hz = expit(Lz + d); e1 = expit(L1 + d).mean(); e0 = expit(L0 + d).mean(); den = e1 - e0
        if abs(den) < 1e-9: continue
        crit = hz.var() / den ** 2
        if crit < best: best, out = crit, (float(np.clip((hz.mean() - e0) / den, 0, 1)), float(pi))
    return out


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
    cum_Y[1:] = np.cumsum(Y_sorted)

    N_targ = cum_Y[N]

    best_diff = 1e18
    t_star = lower
    for t in np.linspace(lower, upper, n):
        # find split index via searchsorted (p_sorted is sorted, so this is O(log N))
        idx = np.searchsorted(p_sorted, t)
        # predicted-negative group: [0, idx), predicted-positive: [idx, N)
        K_pos_side = N_targ - cum_Y[idx]          # true positives among predicted-positive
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

    return t_star


def scan_split(y_sorted, distinct, min_bin_size, min_class_count):
    """y_sorted: labels in score order. Returns (i, gain): split after the first i points, chosen to maximise the
       likelihood gain among admissible splits (each side >= min_bin_size points and >= min_class_count of each class,
       and the split must fall between distinct scores). (None, 0.0) if no admissible split exists."""
    N = len(y_sorted); K = y_sorted.sum()
    kL = np.cumsum(y_sorted)[:-1]; nL = np.arange(1, N); nR = N - nL; kR = K - kL
    gain = _nll(K, N) - (_nll(kL, nL) + _nll(kR, nR))
    ok = (distinct & (nL >= min_bin_size) & (nR >= min_bin_size)
          & (np.minimum(kL, nL - kL) >= min_class_count) & (np.minimum(kR, nR - kR) >= min_class_count))
    if not ok.any():
        return None, 0.0
    g = np.where(ok, gain, -np.inf); i = int(np.argmax(g))
    return i + 1, float(g[i])


def _admissible(Y, p, t, min_bin_size, min_class_count):
    lo = p < t; nL, nR = int(lo.sum()), int((~lo).sum())
    if nL < min_bin_size or nR < min_bin_size:
        return False
    kL, kR = Y[lo].sum(), Y[~lo].sum()
    return min(kL, nL - kL) >= min_class_count and min(kR, nR - kR) >= min_class_count


def _split_procedure(Y, P, order, ps, distinct, lower, upper, n_times, split_rule, edge_margin, min_bin_size, min_class_count):
    """The full selection procedure; used for the observed labels AND for every simulated null labelling.
       Returns (t, llr, how). t is None (llr = 0) when no admissible split exists."""
    p = P[:, 1]
    if split_rule in ('tuned', 'tuned_then_scan'):
        t = tune_threshold(Y, P, lower=lower, upper=upper, n=n_times)
        margin = edge_margin * (upper - lower)
        at_edge = (t - lower) < margin or (upper - t) < margin
        if (not at_edge) and _admissible(Y, p, t, min_bin_size, min_class_count):
            return float(t), float(split_and_return_ll(Y, P, t)), 'tuned'
        if split_rule == 'tuned':
            return None, 0.0, 'none'
    i, g = scan_split(Y[order], distinct, min_bin_size, min_class_count)
    if i is None:
        return None, 0.0, 'none'
    return float(ps[i]), g, 'scan'


def _threshold_recursion(Y, Y_probs, lower=.05, upper=.94, n_times=100,
                         N_rec=60, depth=0, min_bin_size=50, alpha=.05, N_perm=1_000, k_mi=5, log=None,
                         split_rule='tuned_then_scan', edge_margin=.05, min_class_count=20):
    """split_rule: 'tuned' (old behaviour), 'tuned_then_scan' (tuned threshold, scan if it is at the edge or inadmissible),
       or 'scan' (always the likelihood-maximising admissible split).
       Every branch that cannot be split, or whose split is not significant, stops as 'LR test not significant';
       when no admissible split exists the statistic is 0 and p = 1 (detail says which case)."""
    def stop(outcome, **kw):
        if log is not None:
            log.append(dict(depth=depth, N=len(Y), lower=float(lower), upper=float(upper), outcome=outcome, **kw))
        return []

    if depth >= N_rec:
        return stop('depth cap N_rec')
    if len(Y) < 2 * min_bin_size:
        return stop('LR test not significant', pval=1.0, detail='segment too small to test')

    p = Y_probs[:, 1]
    order = np.argsort(p, kind='stable'); ps = p[order]; distinct = ps[1:] > ps[:-1]
    args = (Y_probs, order, ps, distinct, lower, upper, n_times, split_rule, edge_margin, min_bin_size, min_class_count)
    t_star, llr, how = _split_procedure(Y, *args)
    if t_star is None:
        return stop('LR test not significant', pval=1.0, detail='no admissible split')

    pr = Y.mean(); null = np.empty(N_perm)
    for s in range(N_perm):
        Ysim = np.random.binomial(1, pr, size=len(Y)).astype(Y.dtype)
        null[s] = _split_procedure(Ysim, *args)[1]
    pval = float((np.sum(null >= llr) + 1) / (N_perm + 1))
    if pval > alpha:
        return stop('LR test not significant', t_star=t_star, llr=float(llr), pval=pval, detail='tested', split_by=how)

    indx_low = (p < t_star); indx_high = ~indx_low
    if log is not None:
        log.append(dict(depth=depth, N=len(Y), lower=float(lower), upper=float(upper), outcome='split',
                        t_star=t_star, llr=float(llr), pval=pval, split_by=how))
    Y_low, Y_probs_low = Y[indx_low], Y_probs[indx_low, :]
    Y_high, Y_probs_high = Y[indx_high], Y_probs[indx_high, :]
    eps_low = 0.01 * (Y_probs_low[:, 1].max() - Y_probs_low[:, 1].min())
    eps_high = 0.01 * (Y_probs_high[:, 1].max() - Y_probs_high[:, 1].min())
    kw = dict(n_times=n_times, N_rec=N_rec, depth=depth + 1, min_bin_size=min_bin_size, alpha=alpha, N_perm=N_perm,
              log=log, split_rule=split_rule, edge_margin=edge_margin, min_class_count=min_class_count)
    left = _threshold_recursion(Y_low, Y_probs_low, lower=Y_probs_low[:, 1].min() + eps_low,
                                upper=Y_probs_low[:, 1].max() - eps_low, **kw)
    right = _threshold_recursion(Y_high, Y_probs_high, lower=Y_probs_high[:, 1].min() + eps_high,
                                 upper=Y_probs_high[:, 1].max() - eps_high, **kw)
    return [t_star] + left + right


def threshold_recursion(Y, Y_probs, lower=.05, upper=.94, n_times=100, N_rec=60, depth=0, min_bin_size=50,
                        N_perm=1000, alpha=.05, log=None, split_rule='tuned_then_scan', edge_margin=.05, min_class_count=20):
    lst_out = _threshold_recursion(Y, Y_probs, lower=lower, upper=upper, n_times=n_times, N_rec=N_rec, depth=depth,
                                   min_bin_size=min_bin_size, alpha=alpha, N_perm=N_perm, log=log,
                                   split_rule=split_rule, edge_margin=edge_margin, min_class_count=min_class_count)
    lst_out = enforce_odd_count(lst_out)
    lst_out = np.sort(np.append(lst_out, [0, 1]))
    return (lst_out[0::2], lst_out[1::2])


def summarize_stops(log):
    if not log:
        print("log is empty: the recursion did not run in this call (was rec= passed in?)"); return
    stops = [r for r in log if r['outcome'] != 'split']
    print(f"{sum(r['outcome'] == 'split' for r in log)} splits ({sum(r.get('split_by') == 'scan' for r in log if r['outcome'] == 'split')} by scan), "
          f"{len(stops)} stopped branches, deepest node at depth {max(r['depth'] for r in log)}")
    keys = sorted({(r['outcome'], r.get('detail', '')) for r in stops}, key=lambda k: -sum((r['outcome'], r.get('detail', '')) == k for r in stops))
    for k in keys:
        rows = [r for r in stops if (r['outcome'], r.get('detail', '')) == k]
        line = f"  {len(rows):3d}  {k[0]}" + (f" [{k[1]}]" if k[1] else "") + f"   (segment sizes: median {int(np.median([r['N'] for r in rows]))}, min {min(r['N'] for r in rows)})"
        if k[1] == 'tested':
            pv = [r['pval'] for r in rows]; line += f"; p-values: median {np.median(pv):.2f}, min {min(pv):.2f}"
        print(line)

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

def _nll(k, n):
    pp = np.clip(k / n, 1e-10, 1 - 1e-10)
    return -k * np.log(pp) - (n - k) * np.log(1 - pp)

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
