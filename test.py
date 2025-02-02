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
logging.getLogger().setLevel(logging.INFO)





def _estimate_imbalance_2(model, X, Y, alpha, thresh):
    # if N_targ > len(X):
    #     raise ValueError('Target sample size can not be greater than test set\n For Target size greater than test set, try subsampling')
    pos_class = 0
    df = pl.DataFrame(X, schema = [f'feature{i}' for i in range(X.shape[1])])
    df = df.with_columns(pl.Series('class', Y))
    df_pos = df.filter(pl.col('class') == pos_class)
    df_neg = df.filter(pl.col('class') == 1-pos_class)

    
    
    outs = np.zeros(shape = (50,3))
    for k in range(50):

        if len(df_pos)<=len(df_neg):
            Z0 = df_pos.sample(n = alpha*len(df_pos)).to_numpy()
            Z1 = df_neg.sample(n = (1-alpha)*len(df_pos)).to_numpy()
            X0, Y0 = Z0[:,:-1], Z0[:,-1]
            X1, Y1 = Z1[:,:-1], Z1[:,-1]
            
        elif len(df_pos)>len(df_neg):
            Z1 = df_neg.sample(n = (1-alpha)*len(df_neg)).to_numpy()
            Z0 = df_pos.sample(n = alpha*len(df_neg)).to_numpy()
            X0, Y0 = Z0[:,:-1], Z0[:,-1]
            X1, Y1 = Z1[:,:-1], Z1[:,-1]
        X = np.concatenate([X0, X1], axis = 0)
        Y = np.concatenate([Y0, Y1], axis=0)
    
        Y_probs = model.predict_proba(X)
        
        if pos_class == 0:
            Y_pred = (Y_probs[:,0] <= thresh).astype(int)
            n_p1 = Y_probs[:,0].sum()
        elif pos_class == 1:
            print('aaa')
            Y_pred = (Y_probs[:,1] >= thresh).astype(int)
            n_p1 = Y_probs[:,1].sum()
            
        cm_true = confusion_matrix(Y, Y_pred, normalize = 'true')

        A  = np.diag([alpha, (1-alpha)])
    #    n_p1 = (y_probs <= thresh).astype(int).sum(axis=0)[0]
    #    n_p1 = Y_probs.sum(axis=0)[0]
        
        B = np.diag([len(X)/n_p1,len(X)/(len(X)-n_p1)])
                                            
        M = A @ cm_true @ B
    
        N1, N0 = 1/M.sum(axis=0)
        tpr = cm_true[0,0]
        
        outs[k,:] =[Y_probs.sum(axis=0)[0]/len(Y_probs), alpha / (N1*tpr + N0*(1-tpr)), alpha]
    
    return outs.mean(axis=0)



def estimate_alpha_2(model, X, Y, thresh, lower = .01, upper = .99, n_alpha = 1000, n_cpus = 2, fit = 'linreg'):
    if n_cpus > 1:
        inputs = [(model, X,Y ,alpha, thresh) for alpha in np.linspace(lower, upper, n_alpha)]
        pool = mp.Pool(n_cpus)
        out = pool.starmap(_estimate_imbalance_2, inputs)
        out = np.array(out)
    else: 
        out = np.zeros(shape = (n_alpha, 2))
        for i,a in enumerate(np.linspace(lower, upper, n_alpha)):
            out[i,:] = _estimate_imbalance_2(model, X, Y, a, thresh)
    return out


def _estimate_imbalance_torch(model,annotation_df, alpha, thresh, pos_class = 1):
    label_dict = {'parasitized' : 1, 'uninfected' : 0}
    mean, std, im_size = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 224
    tfs = T.Compose([T.Resize((im_size, im_size)),T.ToTensor(), T.Normalize(mean = mean, std = std)])
    
    df_par = df_test_labels.query('cell == "parasitized"')
    df_un = df_test_labels.query('cell == "uninfected"')
    
    frac = lambda f,N, N0 : (f*N)/((1-f)*N0)

    if alpha < .5 :
        N = len(df_un)
        N0 = len(df_par)
        df = pd.concat([df_par.sample(n = int(frac(alpha, N, N0)*len(df_par))), df_un])
    elif alpha > .5:
        N = len(df_par)
        N0 = len(df_un)
        df = pd.concat([df_un.sample(n = int(frac(1-alpha, N, N0)*len(df_par))), df_par])
    elif alpha == .5:
        df = pd.concat([df_par, df_un])
    
    PATH = './Cell_image_dataset/test/'
    
    test_data = CellImage(df, PATH, transform = tfs) 

    test_loader = DataLoader(test_data, batch_size = 64, shuffle = True)


    Y_probs = np.zeros(shape = (len(test_data), 2))
    Y = []
    
    with torch.no_grad():
        idx = 0
        for data in test_loader:
            X, labels = data
            
            labels = torch.tensor([label_dict[x] for x in labels])
            # calculate outputs by running images through the network
            outputs = model(X)


            Y.extend(list(labels))
            Y_probs[idx:idx+len(labels),:] = outputs
            idx += len(labels)


    if pos_class == 0:
        Y_pred = (Y_probs[:,0] <= thresh).astype(int)
        n_p1 = Y_probs[:,0].sum()
    elif pos_class == 1:
        Y_pred = (Y_probs[:,1] >= thresh).astype(int)
        n_p1 = Y_probs[:,1].sum()
        
    cm_true = confusion_matrix(Y, Y_pred, normalize = 'true')

    if pos_class == 0:
        A  = np.diag([alpha, (1-alpha)])
        B = np.diag([len(Y)/n_p1,len(Y)/(len(Y)-n_p1)])
        tpr = cm_true[0,0]
    elif pos_class == 1:
        A  = np.diag([(1-alpha),alpha])
        B = np.diag([len(Y)/(len(Y)-n_p1), len(Y)/n_p1,])
        tpr = cm_true[1,1]
                                        
    M = A @ cm_true @ B

    N1, N0 = 1/M.sum(axis=0)
    
    outs[k,:] =[Y_probs.sum(axis=0)[pos_class]/len(Y_probs), alpha / (N1*tpr + N0*(1-tpr)), alpha]

    return outs


def estimate_alpha_torch(model, X, Y, thresh, lower = .01, upper = .99, n_alpha = 500, n_cpus = 2, fit = 'linreg'):
    if n_cpus > 1:
        inputs = [(model, X,Y ,alpha, thresh) for alpha in np.linspace(lower, upper, n_alpha)]
        pool = mp.Pool(n_cpus)
        out = pool.starmap(_estimate_imbalance_torch, inputs)
        out = np.array(out)
    else: 
        out = np.zeros(shape = (n_alpha, 2))
        for i,a in enumerate(np.linspace(lower, upper, n_alpha)):
            out[i,:] = _estimate_imbalance_2(model, X, Y, a, thresh)
    return out


def _estimate_imbalance(model, X, Y, alpha):
    # if N_targ > len(X):
    #     raise ValueError('Target sample size can not be greater than test set\n For Target size greater than test set, try subsampling')
    pos_class = 0
    df = pl.DataFrame(X, schema = [f'feature{i}' for i in range(X.shape[1])])
    df = df.with_columns(pl.Series('class', Y))
    df_pos = df.filter(pl.col('class') == pos_class)
    df_neg = df.filter(pl.col('class') == 1-pos_class)
    alpha_t = len(df_pos)/(len(df_pos) + len(df_neg))
    
#    n_sample_0 = alpha*N_targ
#    n_sample_1 = (1-alpha)*N_targ
    
    outs = np.zeros(shape = 10)
    for k in range(10):
        if len(df_pos)<=len(df_neg):
            X0 = df_pos.sample(n = alpha*len(df_pos)).to_numpy()[:,:-1]
            X1 = df_neg.sample(n = (1-alpha)*len(df_pos)).to_numpy()[:,:-1]
        elif len(df_pos)>len(df_neg):
            X1 = df_neg.sample(n = (1-alpha)*len(df_neg)).to_numpy()[:,:-1]
            X0 = df_pos.sample(n = alpha*len(df_neg)).to_numpy()[:,:-1]

        X = np.concatenate([X0, X1], axis = 0)
    
        Y_probs = model.predict_proba(X)

        
        
        outs[k] = Y_probs.sum(axis=0)[0]/len(Y_probs)
        
    
    return [outs.mean(), alpha, outs.std()]

def _fit_cubic_spline(z):
    z = list(z)
    z.sort(key=f.First)
    z = np.array(z)
    cs = interp.CubicSpline(z[:,0], z[:,1])
    return cs

def _fit_linear(z):
    linear = LinearRegression()
    linear.fit(z[:,0].reshape(-1,1), z[:,1].reshape(-1,1))
    theta, b = linear.coef_, linear.intercept_
    f = lambda x: theta*x + b
    return f

def _fit_linear(z):
    linear = LinearRegression()
    linear.fit(z[:,0].reshape(-1,1), z[:,1].reshape(-1,1))
    theta, b = linear.coef_, linear.intercept_
    f = lambda x: theta*x + b
    return f


def estimate_alpha(model, X, Y, lower = .01, upper = .99, n_alpha = 500, n_cpus = 2, fit = 'linreg'):
    if n_cpus > 1:
        inputs = [(model, X,Y ,alpha) for alpha in np.linspace(lower, upper, n_alpha)]
        pool = mp.Pool(n_cpus)
        out = pool.starmap(_estimate_imbalance, inputs)
        out = np.array(out)
    else: 
        out = np.zeros(shape = (n_alpha, 2))
        for i,a in enumerate(np.linspace(lower, upper, n_alpha)):
            out[i,:] = _estimate_imbalance(model, X, Y, a)

    if fit == 'linreg':
        f = _fit_linear(out)
    elif fit == 'cubic':
        f = _fit_cubic_spline(out)
    return [f, out]
#    return out

def alpha_error(model, X, Y, f, alpha):
    pos_class = 0
    df = pl.DataFrame(X, schema = [f'feature{i}' for i in range(X.shape[1])])
    df = df.with_columns(pl.Series('class', Y))
    df_pos = df.filter(pl.col('class') == pos_class)
    df_neg = df.filter(pl.col('class') == 1-pos_class)
    alpha_t = len(df_pos)/(len(df_pos) + len(df_neg))
    
    outs = np.zeros(shape = 10)
    for k in range(10):
        if len(df_pos)<=len(df_neg):
            X0 = df_pos.sample(n = alpha*len(df_pos)).to_numpy()[:,:-1]
            X1 = df_neg.sample(n = (1-alpha)*len(df_pos)).to_numpy()[:,:-1]
            
        elif len(df_pos)>len(df_neg):
            X1 = df_neg.sample(n = (1-alpha)*len(df_neg)).to_numpy()[:,:-1]
            X0 = df_pos.sample(n = alpha*len(df_neg)).to_numpy()[:,:-1]

        X = np.concatenate([X0, X1], axis = 0)
    
        Y_probs = model.predict_proba(X)

        z = Y_probs.sum(axis=0)[0]/len(Y_probs)
        outs[k] = f(z)
    
    return [outs.mean(), alpha, outs.std()]

    
def generate_data(dist1, dist2, N = 10_000, alpha = .5, train_test = True, test_size = .25, seed = None):
                  
    X1 = dist1.rvs(size = int(alpha*N))
    X2 = dist2.rvs(size = int((1-alpha)*N))

    Y1 = [0 for i in range(int(alpha*N))]
    Y2 = [1 for i in range(int((1-alpha)*N))]

    X = np.concatenate([X1,X2], axis = 0)
    Y = np.concatenate([Y1,Y2])
     
    if train_test == True:
        X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=test_size, random_state=seed)
        return (X_train, Y_train), (X_test, Y_test)
    else:
        return (X,Y)


def conf_matrix(Y_test, Y_pred):
    cm = confusion_matrix(Y_test, Y_pred, normalize=None)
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
    

def tune_threshold(Y_test, y_test_probs,lower = .05, upper = .95, n = 100):
    N_targ = (1-Y_test).sum()
    results = np.zeros(shape = (n, 2))
    for i,t in enumerate(np.linspace(lower, upper, n)):
        _, __, cm = conf_matrix(Y_test, (y_test_probs[:,0] <= t).astype(int))
        
        results[i, :] = [t, np.abs(N_targ-cm @ y_test_probs.sum(axis=0))[0]]
        
    idx = results[:,1].argmin()
    t_star = results[idx,0]
    
    cm,cm_true, cm_pred = conf_matrix(Y_test, (y_test_probs[:,0] <= t_star).astype(int))
    
    return (cm, cm_true, cm_pred, t_star)

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description = 'Estimates the number of events in a cohort'
        'using a machine learning classification model'
        'and Poisson or Poisson-Binomial distributions.'
    )

    parser.add_argument('--test', dest = 'test', type=bool, default = True, required = True, help='Calculate metrics on toy data under a variety of experimental conditions')
    
    parser.add_argument('--N', '-n', dest = 'N',type = int,
                        default = 100_000, help = 'Number of samples for test and train set')
    
    parser.add_argument('--alpha', '-a', type = float, dest = 'alpha', default = .5, 
                        help = 'Percent of total samples in validation to estimate')
    
    parser.add_argument('--frac_test', '-ft', dest = 'frac', default = .25,
                        help = 'fraction of data used for confusion matrix construction/tuning, and imbalance estimates')
    parser.add_argument('--dist', '-d', dest = 'd', type = float, default = 1,
                        help = 'Distance between means of toy data')
    
    parser.add_argument('--prob1_type', '-p1', dest = 'prob1_type', type = str, default = 'gaussian', 
                        help = 'type of distribution for toy data in class 1')
    
    parser.add_argument('--prob0_type', '-p0', dest = 'prob0_type', type = str, default = 'gaussian',
                        help = 'type of distribution for toy data in class 0')
    parser.add_argument('--sig_ratio', '-sr', dest = 'sig', type = float, default = 3, 
                        help = 'ratio of second moments in test data distribution')
    
    parser.add_argument('--fit', '-f', dest ='fit', type = str, default = 'linreg', 
                         help = 'Method for fitting class imbalance curve')
    
    parser.add_argument('--n_runs', '-nr', dest = 'n_runs', type = int, default = 20,
                         help = 'Number of independent runs to quantify error distributions')
    
    parser.add_argument('--n_cpus', '-ncpus', dest = 'n_cpus', type = int, default = 2, 
                         help = 'Number of CPUS for computation')
    
    parser.add_argument('--N_val', '-nv', dest = 'N_val',type = int, default = 10_000,
                        help = 'Number of samples for validation')
    
    parser.add_argument('--alpha_v', '-av', dest = 'alphav', type = float, default = .5,
                        help = 'Percent of total samples in validation to estimate')
    
    parser.add_argument('--dim',  dest = 'dim', default = 5, 
                        help = 'Dimension of toy data')
    
    parser.add_argument('--model', '-m', dest = 'model_type', type = str, default = 'xgboost')
    
    parser.add_argument('--out_dir', '-out', dest = 'out_dir', type = str, default = './')

    ######## ADD THESE FOR INPUTING THE REAL DATA!! ###########
#    parser.add_argument('--input', '-i', dest = 'input', required = False, 
#                        help='Path to real data on which to 
    
    args = parser.parse_args()

    if args.test == True:
        n_times = args.n_runs
        d = args.d
        alpha = args.alpha
        alphav_true = args.alphav
        dim = args.dim
        N = args.N
        Nv = args.N_val;
        
        ####### ADD MORE FUNCTIONALITY, MAYBE ##########
        models = {'logistic': LogisticRegression(), 
                  'xgboost' : xgb.XGBClassifier(objective='binary:logistic', eval_metric = 'logloss'),
                  'neural' : MLPClassifier()
                 }
        

        #outs = np.zeros(shape = (n_times, 2))
        
        
        #mu1 = np.zeros(shape = dim)
        #mu2 = (d/np.sqrt(dim))*np.ones(shape = dim)
        #sig1 = np.eye(dim)
        #sig2 = np.eye(dim)
        
        
        if args.prob1_type == 'gaussian':
            mu1 = np.zeros(shape = dim)
            sig1 = 1
            prob1 = stats.multivariate_normal(mean = mu1, cov = sig1)
        else: 
            raise ValueError(f'distribution type {args.prob1_type} is an unsupported distribution')
            
        if args.prob0_type == 'gaussian':
            mu0 = (d/np.sqrt(dim))*np.ones(shape = dim)
            sig0 = args.sig
            prob0 = stats.multivariate_normal(mean = mu0, cov = sig0)
        else: 
            raise ValueError(f'distribution type {args.prob0_type} is an unsupported distribution')
        

        if os.path.isdir(f'{args.out_dir}{alpha}/') == False:
            os.mkdir(f'{args.out_dir}{np.round(alpha,4)}/')
        
        fit = args.fit
        model_use = args.model_type
        thresh = .5

        (X_train, Y_train), (X_test, Y_test) = generate_data(prob1, prob0, alpha = alpha, N=N, test_size = args.frac)

        X_train = X_train.reshape(-1,dim)
        X_test = X_test.reshape(-1,dim)

        model = models[model_use]
        model.fit(X_train, Y_train)
        
        y_train_proba = model.predict_proba(X_train)
        y_proba=model.predict_proba(X_test)
        y_pred = (y_proba[:,0] <= thresh).astype(int)

        cm, cm_true, cm_pred, tstar = tune_threshold(Y_test, y_proba, lower = .05, upper = .95, n = 100)
        thresh = tstar
        
        logging.info('Starting runs')
        
        err_theory = lambda alphav_real, Nv_real, ppv, norm1, norm0, alpha_err: [np.sqrt(alphav_real*Nv_real*(norm1*ppv + norm0*(1-ppv)))*(1-1/(norm1*ppv + norm0*(1-ppv))) , alpha_err * np.sqrt(Nv_real*(norm1*ppv + norm0*(1-ppv))/alphav_real)]
        
        errors_theory = np.zeros(shape = (n_times, 2))
        start = time()
    
        vals = estimate_alpha_2(model, X_test, Y_test, n_cpus = args.n_cpus,thresh = tstar, fit = fit)
        pl.DataFrame(vals, schema = ['model', 'alpha_adj', 'alpha']).write_csv(f'{args.out_dir}{np.round(alpha,4)}/alpha_vals.csv')

        idx0 = np.where(Y_test==0)[0]
        idx1 = np.where(Y_test==1)[0]
        
        tpr_h, fpr_h = cm_true[0,0], cm_true[1,0]
        tpr_s, fpr_s = y_proba[idx0, :].sum(axis=0)[0]/len(idx0), y_proba[idx1,:].sum(axis=0)[0]/len(idx1)
        print((tpr_h, fpr_h), (tpr_s, fpr_s))
        
        stop = time()

        logging.info(f'Estimate took {np.round((stop-start)/60, 4)} minutes')
        outs, a_adj, a = vals[:,0], vals[:,1], vals[:,2]

        x = [[x,a_adj[i]] for i,x in enumerate(outs)]
        x.sort()
        y=[z[1] for z in x]
        x=[z[0] for z in x]
        for alphav_true in np.linspace(.01,.99, 99):
            ests = np.zeros(shape = (n_times, 5))
            errs = np.zeros(shape = (n_times, 8))
            for i in range(n_times):
                (X_val, Y_val) = generate_data(prob1, prob0, N = Nv, alpha = alphav_true, train_test = False)
                X_val = X_val.reshape(-1,dim)
            
                y_probs=model.predict_proba(X_val)
            #        est_int[i,:] = [y_probs[:,0].sum()/Nv, alphav]            
    #            
                
                z = y_probs.sum(axis=0)[0]/y_probs.shape[0]
                n_p1 = y_probs.sum(axis=0)[0]
                alphav = np.interp(z, x, y)
#                alphav = (z-fpr_s)/(tpr_s-fpr_s)
                
                cnts = np.unique(Y_val, return_counts = True)[1][0]
                
                A  = np.diag([alphav, (1-alphav)])
                
                B = np.array([[len(X_val)/n_p1, 0], [0, len(X_val)/(len(X_val)-n_p1)]])                                   
                M = A @ cm_true @ B
                N1, N0 = 1/M.sum(axis=0)

#                alphav = alphav/(N1*tpr_s +N0*(1-tpr_s))
##                alphav = alphav/(N1*tpr_h +N0*(1-tpr_h))

#                A  = np.diag([alphav, (1-alphav)])
                
#                B = np.array([[len(X_val)/n_p1, 0], [0, len(X_val)/(len(X_val)-n_p1)]])                                   
#                M = A @ cm_true @ B
#                N1, N0 = 1/M.sum(axis=0)


                
                tpr = cm_true[0,0]

                theory_err = err_theory(alphav_true, Nv, tpr, N1, N0, alphav-alphav_true)
                errors_theory[i,:] = theory_err
                
                M = M/M.sum(axis=0)[None,:]
                
                est = (M @ y_probs.T).T
            
                var = (est[:,0]*est[:,1]).sum(axis=0)
                mean = est[:,0].sum(axis=0)
                
  

 
                
                unadj_est = n_p1
                unadj_var = (y_probs[:,0]*y_probs[:,1]).sum()
            
                determ_est = (y_probs[:,0] <= thresh).astype(int).sum()

      
                apcc = Nv* (unadj_est/Nv-fpr_s)/(tpr_s-fpr_s)
                acc = Nv*(determ_est/Nv-fpr_h)/(tpr_h-fpr_h)
                                                       

                ests[i,:] = [mean, apcc, unadj_est, determ_est, acc]
                
                err_crop_pois = -(cnts - mean)/np.sqrt(mean)
                err_crop_binom = -(cnts - mean)/np.sqrt(var)
                err_pcc_pois = -(cnts - unadj_est)/np.sqrt(unadj_est)
                err_pcc_binom = -(cnts - unadj_est)/np.sqrt(unadj_var)
                err_apcc_pois = -(cnts - apcc)/np.sqrt(apcc)
                err_cc = -(cnts - determ_est)/np.sqrt(determ_est)
                err_acc = -(cnts - acc)/np.sqrt(acc)
                
            
                errs[i,:] = [err_crop_pois, sum(theory_err), err_crop_binom, err_pcc_pois, err_pcc_binom, err_apcc_pois, err_cc, err_acc]


            print(alphav_true*Nv, ests.mean(axis=0))
            if os.path.isdir(f'./{np.round(alpha,4)}/estimates') == False:
                os.mkdir(f'./{np.round(alpha,4)}/estimates')
            if os.path.isdir(f'./{np.round(alpha,4)}/errors') == False:
                os.mkdir(f'./{np.round(alpha,4)}/errors')
            if os.path.isdir(f'./{np.round(alpha,4)}/theory') == False:
                os.mkdir(f'./{np.round(alpha,4)}/theory')
           
            df = pl.DataFrame(errs,schema = ['crop_error_poisson', 'theory_error', 'crop_error_binom', 'PCC_error_poisson', 'PCC_error_binom', 'APCC_error_pois', 'CC_error_pois', 'ACC_error_pois'])
#            df.write_csv(f'{args.out_dir}{np.round(alpha,4)}/errors/estimate_errors_{np.round(alphav_true,4)}.csv')

            df_est = pl.DataFrame(ests, schema = ['crop', 'apcc', 'pcc', 'cc', 'acc'])
#            df_est.write_csv(f'{args.out_dir}{np.round(alpha,4)}/estimates/estimates_{np.round(alphav_true,4)}.csv')

            df_theory = pl.DataFrame(errors_theory, schema=['normalization', 'interpolation'])
#            df_theory.write_csv(f'{args.out_dir}{np.round(alpha,4)}/theory/theory_error_{np.round(alphav_true,4)}.csv')


if __name__ == '__main__':
    main()
