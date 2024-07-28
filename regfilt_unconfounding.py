import numpy as np
import numpy.ma as ma

def r2_score(Ytrue, Ypred):
    numerator = np.nansum((Ytrue - Ypred) ** 2, axis=0)
    denominator = np.nansum((Ytrue - np.nanmean(Ytrue, axis=0)) ** 2, axis=0)
    valid_score = (numerator != 0) & (denominator != 0)
    r2 = 1 - np.divide(numerator, denominator, out=np.zeros_like(numerator), where=valid_score)
    return np.average(r2)

def _regress_predict(X, Y):
    X_demeaned = X - np.mean(X, axis=0)
    beta = np.dot(np.linalg.pinv(X_demeaned), Y)
    Ypred = np.dot(X_demeaned, beta)
    return Ypred, beta

def _regfilt_simple(X, Y):
    return _regress_predict(X, Y)

def _regfilt_missing(X, Y):
    def regress_missing(X,y):
        not_missing = ~np.isnan(y)
        ypred = np.empty_like(y)
        ypred[~not_missing] = np.nan
        ypred[not_missing],beta = _regress_predict(X[not_missing,:],y[not_missing])
        return ypred, beta
    rp = [regress_missing(X, y) for y in Y.T]
    Ypred, beta = zip(*rp)
    return np.stack(Ypred, axis=1), np.hstack(beta)

def _regfilt_impute(X, Y):
    mu = ma.array(Y, mask=np.isnan(Y)).mean(axis=0)
    Y = np.where(np.isnan(Y), 0.0, Y - mu)
    return _regress_predict(X, Y)

def regfilt(X, Y, return_all=False): # if you change it in True from the call_and_run...py (not here!), you can get betas, R2 scores, and the unconfounded data matrix (to check explained variance with r2 and plot/visualize the betas -how the confounder explains the variance-)
    X = np.asarray(X)
    Y_orig = Y
    Y = np.asarray(Y)

    any_missing = np.isnan(Y).any()
    if any_missing:
        Ypred, beta = _regfilt_missing(X, Y)
    else:
        Ypred, beta = _regfilt_simple(X, Y)

    Z = Y_orig - Ypred

    if return_all:
        mu = np.nanmean(Y, axis=0)
        return Z, beta, r2_score(Y - mu, Ypred)
    else:
        return Z
