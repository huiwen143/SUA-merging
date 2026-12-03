"""CTC, QC/EIVD and covariance-weight numerical helpers; no file I/O."""
import numpy as np
from .config import CTC_FILL, CTC_NOT_APPLICABLE

def mean(a, axis):
    good = np.isfinite(a)
    n = good.sum(axis=axis)
    return np.divide(np.where(good, a, 0).sum(axis=axis, dtype=np.float64), n,
                     out=np.full(n.shape, np.nan), where=n > 0)


def moments(x, common=False):
    """MATLAB nanmean anomalies, then pairwise products; optional TC common mask."""
    mu = mean(x, 1)
    z = x.astype(np.float64) - mu[:, None, :]
    if common:
        z = np.where(np.isfinite(x).all(axis=2)[:, :, None], z, np.nan)
    n, _, k = x.shape
    cov = np.empty((n, k, k), np.float64)
    for i in range(k):
        for j in range(i, k):
            cov[:, i, j] = cov[:, j, i] = mean(z[:, :, i] * z[:, :, j], 1)
    return cov, mu


def fill_ctc_from_sources(labels, x, coverage, c):
    """Numerical helper retained from v1; see README for assumptions."""
    missing = coverage[:, None] & ~np.isin(labels, [-1, 1])
    method = np.zeros(labels.shape, np.uint8)
    method[coverage[:, None] & ~missing] = 1
    for col, code in ((3, 4), (0, 2), (2, 3)):
        source = x[:, :, col]
        use = missing & np.isfinite(source) & (source >= 0)
        labels[use] = np.where(source[use] <= c.ctc_threshold, -1, 1)
        method[use] = code
        missing[use] = False
    if missing.any():
        grid, day = np.argwhere(missing)[0]
        raise ValueError(f'CTC-M fallback has no valid IMERG/ERA5/CPC: {int(missing.sum())} '
                         f'grid-days unavailable; first block-local grid={grid}, day={day}')
    if not np.isin(labels[coverage], [-1, 1]).all():
        raise ValueError('CPC-domain CTC-M must contain only -1 and 1')
    return labels, method


def ctc(x, coverage, c):
    """Port of CTC_M(Y,0.5,1.5), using ERA5/CPC/IMERG as requested.

    cov uses n-1 on complete triples; v=sqrt(abs(ratio))**power; score<=0 dry.
    Unlike MATLAB, missing triples or failed grid fits use CPC -> satellite -> ERA5
    via fill_ctc_from_sources. CPC-domain output is strictly binary or raises;
    outside the CTC routing domain remains -126. CTC tie is dry.
    """
    n, t, _ = x.shape
    labels = np.full((n, t), CTC_NOT_APPLICABLE, np.int8)
    weights = np.full((n, 3), np.nan, np.float64)
    ids = np.flatnonzero(coverage)
    if not len(ids):
        return labels, weights, np.zeros(labels.shape, np.uint8)
    a = x[ids][:, :, [2, 3, 0]]
    complete = np.isfinite(a).all(axis=2)
    binary = np.where(np.isfinite(a), np.where(a <= c.ctc_threshold, -1., 1.), np.nan)
    masked = np.where(complete[:, :, None], binary, np.nan)
    mu = mean(masked, 1)
    z = np.where(complete[:, :, None], binary - mu[:, None, :], 0)
    count = complete.sum(axis=1)
    q = np.einsum('gti,gtj->gij', z, z) / np.maximum(count[:, None, None] - 1, 1)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        v = np.column_stack([q[:, 0, 1] * q[:, 0, 2] / q[:, 1, 2],
                             q[:, 0, 1] * q[:, 1, 2] / q[:, 0, 2],
                             q[:, 1, 2] * q[:, 0, 2] / q[:, 0, 1]])
        v = np.sqrt(np.abs(v)) ** c.ctc_power
        w = v / v.sum(axis=1, keepdims=True)
    good = (count >= c.min_samples) & np.isfinite(w).all(axis=1)
    w[~good] = np.nan
    score = np.einsum('gtk,gk->gt', np.where(complete[:, :, None], binary, 0),
                      np.nan_to_num(w))
    m = np.full((len(ids), t), CTC_FILL, np.int8)
    valid = complete & good[:, None]
    m[valid] = np.where(score[valid] <= 0, -1, 1)
    labels[ids], weights[ids] = m, w
    labels, method = fill_ctc_from_sources(labels, x, coverage, c)
    return labels, weights, method


def weight_matrix(e, return_mode=False):
    """Batched constrained fallback: covariance solve, then diagonal, then invalid.

    Invalid/negative variances are rejected. Indefinite or negative-weight full
    covariance falls back to its diagonal, matching the MATLAB design intent.
    """
    n, k, _ = e.shape
    out = np.zeros((n, k), np.float64)
    mode = np.zeros(n, np.uint8)
    diag = np.diagonal(e, axis1=1, axis2=2)
    finite = np.isfinite(e).all(axis=(1, 2)) & (diag > 0).all(axis=1)
    ids = np.flatnonzero(finite)
    if not len(ids):
        return (out, finite, mode) if return_mode else (out, finite)
    matrices = (e[ids] + e[ids].transpose(0, 2, 1)) / 2
    try:
        eig = np.linalg.eigvalsh(matrices)
        good = (eig[:, 0] > np.maximum(eig[:, -1], 1e-30) * 1e-12)
    except np.linalg.LinAlgError:
        good = np.zeros(len(ids),bool)
    inverse_var = 1 / diag[ids]
    w = inverse_var / inverse_var.sum(axis=1, keepdims=True)
    mode[ids] = 2
    if good.any():
        # Explicit RHS column dimension works with both NumPy 1.x and NumPy 2.x.
        try:
            sol = np.linalg.solve(matrices[good], np.ones((good.sum(), k, 1)))[..., 0]
        except np.linalg.LinAlgError:
            sol = np.full((good.sum(),k),np.nan)
        sums = sol.sum(axis=1)
        sol = np.divide(sol, sums[:, None], out=np.full_like(sol, np.nan), where=sums[:, None] != 0)
        accepted = np.isfinite(sol).all(axis=1) & (sol >= 0).all(axis=1) & (sol <= 1).all(axis=1)
        which = np.flatnonzero(good)[accepted]
        w[which] = sol[accepted]
        mode[ids[which]] = 1
    out[ids] = w
    finite &= np.isfinite(out).all(axis=1) & (out >= 0).all(axis=1) & np.isclose(out.sum(axis=1), 1)
    mode[~finite] = 0
    return (out, finite, mode) if return_mode else (out, finite)


def qc_error(x):
    """Exact algebra of quardraple.m, anomalies centered as in QC_function_zhw."""
    q, _ = moments(x)
    a, b, c, d = [q[:, i, i] for i in range(4)]
    ab, ac, ad, bc, bd, cd = [q[:, i, j] for i, j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]]
    with np.errstate(divide='ignore', invalid='ignore'):
        y = np.column_stack([a,b,c,d,ab,ac*ad/cd,bc*bd/cd,ac*cd/ad,bc*cd/bd,
                             ad*cd/ac,bd*cd/bc,ac*bd/cd,ad*bc/cd])
    design = np.zeros((13, 10))
    for row, cols in enumerate([(0,5),(1,6),(2,7),(3,8),(4,9),(0,),(1,),(2,),(2,),(3,),(3,),(4,),(4,)]):
        design[row, list(cols)] = 1
    solved = y @ np.linalg.pinv(design).T
    with np.errstate(divide='ignore', invalid='ignore'):
        diag = solved[:, 5:9] * solved[:, 2, None] / solved[:, :4]
        cross = solved[:, 9] * solved[:, 2] / solved[:, 4]
    e = np.zeros((len(x), 4, 4))
    e[:, np.arange(4), np.arange(4)] = diag
    e[:, 0, 1] = e[:, 1, 0] = cross
    return e


def eivd_error(x, c):
    """Three sources ordered ERA5,IMERG,CMORPH. Literature implementation, unvalidated.

    EIVD uses lag scale sqrt(Lxx/Lyy), two estimates of x's signal variance
    and two estimates of satellite signal covariance (the least-squares system
    in Dong et al. 2020, Eq.11). Only the two satellites may share errors.
    Returns error covariance in ERA5 units, relative scales and mean offsets.
    No logarithm is applied: this is an explicit additive-domain variant; the
    EIVD paper's real-data log experiment is not silently mixed with linear rain.
    """
    if x.shape[2]!=3:raise ValueError('EIVD requires ERA5, IMERG and CMORPH')
    q, mu = moments(x, common=True)
    lag = np.empty((len(x), x.shape[2]))
    lag_count = np.empty_like(lag, dtype=np.int32)
    for i in range(x.shape[2]):
        before, after = x[:, :-1, i], x[:, 1:, i]
        good = np.isfinite(before) & np.isfinite(after)
        lag_count[:, i] = good.sum(axis=1)
        mb = mean(np.where(good, before, np.nan), 1)
        ma = mean(np.where(good, after, np.nan), 1)
        lag[:, i] = mean(np.where(good, (before-mb[:,None])*(after-ma[:,None]), np.nan), 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = np.sqrt(lag[:, 0, None] / lag)
        signals = q[:, 0, 1:] * scale[:, 1:]
        signal_diag = np.column_stack([signals.mean(axis=1), q[:, 0, 1:] / scale[:, 1:]])
        e = np.zeros_like(q)
        e[:, np.arange(x.shape[2]), np.arange(x.shape[2])] = np.diagonal(q, axis1=1, axis2=2) - signal_diag
        signal_yz = (q[:,0,2]/scale[:,1] + q[:,0,1]/scale[:,2]) / 2
        e[:,1,2] = e[:,2,1] = q[:,1,2] - signal_yz
        e *= scale[:,:,None] * scale[:,None,:]
    ok = (lag > 0).all(axis=1) & np.isfinite(scale).all(axis=1) & (lag_count >= c.min_samples).all(axis=1)
    for i in range(1, x.shape[2]):
        with np.errstate(divide='ignore', invalid='ignore'):
            rho = q[:,0,i] / np.sqrt(q[:,0,0] * q[:,i,i])
        ok &= np.isfinite(rho) & (rho >= c.min_correlation)
    n = np.isfinite(x).all(axis=2).sum(axis=1)
    ok &= n >= c.min_samples
    e[~ok] = np.nan
    offset = mu[:,0,None] - scale * mu
    return e, scale, offset, n


def full_weights(error):
    out=np.full((len(error),4),np.nan)
    active=np.isfinite(np.diagonal(error,axis1=1,axis2=2))
    pattern=(active * (1<<np.arange(4))).sum(axis=1)
    for code in range(1,16):
        ids=np.flatnonzero(pattern==code);cols=[k for k in range(4) if code&(1<<k)]
        if len(ids):
            w,good=weight_matrix(error[ids][:,cols][:,:,cols])
            ids,w=ids[good],w[good]
            out[ids]=0
            out[np.ix_(ids,cols)]=w
    return out


def subset_weights(error):
    """Numerical helper retained from v1; see README for assumptions."""
    n=len(error)
    table=np.full((n,16,4),np.nan,np.float64)
    mode=np.zeros((n,16),np.uint8)
    for code in range(1,16):
        cols=[i for i in range(4) if code & (1<<i)]
        if len(cols)==1:
            table[:,code,:]=0;table[:,code,cols[0]]=1;mode[:,code]=3
            continue
        w,good,how=weight_matrix(error[:,cols][:,:,cols],return_mode=True)
        ids=np.flatnonzero(good)
        table[ids,code,:]=0
        for i,col in enumerate(cols):table[ids,code,col]=w[ids,i]
        mode[ids,code]=how[ids]
    return table,mode


def ensure_complete(a, context):
    """Numerical helper retained from v1; see README for assumptions."""
    bad=~np.isfinite(a)|(a<0)
    if bad.any():
        first=tuple(int(i) for i in np.argwhere(bad)[0])
        raise ValueError(f'{context}: {int(bad.sum())} invalid values; first local index={first}')


def ivd(x,c):
    # Two independent errors; true adjacent-calendar pairs, no gap compression.
    common=np.isfinite(x).all(axis=2)
    z=np.where(common[:,:,None],x,np.nan)
    q,mu=moments(z,common=True)
    pair=common[:,:-1]&common[:,1:]
    lag=[]
    for k in range(2):
        a=np.where(pair,x[:,:-1,k],np.nan);b=np.where(pair,x[:,1:,k],np.nan)
        lag.append(mean((a-mean(a,1)[:,None])*(b-mean(b,1)[:,None]),1))
    lag=np.column_stack(lag)
    with np.errstate(all='ignore'):
        s=np.sqrt(lag[:,0]/lag[:,1])
        scale=np.column_stack([np.ones(len(x)),s])
        signal=s*q[:,0,1]
        e=np.zeros((len(x),2,2))
        e[:,0,0]=q[:,0,0]-signal
        e[:,1,1]=q[:,1,1]*s*s-signal
        rho=q[:,0,1]/np.sqrt(q[:,0,0]*q[:,1,1])
    ok=(common.sum(1)>=c.min_samples)&(pair.sum(1)>=c.min_samples)&(lag>0).all(1)&np.isfinite(scale).all(1)&(rho>=c.min_correlation)
    e[~ok]=np.nan
    return e,scale,mu[:,0,None]-scale*mu


def fit(x,c):
    g=len(x)
    p=dict(error=np.full((g,4,4),np.nan),scale=np.ones((g,4)),offset=np.zeros((g,4)),
           method=np.zeros(g,np.uint8),sample_count=np.zeros(g,np.int32),
           model_attempt=np.zeros(g,np.uint8),model_status=np.full(g,2,np.uint8))
    # The first admissible model wins; all candidates use original validity.
    candidates=[(2,[0,2,3]),(8,[2,0])] if c.historical else [(1,[0,1,2,3]),(2,[0,2,3]),(3,[2,0,1])]
    for method,cols in candidates:
        common=np.isfinite(x[:,:,cols]).all(2);counts=common.sum(1)
        ids=np.flatnonzero((p['method']==0)&(counts>=c.min_samples))
        if not len(ids):continue
        a=np.where(common[ids,:,None],x[ids][:,:,cols],np.nan)
        p['model_attempt'][ids]=method;p['sample_count'][ids]=counts[ids];p['model_status'][ids]=3
        scale=np.ones((len(ids),len(cols)));offset=np.zeros_like(scale)
        if method==1:e=qc_error(a)
        elif method==2:
            # Native-unit TC errors; do not apply scaled errors to unscaled inputs.
            q,_=moments(a,common=True);e=np.zeros_like(q)
            for k in range(3):
                j,l=[v for v in range(3) if v!=k]
                with np.errstate(all='ignore'):e[:,k,k]=q[:,k,k]-q[:,k,j]*q[:,k,l]/q[:,j,l]
            corr=[]
            for k,j in [(0,1),(0,2),(1,2)]:
                with np.errstate(all='ignore'):corr.append(q[:,k,j]/np.sqrt(q[:,k,k]*q[:,j,j]))
            good=np.isfinite(corr).all(0)&(np.asarray(corr)>=c.min_correlation).all(0)
            e[~good]=np.nan
        elif method==3:e,scale,offset,_=eivd_error(a,c)
        else:e,scale,offset=ivd(a,c)
        _,ok=weight_matrix(e)
        ok &= np.isfinite(scale).all(1)&np.isfinite(offset).all(1)
        use=ids[ok]
        if not len(use):continue
        p['error'][use]=0
        for k,col in enumerate(cols):
            p['scale'][use,col]=scale[ok,k];p['offset'][use,col]=offset[ok,k]
            for j,col2 in enumerate(cols):p['error'][use,col,col2]=e[ok,k,j]
        for col in set(range(4))-set(cols):p['error'][use,col,col]=np.nan
        p['method'][use]=method;p['model_status'][use]=0
    p['weights']=full_weights(p['error'])
    p['weights_by_source_mask'],p['weight_mode_by_source_mask']=subset_weights(p['error'])
    return p


def merge(x,p,c):
    g,t,_=x.shape
    out=np.full((g,t),np.nan,np.float32);flags=np.zeros((g,t),np.uint8);mask=np.zeros((g,t),np.uint8)
    reasons=np.broadcast_to(np.where(p['method'][:,None]>0,2,1),(g,t)).astype(np.uint8).copy()
    transformed=x*p['scale'][:,None,:]+p['offset'][:,None,:]
    active=np.isfinite(np.diagonal(p['error'],axis1=1,axis2=2))
    available=np.isfinite(transformed)&active[:,None,:]
    # EIVD requires all three same-day observations. IVD requires both.
    for code,cols in [(3,[2,0,1]),(8,[2,0])]:
        ids=p['method']==code
        available[ids]&=np.isfinite(x[ids][:,:,cols]).all(2)[:,:,None]
    pattern=(available*(1<<np.arange(4))).sum(2)
    for bit in range(1,16):
        cols=[k for k in range(4) if bit&(1<<k)]
        if len(cols)<2:continue
        ids=np.flatnonzero((pattern==bit).any(1))
        if not len(ids):continue
        w=p['weights_by_source_mask'][ids,bit][:,cols]
        val=np.sum(np.where(np.isfinite(transformed[ids][:,:,cols]),transformed[ids][:,:,cols],0)*w[:,None,:],2)
        good=(pattern[ids]==bit)&np.isfinite(w).all(1)[:,None]&np.isfinite(val)&(val>=0)&(val<=np.finfo(np.float32).max)
        a=out[ids];a[good]=val[good];out[ids]=a
        for target,value in [(flags,np.broadcast_to(p['method'][ids,None],good.shape)),(mask,np.full(good.shape,bit)),(reasons,np.zeros(good.shape))]:
            a=target[ids];a[good]=value[good];target[ids]=a
    # Shared fallback: ERA5 -> IMERG/PERSIANN -> CPC -> CMORPH (last resort).
    for col in [2,0,3,1]:
        use=~np.isfinite(out)&np.isfinite(x[:,:,col])&(x[:,:,col]>=0)
        out[use]=x[:,:,col][use];flags[use]={2:4,0:5,1:6,3:7}[col];mask[use]=1<<col
    ensure_complete(out,'v2 daily merge')
    return out,flags,mask,reasons
