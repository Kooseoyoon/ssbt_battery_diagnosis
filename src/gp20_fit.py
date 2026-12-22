from early_ridge import gp,X,F,C,T,ids,z,trajectory,root
from sklearn.model_selection import KFold
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
out=root/'results/gp20'
cache=out/'raw'
cache.mkdir(exist_ok=True,parents=True)
def fit(job):
    n,k=job
    path=cache/f'fixed_{n}_{k}.npz'
    if path.exists():return
    with threadpool_limits(1):
        # Both budgets use original index zero, preserving GP10 seeds and pairing random draws.
        D=dict(X=X[n]['S7b'][:,None,:],C=C,t_eol=T,fold=F,cycles=z['cycles'],cell_ids=ids)
        f=gp.fit_one(D,0,n,k,200)
        rows=[]
        for r in range(20):
            Q,_,fails=gp.sample_cells(D,0,n,f['idx'],f['fp'],f['mu'],f['sd'],r=r,S=200)
            assert not fails
            life=np.array([[gp.R.t_eol_of(q,D['cycles']) for q in gp.apply_conformal(a,n,f['c_n'])] for a in Q])
            rows.append(np.log(np.median(np.nan_to_num(life,nan=1951.),axis=1)))
        np.savez(path,idx=f['idx'],pred=rows,c=f['c_n'],scores=f['n_scores'])
def refit(job):
    seed,n=job
    path=cache/f'refit_{n}_{seed}.npy'
    if path.exists():return
    with threadpool_limits(1):
        fold=np.zeros(86,int)
        for k,(_,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(ids)):fold[te]=k
        np.save(path,trajectory(n,X[n]['S7b'],fold))
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i in pool.map(fit,[(n,k) for k in range(5) for n in (5,10)]):print('fixed',flush=True)
        for i in pool.map(refit,[(seed,n) for seed in range(20) for n in (5,10)]):print('refit',flush=True)
