"""Only cycle 1 is an observed RPT at budgets 1..5; prediction grid begins at cycle 6."""
from gp20_fit import *
from early_ridge import gp
from pathlib import Path
base=root/'results/short_gp'
rawdir=base/'raw'
rawdir.mkdir(exist_ok=True,parents=True)
def fixed(job):
    n,k=job
    path=rawdir/f'fixed_{n}_{k}.npz'
    if path.exists():return
    with threadpool_limits(1):
        D=dict(X=X[n]['S7b'][:,None,:],C=C,t_eol=T,fold=F,cycles=z['cycles'],cell_ids=ids)
        # Stage 3 uses n/5 as number of observations. Anchor 5 includes only RPT 1.
        f=gp.fit_one(D,0,5,k,200)
        rows=[]
        for r in range(20):
            Q,_,fails=gp.sample_cells(D,0,5,f['idx'],f['fp'],f['mu'],f['sd'],r=r,S=200)
            assert not fails
            life=np.array([[gp.R.t_eol_of(q,D['cycles']) for q in gp.apply_conformal(a,5,f['c_n'])] for a in Q])
            rows.append(np.log(np.median(np.nan_to_num(life,nan=1951.),axis=1)))
        np.savez(path,idx=f['idx'],pred=rows,c=f['c_n'],scores=f['n_scores'])
def repeat(job):
    seed,n=job
    path=rawdir/f'refit_{n}_{seed}.npy'
    if path.exists():return
    with threadpool_limits(1):
        fold=np.zeros(86,int)
        for k,(_,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(ids)):fold[te]=k
        np.save(path,trajectory(n,X[n]['S7b'],fold))
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i in pool.map(fixed,[(n,k) for k in range(5) for n in range(1,5)]):print('fixed',flush=True)
        for i in pool.map(repeat,[(seed,n) for seed in range(20) for n in range(1,5)]):print('refit',flush=True)
