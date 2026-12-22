"""Extend the prior 5-fold perturbation pilot from 5 to 20 splits, 5-10 cycles."""
from gp20_fit import refit,cache,out,ProcessPoolExecutor
from early_ridge import value,P,full,T,spearman,root
import numpy as np
import pandas as pd

if __name__=='__main__':
    old=pd.read_csv(out/'first_five.csv')
    args=[(s,n) for s in range(5,20) for n in (6,7,8,9)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for _ in pool.map(refit,args):print('grid',flush=True)
    rows=[]
    for seed in range(20):
        for n in range(5,11):
            if n in (5,10) or seed>=5:
                p=np.load(cache/f'refit_{n}_{seed}.npy')
                for k in P:rows.append([seed,n,k,value(full,p,k,n),spearman(p,T)])
    t=pd.DataFrame(rows,columns=['seed','n','pack','V','rho'])
    x=t.merge(old,on=['seed','n','pack'])
    assert len(x)==40 and np.allclose(x.V_x,x.V_y)
    df=pd.concat([t,old[~old.n.isin([5,10])][t.columns]],ignore_index=True)
    assert len(df)==480
    df=df.join(df[df.n==10].set_index(['seed','pack']).V.rename('V10'),on=['seed','pack'])
    df['vs10']=100*(df.V/df.V10-1)
    df.to_csv(out/'grid.csv',index=False)
    s=df.groupby(['n','seed'])[['vs10','rho']].mean().reset_index()
    tab=s.groupby('n').agg(mean=('vs10','mean'),wins=('vs10',lambda x:(x>0).sum()),rho=('rho','mean'))
    tab.to_csv(out/'grid_summary.csv')
    print(tab)
