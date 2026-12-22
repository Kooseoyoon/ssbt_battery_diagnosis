from early_ridge import X,trajectory,value,full,P,ids,F,out,T,spearman
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor

def refit(key):
    seed,n=key
    with threadpool_limits(1):
        f=np.zeros(86,int)
        for k,(_,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(ids)):
            f[te]=k
        pred=trajectory(n,X[n]['S7b'],f)
        return [[seed,n,k,value(full,pred,k,n),spearman(pred,T)] for k in P]
if __name__=='__main__':
    args=[(i,n) for i in range(5) for n in range(5,11)]
    rows=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for r in pool.map(refit,args):
            rows+=r
            print(len(rows)//4,flush=True)
    d=pd.DataFrame(rows,columns=['seed','n','pack','V','rho'])
    d=d.join(d[d.n==10].set_index(['seed','pack']).V.rename('V10'),on=['seed','pack'])
    d['vs10']=100*(d.V/d.V10-1)
    d.to_csv(out/'gp_refits.csv',index=False)
    print(d.groupby(['seed','n']).vs10.mean().unstack().round(2))
