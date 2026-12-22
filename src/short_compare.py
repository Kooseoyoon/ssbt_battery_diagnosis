"""Short GP vs five, no-history and mixed inventories. Explicit cycle offsets for every cell."""
import numpy as np
import pandas as pd
from short_fit import base,rawdir,cache,KFold
from early_ridge import C,P,T,F,ids,raw,root,sorted_value,ridge_oof,spearman
from analysis_history import history_onehot
from threadpoolctl import threadpool_limits
import sys
a=pd.read_csv(root/'results/gp20/masks.csv')
M=a[list(map(str,ids))].to_numpy(bool)
info=a[['coverage','draw','unknown']].copy()
assert M.shape==(92,86) and (M.sum(1)==86-info.unknown.values).all()
protocol=pd.read_csv(root/'data/processed/meta.csv').set_index('cell_id').loc[ids,'protocol_id'].values
H=history_onehot(protocol,np.unique(protocol))
end=np.argmax(C<1.44,axis=1)
assert (end>1).all() and np.all(np.isfinite(C[np.arange(C.shape[1])[None,:]<=end[:,None]]))
q=np.where(np.arange(C.shape[1])[None,:]<end[:,None],C,0)[:,:end.max()+1]
# One column represents five consecutive cycles. During the first (5-n)
# cycles of each block, unknown cells are one column behind known cells.
col5=q[:,1:]
both=np.vstack([q[:,:-1],col5])
elapsed=raw.assign(hours=raw.q/np.where(raw.type=='rpt',.48,2.4)).pivot(index='cell_id',columns='cyc',values='hours').loc[ids].to_numpy()
def predictions():
    pred={}; cf=[]
    for n in range(1,6):
        tab=np.full((20,86),np.nan)
        for k in range(5):
            f=np.load((rawdir if n<5 else cache)/f'fixed_{n}_{k}.npz')
            tab[:,f['idx']]=f['pred']
            cf.append((n,k,float(f['c']),int(f['scores'])))
        assert np.isfinite(tab).all()
        pred[n]=tab
    pd.DataFrame(cf,columns=['n','fold','c','scores']).to_csv(base/'calibration.csv',index=False)
    np.testing.assert_allclose(pred[5],np.load(root/'results/gp20/posterior_log_medians.npz')['gp5'])
    return pred
def score(pred,k,n):
    order=np.argsort(-pred,axis=1,kind='stable')[:,:86//k*k].reshape(len(M),-1,k)
    fixed=np.min(col5[order],axis=2).sum(axis=(1,2))
    if n==5:return fixed*5,fixed*5
    idx=order+86*M[np.arange(len(M))[:,None,None],order]
    first=np.min(both[idx],axis=2).sum(axis=(1,2))
    return first*(5-n)+fixed*n,fixed*5
def check(pred,k,n,v):
    # Independent direct replay after repeating each RPT 5 times. No post-EOL capacity.
    for j in (0,10,43,70,91):
        offset=np.where(M[j],5,n)
        order=np.argsort(-pred[j],kind='stable')[:86//k*k].reshape(-1,k)
        direct=0.
        for group in order:
            length=min(5*end[group]-offset[group])
            cols=(offset[group,None]+np.arange(length))//5
            direct+=C[group[:,None],cols].min(axis=0).sum()
        np.testing.assert_allclose(v[j],direct,atol=1e-7)
        if n==5:assert np.isclose(v[j],sorted_value(C,pred[j],k,5))
def evaluate(mode,rep,pr,hist):
    frames=[]
    baseline={}
    for n in (5,1,2,3,4):
        pred=np.where(M,hist,pr[n])
        for k in P:
            v,same=score(pred,k,n)
            if rep==0 or mode=='pooled':check(pred,k,n,v)
            if n==5:baseline[k]=v
            old=baseline[k]
            diff=100*(v-old)/old
            saved=(~M)@elapsed[:,n:5].sum(1)
            frames.append(info.assign(mode=mode,rep=rep,n=n,pack=k,V=v,V5=old,relative_pct=diff,
                aligned_pct=100*(same-old)/old,life_pct=100*(v-same)/old,
                total_cycles=430-(5-n)*info.unknown,discharge_h_saved=saved,
                discharge_pct=100*saved/elapsed[:,:5].sum()))
    return frames
def run():
    pred=predictions()
    rows=[]; ranks=[]; oof=[]
    def history(fold,cap):
        return ridge_oof(np.column_stack([C[:,cap],H]),np.log(T),fold)
    h=history(F,1); strict=history(F,0)
    avg={n:pred[n].mean(axis=0) for n in pred}
    rows+=evaluate('pooled',-1,avg,h)
    for mode in ['posterior','strict','refit']:
        if mode=='refit' and '--fixed-only' in sys.argv:continue
        for r in range(20):
            if mode=='refit':
                f=np.zeros(86,int)
                for j,(_,te) in enumerate(KFold(5,shuffle=True,random_state=r).split(ids)):f[te]=j
                hp=history(f,1)
                pr={n:np.load((rawdir if n<5 else cache)/f'refit_{n}_{r}.npy') for n in range(1,6)}
            else:
                hp=h if mode=='posterior' else strict
                pr={n:pred[n][r] for n in pred}
            if mode!='strict':
                for n,p in pr.items():
                    ranks.append((mode,r,n,spearman(T,p)))
                    oof.extend((mode,r,n,int(i),x) for i,x in zip(ids,p))
            rows+=evaluate(mode,r,pr,hp)
        print(mode,flush=True)
    pd.DataFrame(oof,columns=['mode','rep','n','cell','log_life']).to_csv(base/'oof.csv',index=False)
    rho=pd.DataFrame(ranks,columns=['mode','rep','n','rho'])
    rho.to_csv(base/'rho.csv',index=False)
    df=pd.concat(rows,ignore_index=True)
    assert np.allclose(df.relative_pct,df.aligned_pct+df.life_pct)
    assert np.allclose(df[df.coverage==1].relative_pct,0)
    df.to_csv(base/'paired.csv.gz',index=False)
    fields=['relative_pct','aligned_pct','life_pct','total_cycles','discharge_h_saved','discharge_pct']
    for name,keys in [('summary',['mode','coverage','n']),('packs',['mode','coverage','n','pack'])]:
        rep=df.groupby(keys+['rep'])[fields].mean()
        if name=='summary':rep.to_csv(base/'reps.csv')
        g=rep.groupby(level=keys)
        tab=g.mean()
        tab['wins']=g.relative_pct.apply(lambda x:(x>1e-8).sum())
        tab['min']=g.relative_pct.min();tab['max']=g.relative_pct.max()
        tab.to_csv(base/(name+'.csv'))
        if name=='summary':print(tab.reset_index().query("coverage in [0,.5]").round(3).to_string(index=False))
    old=pd.read_csv(root/'results/gp20/paired.csv')
    old=old[(old['mode']!='pooled')|(old.rep==20)].copy()
    old.loc[old['mode']=='pooled','rep']=-1
    key=['mode','rep','coverage','draw','pack']
    compare=df[df.n==5].merge(old,on=key,validate='one_to_one')
    assert len(compare)==len(df)//5
    np.testing.assert_allclose(compare.V,compare.V5_y,rtol=1e-10)
    print('Matched prior five-cycle V',len(compare))
if __name__=='__main__':
    with threadpool_limits(1):run()
