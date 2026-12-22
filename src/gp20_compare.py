"""Paired comparison on Stage 5-2 inventories. Run after gp20_fit.py."""
import numpy as np
import pandas as pd
from early_ridge import ids,T,C,F,root,P,ridge_oof,sorted_value,raw
from gp20_fit import cache,out,KFold
from analysis_history import corrupt,history_onehot,COVERAGES,ERR_RATES
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata
h=root/'results/analysis_history'
prot=pd.read_csv(root/'data/processed/meta.csv').set_index('cell_id').loc[ids,'protocol_id'].values
levels=np.unique(prot)
H=history_onehot(prot,levels)
def masks():
    rng=np.random.default_rng(20261211)
    for rate in ERR_RATES:
        for _ in range(1 if rate==0 else 30):corrupt(prot,rate,rng,levels)
    for phase in range(2):
        for lv in COVERAGES:
            for draw in range(1 if lv in (0,1) else 30):
                m=np.zeros(len(ids),bool)
                m[rng.choice(86,int(round(lv*86)),replace=False)]=True
                if phase:yield lv,draw,m
cases=list(masks())
M=np.stack([v[2] for v in cases])
info=pd.DataFrame([(lv,j) for lv,j,_ in cases],columns=['coverage','draw'])
time=(raw.q/np.where(raw.type=='rpt',.48,2.4)).groupby(raw.cell_id).sum().loc[ids].values
late=raw[raw.cyc>5]
extra=(late.q/np.where(late.type=='rpt',.48,2.4)).groupby(late.cell_id).sum().loc[ids].values
info['unknown']=(~M).sum(1)
info['hours_saved']=(~M)@extra
info['discharge_pct']=100*info.hours_saved/(time.sum()-extra.sum()+info.hours_saved)
info['cell_cycles_saved']=5*info.unknown
info['total_cycle_pct']=100*info.cell_cycles_saved/(430+info.cell_cycles_saved)
pd.concat([info,pd.DataFrame(M.astype(int),columns=ids)],axis=1).to_csv(out/'masks.csv',index=False)
def history(fold,cap):
    return ridge_oof(np.column_stack([C[:,cap],H]),np.log(T),fold)
def values(pred,k,mixed):
    # Select top P*k and advance only unknown cells by another 5 cycles for B10.
    order=np.argsort(-pred,axis=1,kind='stable')[:,:86//k*k].reshape(len(M),-1,k)
    shifted=np.where(M[:,:,None],C[None,:,1:-1],C[None,:,2:]) if mixed else None
    if mixed:
        v=shifted[np.arange(len(M))[:,None,None],order]
    else:v=C[order,1:-1]
    q=np.min(v,axis=2)
    ok=np.logical_and.accumulate(q>=1.44,axis=2)
    ends=np.take_along_axis(q,ok.sum(2)[:,:,None],axis=2)
    assert np.isfinite(ends).all()
    return 5*np.where(ok,q,0).sum((1,2))
def fixed():
    calibration=[]
    for n in [5,10]:
        result=np.full((20,86),np.nan)
        for k in range(5):
            z=np.load(cache/f'fixed_{n}_{k}.npz')
            result[:,z['idx']]=z['pred']
            calibration.append((n,k,float(z['c']),int(z['scores'])))
        assert np.isfinite(result).all()
        yield result
    cf=pd.DataFrame(calibration,columns=['budget','fold','c_n','n_scores'])
    cf.to_csv(out/'calibration.csv',index=False)
    old=pd.read_csv(root/'results/stage3/main/conformal.csv').query('budget==10')
    print('max calibration diff',np.max(abs(cf.tail(5).c_n.values-old.c_n.values)))
def evaluate(mode,r,p5,p10,hpred,cap):
    pred5=np.where(M,hpred,p5)
    pred10=np.where(M,hpred,p10)
    frames=[]
    for k in P:
        base=sorted_value(C,C[:,cap],k,5)
        a,b=values(pred5,k,False),values(pred10,k,True)
        equal=values(pred5,k,True)
        if r==0:
            for j in [0,1,40,75,91]:
                assert np.isclose(a[j],sorted_value(C,pred5[j],k,5))
                assert np.isclose(b[j],sorted_value(C,pred10[j],k,np.where(M[j],5,10)))
        assert np.isclose(a[0],b[0])
        frames.append(info.assign(mode=mode,rep=r,pack=k,V5=a,V10=b,gain5=100*(a/base-1),gain10=100*(b/base-1),
            delta_pp=100*(a-b)/base,relative_pct=100*(a/b-1),assignment_pct=100*(equal/b-1),saved_life_pct=100*(a-equal)/b))
    return pd.concat(frames,ignore_index=True)
def run():
    a,b=list(fixed())
    known=history(F,1)
    strict=history(F,0)
    ref=pd.read_csv(h/'policies.csv').query("policy=='B_history_first'").sort_values(['coverage','draw'])
    rows=[]
    for count in (5,10,20):
        pooled=evaluate('pooled',count,a[:count].mean(0),b[:count].mean(0),known,1)
        diffs=[np.abs(pooled[pooled.pack==k].sort_values(['coverage','draw']).gain10.values-ref[f'gain_{k}'].values) for k in P]
        print('old baseline check',count,np.mean(diffs),np.max(diffs))
        rows.append(pooled)
    for r in range(20):
        rows.append(evaluate('posterior',r,a[r],b[r],known,1))
        rows.append(evaluate('strict',r,a[r],b[r],strict,0))
    if all((cache/f'refit_{n}_{r}.npy').exists() for n in (5,10) for r in range(20)):
        for r in range(20):
            f=np.zeros(86,int)
            for k,(_,te) in enumerate(KFold(5,shuffle=True,random_state=r).split(ids)):f[te]=k
            x,y=[np.load(cache/f'refit_{n}_{r}.npy') for n in (5,10)]
            rows.append(evaluate('refit',r,x,y,history(f,1),1))
    df=pd.concat(rows,ignore_index=True)
    assert np.allclose(df.relative_pct,df.assignment_pct+df.saved_life_pct)
    df.to_csv(out/'paired.csv',index=False)
    fields=['gain5','gain10','delta_pp','relative_pct','assignment_pct','saved_life_pct','hours_saved','discharge_pct','total_cycle_pct']
    d=df[df['mode']!='pooled']
    rep=d.groupby(['mode','coverage','rep'])[fields].mean()
    rep.to_csv(out/'reps.csv')
    for name,keys in [('summary',['mode','coverage']),('packs',['mode','coverage','pack'])]:
        g=d.groupby(keys+['rep'])[fields].mean().reset_index().groupby(keys)
        tab=g[fields].mean()
        tab['wins']=g.relative_pct.apply(lambda x:(x>1e-8).sum())
        tab['min']=g.relative_pct.min()
        tab['max']=g.relative_pct.max()
        tab.to_csv(out/(name+'.csv'))
        print(tab.round(3).to_string() if name=='summary' else tab.xs(.5,level='coverage').round(2).to_string())
    np.savez(out/'posterior_log_medians.npz',id=ids,gp5=a,gp10=b)
if __name__=='__main__':
    with threadpool_limits(1):run()
