"""Exploratory early diagnosis. Run python src/early_ridge.py from repository root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from analysis_ranking_value import ridge_oof, sorted_value, spearman
from analysis_assembly_10n import subsets
import stage3_gp as gp
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parents[1]
d=root/'data/processed'
out=root/'results/early_ridge'
out.mkdir(exist_ok=True)
P=(4,8,12,16)
z=np.load(d/'C_full.npz')
C,ids=z['C_full'].astype(float),z['cell_ids'].astype(int)
T=np.load(d/'T_eol.npy')
F=pd.read_csv(d/'folds.csv').set_index('cell_id').loc[ids,'fold'].values
raw=pd.read_csv(d/'cycle_summary_v2.csv')
raw=raw[raw.cyc<=10].sort_values(['cell_id','cyc'])
assert len(ids)==86 and len(raw)==860 and not raw.duplicated(['cell_id','cyc']).any()
assert set(raw.query("type=='rpt'").cyc)=={1,6}
assert np.isfinite(T).all()
def vec(name,i):
    return raw[raw.cyc==i].set_index('cell_id').loc[ids,name].values
def features(n):
    # Same RPT-transition exclusion and thermal sensor check as stage2_features_v2.
    cyc=[i for i in range(1,n+1) if i not in (1,2,6,7)]
    def block(name):
        return np.column_stack([vec(name,i) for i in cyc])
    t=1 if n<6 else 6
    s=[vec(c,t) for c in ('q','q_rpt_low','dqdv_p1_area')]
    if n>=2:
        s.append(vec('q',t+1 if n>t else t-1)/s[0])
    if not cyc:
        return {'S7b':np.column_stack(s)}
    ce=block('ce').mean(1)
    relax=block('relax_dchg')[:,-1]
    a=[ce,relax]
    if len(cyc)>=2:
        cool=np.polyfit(cyc,block('cool_rate').T,1)[0]
        cool[np.median(block('t_rise'),axis=1)<.5]=np.nan
        a.append(cool)
    one=a.copy()
    for name in ('q','v_mean','v_hyst','cv_frac','r_dc_1c'):
        v=block(name)
        one.append(v.mean(1))
        if len(cyc)>1:
            one.append(v[:,-1]-v[:,0])
    # S7b order matches the archived matrix at n=10.
    return {'S7b':np.column_stack([ce,*s,*a[1:]]),'1C':np.column_stack(one)}
X={n:features(n) for n in range(1,11)}
fz=np.load(d/'features_v2.npz',allow_pickle=True)
names=json.loads((root/'results/stage2_final_features.json').read_text())['main']['features']
ref=fz['X'][[list(fz['cell_ids']).index(i) for i in ids],0][:,[list(fz['feature_names']).index(i) for i in names]]
np.testing.assert_allclose(X[10]['S7b'],ref,atol=1e-8,equal_nan=True)
# V for fixed assignments: remove just the consumed part of the first 5-cycle block.
def value(idx,score,k,n):
    order=idx[np.argsort(-score[idx],kind='stable')[:len(idx)//k*k]].reshape(-1,k)
    lo=n//5
    m=np.min(C[order,lo:],axis=1)
    good=np.logical_and.accumulate(m>=1.44,axis=1)
    assert not good[:,-1].any()
    assert np.isfinite(m[np.arange(len(m)),good.sum(1)]).all()
    return 5*np.where(good,m,0).sum()-(n%5)*m[:,0].sum()
full=np.arange(86)
subs=subsets(86,100)
hist=root/'results/analysis_history'
models=pd.read_csv(hist/'models.csv').set_index('model')
sub=pd.read_csv(hist/'subsets.csv')
rows=[]; predictions=[]; sensitivity=[]
def trajectory(n, x, folds=F):
    # Same training and trajectory reconstruction as Stage 3, no conformal recalibration.
    D=dict(X=x[:,None,:],C=C,t_eol=T,fold=folds,cycles=z['cycles'])
    result=np.zeros(86)
    for k in np.unique(F):
        te,fp,model,mu,sd,_=gp.fit_fold(D,0,k)
        for j,i in enumerate(te):
            observed=C[i].copy()
            observed[z['cycles']>n]=np.nan
            # finalize uses n solely to count observed RPT columns.
            anchor=int((z['cycles']<=n).sum())*5
            rng=np.random.default_rng(20261221+int(ids[i]))
            tt=[]
            for _ in range(200):
                for attempt in range(100):
                    y=mu[j]+sd[j]*rng.standard_normal(len(mu[j]))
                    t=np.exp(y[0])
                    if t>n: break
                assert t>n
                q=gp.R.trajectory(fp.inverse(y[1:]),observed[0],t,z['cycles'])
                q=gp.R.finalize(observed,anchor,q,z['cycles'])
                end=gp.R.t_eol_of(q,z['cycles'])
                tt.append(1951 if np.isnan(end) else end)
            result[i]=np.log(np.median(tt))
    return result

def run():
    for n,xx in X.items():
        for name in list(xx)+(['GP'] if n>=5 else []):
            print('fit',name,n,flush=True)
            pred=trajectory(n,xx['S7b']) if name=='GP' else ridge_oof(xx[name],np.log(T),F)
            rho=spearman(pred,T)
            predictions.extend(zip([name]*86,[n]*86,ids,F,pred))
            for k in P:
                for j,idx in enumerate([full]+subs):
                    v=value(idx,pred,k,n)
                    v10=value(idx,pred,k,10)
                    base=value(idx,C[:,0],k,1)
                    if j==0:
                        assert np.isclose(v10,sorted_value(C,pred,k,10))
                        if n in (5,10):assert np.isclose(v,sorted_value(C,pred,k,n))
                        gp=models.at['gp10',f'net_{k}']
                        if n==10 and name=='S7b':
                            assert np.isclose(100*(v/value(idx,C[:,1],k,10)-1),models.at['x10',f'net_{k}'])
                    else:
                        gp=gpmap[(k,j-1)]
                    gpV=value(idx,C[:,1],k,10)*(1+gp/100)
                    rows.append([name,n,k,j-1,rho,v,v10,base,gpV])
    # Refit on alternative splits to measure sensitivity to fold assignment.
    for seed in range(20):
        folds=np.zeros(86,int)
        for f,(_,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(ids)):folds[te]=f
        for n in range(5,11):
            for name,x in X[n].items():
                pred=ridge_oof(x,np.log(T),folds)
                for k in P:sensitivity.append([seed,name,n,k,value(full,pred,k,n),spearman(pred,T)])
gpmap=sub[sub.model=='gp10'].set_index(['pack_size','subset']).gain_net.to_dict()
if __name__=='__main__':
    with threadpool_limits(1):
        run()
    pd.DataFrame(predictions,columns=['model','n','cell_id','fold','pred_log_life']).to_csv(out/'oof.csv',index=False)
    s=pd.DataFrame(sensitivity,columns=['seed','model','n','pack','V','rho'])
    df=pd.DataFrame(rows,columns=['model','n','pack','subset','rho','V','V_common10','base1','gp10'])
    def compare(data,keys):
        ten=data[data.n==10].set_index(keys)
        x=data.join(ten.V.rename('ridge10'),on=keys,validate='many_to_one')
        x['vs10']=100*(x.V/x.ridge10-1)
        return x
    s=compare(s,['seed','model','pack'])
    s.to_csv(out/'refits.csv',index=False)
    df=compare(df,['model','pack','subset'])
    df['vsGP']=100*(df.V/df.gp10-1)
    df['vs1']=100*(df.V/df.base1-1)
    df['quality']=100*(df.V_common10/df.ridge10-1)
    df.to_csv(out/'inventories.csv',index=False)
    keys=['model','n','pack']
    def stats(a,col,stem):
        g=a.groupby(keys)[col]
        return pd.concat([g.mean(),g.quantile(.05),g.apply(lambda z:100*(z>1e-8).mean())],axis=1,keys=[stem+'_mean',stem+'_p05',stem+'_win'])
    tab=df[df.subset==-1].set_index(keys)[['rho','vs10','vsGP','vs1','quality']].join(stats(df[df.subset>=0],'vs10','subset')).join(stats(df[df.subset>=0],'vsGP','gp_sub')).join(stats(s,'vs10','refit'))
    tab.to_csv(out/'summary.csv')
    print(tab.groupby(level=[0,1]).mean().round(2).to_string())
