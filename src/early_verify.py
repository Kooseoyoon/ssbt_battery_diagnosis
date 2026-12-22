from early_ridge import C,ids,subs,full,P,out,hist,F,models,X
from analysis_ranking_value import sorted_value
import numpy as np
import pandas as pd
# Verify the generalised cost as a weighted average of adjacent official scores for a fixed assignment.
if __name__=='__main__':
    rows=pd.read_csv(out/'inventories.csv')
    scores=pd.read_csv(out/'oof.csv')
    base=pd.read_csv(hist/'subsets.csv').query("model=='x10'").set_index(['subset','pack_size']).gain_net
    for (m,n),g in scores.groupby(['model','n']):
        g=g.set_index('cell_id').loc[ids]
        np.testing.assert_array_equal(F,g.fold)
        p=g.pred_log_life.to_numpy()
        for j in [-1,0,99]:
            ix=full if j==-1 else subs[j]
            for k in P:
                z=rows[(rows.model==m)&(rows.n==n)&(rows.subset==j)&(rows['pack']==k)].iloc[0]
                low=n//5*5
                w=(n-low)/5
                score=lambda t:sorted_value(C[ix],p[ix],k,t)
                v=(1-w)*score(low)+w*score(min(10,low+5))
                assert np.isclose(v,z.V,rtol=1e-10)
    for j,idx in enumerate(subs):
        for k in P:
            v=rows.query("model=='S7b' and n==10 and subset==@j and pack==@k").V.item()
            assert np.isclose(100*(v/sorted_value(C[idx],C[idx,1],k,10)-1),base.loc[j,k],atol=1e-6)
    print('288 independent scoring checks and 400 reference subset gains reproduced')
