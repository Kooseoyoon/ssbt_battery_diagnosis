"""Compare pooled Stage 5-2 style scores against archived 10-cycle policy rows."""
from gp20_fit import root,out
import pandas as pd
import numpy as np
old=pd.read_csv(root/'results/analysis_history/policies.csv')
d=pd.read_csv(out/'paired.csv').query("mode=='pooled' and rep==20").copy()
for name,key in [('B_history_first','B10'),('A_all_diag','A10'),('Z_no_diag','Z')]:
    a=old[old.policy==name].melt(id_vars=['coverage','draw'],value_vars=['gain_4','gain_8','gain_12','gain_16'],var_name='pack',value_name=key)
    a['pack']=a.pack.str[5:].astype(int)
    d=d.merge(a,on=['coverage','draw','pack'],validate='one_to_one')
    d['rel_'+key]=100*((100+d.gain5)/(100+d[key])-1)
d['B10_discrepancy_pp']=d.gain10-d.B10
d['B5_win']=d.rel_B10>1e-8
assert len(d)==368
d.to_csv(out/'archived_pairs.csv',index=False)
cols=['gain5','B10','gain10','A10','Z','rel_B10','relative_pct','rel_A10','rel_Z','B5_win','B10_discrepancy_pp']
avg=d.groupby('coverage')[cols].mean()
avg.to_csv(out/'archived_summary.csv')
print(avg.round(3).to_string())
v=d[d.coverage==.5]
print(v.groupby('pack')[cols].mean().round(3).to_string())
print(v.groupby('draw').rel_B10.mean().gt(0).sum())
print('matching',d.B10_discrepancy_pp.abs().lt(1e-6).sum())
