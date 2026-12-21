"""Run from any directory. Inputs are the e628005 export plus Stage 5 DFF logs."""
from analysis_ranking_value import GRAY, ORANGE
from plot_ranking_presentation import INK
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from scipy.integrate import trapezoid
from statsmodels.stats.multitest import multipletests
from stage6_stopping import root,res,main,packs,save,plt,run
from analysis_ranking_value import binned,sorted_value

out=res/'stage7'
out.mkdir(exist_ok=True)
def read(s):
    return pd.read_csv(res/(s+'.csv'))

def tests():
    a=pd.read_csv(main/'quickscore/points.csv')
    assert len(a)==2800 and not a.duplicated(['method','pack_size','rep','budget']).any()
    print('5% reached',a[a.R<=.05].groupby(['method','pack_size','rep']).ngroups,'/400')
    rows=[]
    for k in packs:
        for other in ['uniform','random','uncertainty','roundrobin']:
            for t in [10,15,20,25,30,35,40,'AUC']:
                data={}
                for m in ['dff',other]:
                    z=a[(a.pack_size==k)&(a.method==m)]
                    for c in ['R','R_diag','R_assign']:
                        v=z.pivot(index='rep',columns='budget',values=c).sort_index()*100
                        assert list(v.index)==list(range(20)) and v.notna().all().all()
                        data[m+'_'+c]=trapezoid(v,x=v.columns,axis=1) if t=='AUC' else v[t].to_numpy()
                delta=np.round(data['dff_R']-data[other+'_R'],10)
                n=np.count_nonzero(delta)
                stat,p=wilcoxon(delta,alternative='two-sided') if n else (0,np.nan)
                row=dict(pack_size=k,vs=other,budget=t,unit='pp*cycle' if t=='AUC' else 'pp',
                         n=20,nonzero=n,W=stat,p=p,delta=delta.mean(),
                         avg_delta_pp=delta.mean()/(30 if t=='AUC' else 1))
                for m,label in [('dff','DFF'),(other,'other')]:
                    for c in ['R','R_diag','R_assign']:
                        row[label+'_'+c]=data[m+'_'+c].mean()
                rows.append(row)
    df=pd.DataFrame(rows)
    for _,g in df[df.vs!='uniform'].groupby(['pack_size','budget']):
        q=multipletests(g.p.fillna(1),method='holm')[1]
        df.loc[g.index,'p_holm']=np.where(g.p.isna(),np.nan,q)
    save(df,out/'table1_stage5_tests.csv')
    print(df[(df.vs=='uniform')&(df.budget=='AUC')][['pack_size','avg_delta_pp','p']])

h=read('analysis_history/models').set_index('model')
rank=read('analysis_ranking/points')
def tables():
    full=read('analysis_10n/full')
    sub=read('analysis_10n/subsets100')
    hs=read('analysis_history/subsets')
    rows=[]
    for k in packs:
        pts=rank[rank.pack_size==k]
        for m in ['current','point_teol','true_sort','deep_sorting_author','deep_sorting_seedmean','x10','history_only','cap_history','gp10_cap_history']:
            if m.startswith('deep'):
                v=pts[pts.point==m].gain_net
                rho=np.nan; a=pd.Series(dtype=float)
            elif m in ['current','point_teol','true_sort']:
                v=full[full.pack_size==k]['gain_'+m]
                a=sub[sub.pack_size==k]['gain_'+m]
                rho={'current':h.at['current','rho'],'point_teol':pts[pts.point=='gp10'].rho.mean(),'true_sort':1}[m]
            else:
                v=pd.Series([h.at[m,f'free_{k}']])
                rho=h.at[m,'rho']
                a=hs[(hs.pack_size==k)&(hs.model==m)].gain_net
            assert len(a) in (0,100)
            rows.append([m,k,rho,v.mean(),len(a),a.mean(),a.quantile(.05),100*(a>0).mean()])
    save(pd.DataFrame(rows,columns='model pack_size rho gain86_pct inventories64 mean64_pct p05_64_pct win64_pct'.split()),out/'table2_final.csv')
    policies=read('analysis_history/policies')
    t=policies.groupby(['coverage','policy']).mean().drop(columns='draw')
    t['draws']=policies.groupby(['coverage','policy']).size()
    t['saved_pct']=100*(1-t.extra_cell_cycles/430)
    t=t.reset_index()
    save(t,out/'table3_policies.csv')
    return t

def economics(t):
    proc=root/'data/processed'
    C=np.load(proc/'C_full.npz')['C_full'].astype(float)
    cycles=pd.read_csv(proc/'cycle_summary_v2.csv')
    window=cycles[cycles.cyc.between(6,10)]
    assert len(window)==430
    hours=(window.q/np.where(window.type=='rpt',.48,2.4)).sum()/86
    vv=window.v_mean.quantile([.05,.95]).values
    rows=[]
    for k in packs:
        base=sorted_value(C,C[:,1],k,np.full(86,5))
        for _,r in t.iterrows():
            ah=base*r[f'gain_{k}']/100*1000/86
            energy=ah*k*vv/1000
            saved=r.saved_pct*10
            rows.append([k,r.coverage,r.policy,base,ah,*vv,*energy,hours,saved*hours,
                         saved*9,energy[0]*.234,energy[1]*.278,
                         '2.4 Ah; cycles 6-10; 1 x 0.48 A + 4 x 2.4 A; discharge only',
                         'cycle_summary_v2.csv; stage0_preprocess.py; analysis_history.py',
                         'USD 0.234-0.278/kWh LCOS proxy, not revenue; https://escholarship.org/uc/item/2ws2c6jw Table 4'])
    save(pd.DataFrame(rows,columns='pack_size coverage policy base86_Ah delta1000_pack_Ah V_p05 V_p95 delta_kWh_at_V05 delta_kWh_at_V95 discharge_h_per_block saved_discharge_channel_h_vs_A saved_nominal_discharge_h_vs_A LCOS_equiv_USD_1 LCOS_equiv_USD_2 assumption source cost_source'.split()),out/'table4_economics.csv')

def fig_breakeven(be, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    x = np.arange(len(be))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, be.need_drho_per_5cyc, w, color=GRAY, label="본전에 필요한 ρ 개선")
    b2 = ax.bar(x + w / 2 + 0.01, be.actual_drho_per_5cyc, w, color=ORANGE, label="실제 ρ 개선 (GP)")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"+{r.get_height():.3f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}직렬" for k in be.pack_size])
    ax.set_ylabel("진단 5사이클 추가당 순위 정확도 개선 (Δρ)")
    ax.set_title(f"추가 진단의 손익분기  |  필요한 개선의 약 1/{be.ratio_need_over_actual.median():.0f}만 얻는다", fontsize=12)
    ax.set_ylim(0, .075)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.995, 0.005, "필요 Δρ = 진단 비용(5사이클당 %p) ÷ 곡선 기울기(ρ 0.6~0.8). 실제 Δρ = GP ρ의 10~40사이클 선형 추세",
             ha="right", va="bottom", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def figures(t):
    cb=binned(read('analysis_ranking/curve'))
    fig,axes=plt.subplots(1,4,figsize=(16,4.8),sharey=True,layout='constrained')
    for ax,k in zip(axes,packs):
        c=cb[cb.pack_size==k]
        ax.fill_between(c.bin,c.p05,c.p95,color='#dce9f3')
        ax.plot(c.bin,c['mean'],color='#306993',label='가상 순위 정렬 평균')
        g=rank[rank.pack_size==k].groupby('point')[['rho','gain_net']].mean()
        ax.axhline(g.at['deep_sorting_seedmean','gain_net'],ls=':',color='#516576',label='Deep Sorting 50개 시드 평균')
        for m,s,col,label in [('current','s','#728397','현행'),('ridge','D','#252849','리지'),('gp10','o','#d65d22','GP 10사이클')]:
            ax.scatter(*g.loc[m],marker=s,color=col,label=label,zorder=4,s=60)
        x,y=h.loc['cap_history',['rho',f'free_{k}']]
        ax.scatter(x,y,color='#008064',marker='*',s=230,label='이력 + 입고 용량',zorder=5)
        ax.annotate(f'+{y:.1f}%',(x,y),xytext=(-9,14),textcoords='offset points',ha='right',color='#00664c')
        ax.set(xlim=(.2,1.01),title=f'{k}직렬',xlabel='수명 순위 상관계수 ρ')
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('현행 대비 누적 용량 증가율 (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=6,fontsize=10)
    fig.suptitle('수명 순위와 팩 성능  |  86셀, 10사이클 기준, 음영은 가상 순위 정렬의 5~95% 구간')
    finish(fig,1)
    fig_breakeven(read('analysis_ranking/breakeven'),out/'fig2.png')
    a=read('analysis_history/sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True,layout='constrained')
    for ax,m,label in zip(axes,['error_new','coverage'],['신규 입고 이력 오류율 (%)','이력 보유율 (%)']):
        g=a[(a.kind==m)&(a.model=='cap_history')].groupby('level').rho
        x=g.mean().index*100
        ax.fill_between(x,g.quantile(.05),g.quantile(.95),color='#cbe9e3',label='추출별 5~95% 구간')
        ax.plot(x,g.mean(),'o-',color='#00786b',lw=2,label='이력 + 입고 용량')
        ax.axhline(h.at['gp10','rho'],ls='--',color='#cc521a',label='GP 10사이클 (ρ = 0.685)')
        ax.set(xlabel=label,xticks=x)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('수명 순위 상관계수 ρ')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    fig.suptitle('이력의 정확도와 보유율에 따른 수명 예측 성능')
    finish(fig,3)
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained',sharey=True)
    for ax,k in zip(axes.flat,packs):
        for m,color,marker,label in [('A','#ca501b','s','A 전수 진단'),('Z','#64748b','^','Z 추가 진단 없음'),('B','#00786b','o','B 이력 없는 셀만 진단')]:
            g=t[t.policy.str.startswith(m)]
            ax.plot(g.coverage*100,g[f'gain_{k}'],marker=marker,color=color,label=label,lw=2)
            if m=='B':
                for x,y,s in zip(g.coverage*100,g[f'gain_{k}'],g.saved_pct):
                    ax.annotate(f'{s:.1f}%',(x,y),xytext=(0,9),textcoords='offset points',ha='center',color=color,fontsize=9)
        ax.set(title=f'{k}직렬',xlabel='이력 보유율 (%)',xticks=[0,25,50,75,100],ylabel='현행 대비 증가율 (%)',xlim=(-7,107),ylim=(-4,27))
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('혼합 재고의 누적 용량 증가율  |  초록색 숫자는 전수 진단 대비 추가 진단량 절감률')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    finish(fig,4)

def finish(fig,i):
    fig.savefig(out/f'fig{i}.png',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage7-only', action='store_true', help='Reuse the committed Stage 6 tables')
    if parser.parse_args().stage7_only:
        from stage6_stopping import style
        style()
    else:
        run()
    tests()
    t=tables()
    economics(t)
    figures(t)
    from stage7_summary import write
    write(res/'SSBT_Stage6-7.html')
