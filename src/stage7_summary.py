from pathlib import Path
from base64 import b64encode
import pandas as pd
def write(report):
    r=report.parent
    def fig(name):
        return '<img alt="'+name+'" src="data:image/png;base64,'+b64encode((r/name).read_bytes()).decode()+'">'
    def table(d,cols):
        t=d.copy()
        t.columns=cols.split()
        return '<div>'+t.to_html(index=False,float_format=lambda x:f'{x:,.2f}',na_rep='—',border=0)+'</div>'
    def read(name):
        return pd.read_csv(next(r.glob(name+'*.csv')))
    a=read('stage6/stopping_table')
    b=read('stage7/table1')
    c=read('stage7/table2')
    d=read('stage7/table3')
    e=read('stage7/table4')
    assert len(a)==20 and len(b)==128 and len(c)==36 and len(d)==25 and len(e)==100
    assert a.logs_available.eq(20).all() and a.triggers.sum()==0
    t=a.pivot(index='pack_size',columns='rule',values='R_pct')
    assert (t.fixed10<t.S1).all()
    q=b[(b.vs=='uniform')&(b.budget=='AUC')].copy()
    q['p']=q.p.map(lambda x:f'{x:.5f}')
    q['diag']=(q.DFF_R_diag-q.other_R_diag)/30
    q['assign']=(q.DFF_R_assign-q.other_R_assign)/30
    names=dict(current='현행',point_teol='GP 수명 정렬',true_sort='실제 수명 정렬',deep_sorting_author='Deep Sorting 저자',deep_sorting_seedmean='Deep Sorting 50시드',x10='리지 10',history_only='이력',cap_history='이력 + 입고 용량',gp10_cap_history='GP + 이력 + 입고 용량')
    w=c.pivot(index='model',columns='pack_size',values='gain86_pct').reindex(names)
    w.insert(0,'rho',c.groupby('model').rho.first().map(lambda x:f'{x:.3f}' if pd.notna(x) else '—'))
    w.index=w.index.map(names)
    m=e[(e.coverage==.5)&(e.policy=='B_history_first')]
    report.write_text(f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SSBT | 추가 진단의 가치</title>
<style>body{{font:16px/1.75 -apple-system,BlinkMacSystemFont,'Malgun Gothic',sans-serif;color:#19354a;max-width:1020px;margin:4% auto;padding:0 4%;word-break:keep-all}}h1,h2{{line-height:1.4;letter-spacing:-.04em}}h2{{margin-top:2em;border-top:2px solid #25736f;padding-top:14px}}b,small,a{{color:#00746b}}img{{width:100%;max-height:660px;object-fit:contain;margin:16px auto}}div{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}}th,td{{padding:7px;text-align:right;border-bottom:1px solid #dde5ea}}th{{background:#e6f2f1}}td:first-child,th:first-child{{text-align:left}}p{{max-width:90ch}}@media print{{table,img{{break-inside:avoid}}h2{{break-after:avoid}}}}</style>
<small>SSBT　 /　 STAGE 6 + 7　 /　 e628005</small>
<h1>이력이 없는 셀만 10사이클까지 진단하면<br>전수 진단보다 적은 비용으로 팩 성능이 개선됐다</h1>
<p>86셀 중 절반의 이력을 아는 조건에서 추가 진단 대상은 86개에서 43개로 줄었다. 이력 우선 정책의 누적 용량 증가율은 전수 진단보다 1.87~5.29%p 높았다. 30개 이력 보유 조합의 평균이며, 같은 재고를 반복 사용했다.</p>
<h2>01　중단 규칙 | 10사이클 고정이 실시간 규칙 중 손실이 가장 낮았다</h2>
<p>아래는 DFF 20회 평균 총 손실 R(%)이다. 낮을수록 좋다. 사후 최적은 실제 미래를 보고 각 반복의 7개 지점 중 손실이 가장 작은 곳을 고른 참고값이다.</p>
{table(t[['fixed10','S1','S2','S3','best']].reset_index(),'직렬수 10고정 S1 S2 S3 사후최적')}
<p>모델 기대값이 오르지 않을 때 멈춘 S1은 평균 17.25~20사이클로, 10사이클 고정보다 0.79~2.87%p 손해였다. 사후 최적 시점 평균은 4·8·12·16직렬 순으로 11, 12.25, 11.75, 16.25사이클이다. 10사이클보다 짧은 진단은 이 비교에서 평가하지 않았다.</p>
{fig('stage6/fig_stopping.png')}
<p>80개 로그에서 추정 상대 손실의 90% 분위수 최솟값은 20.24%로 S2 기준 5%를 넘었다. 후보 셀 최대 DFF도 최소 0.127로 S3 기준 0.1을 넘었다. 셀별 독립 샘플링과 제한적인 예측 개선이 가능한 설명이지만 원인별 기여는 분리하지 않았다. 95% 분위수와 3라운드 연속 불변 조건에서도 발동은 각각 0회였다. 두 규칙은 40사이클로 처리했고 조기 중단 사례가 없어 조건부 실패율을 계산하지 않았다.</p>
<h2>02　Stage 5 검정 | DFF의 일관된 우위는 관찰되지 않았다</h2>
<p>10~40사이클의 손실 곡선 아래 면적을 30으로 나눈 차이(%p)다. 양수면 DFF의 손실이 Uniform보다 크다. 16직렬에서는 배정 손실이 줄었지만 진단 손실이 더 크게 늘었다. 이 설명은 다른 세 팩에 그대로 적용되지 않는다.</p>
{table(q[['pack_size','avg_delta_pp','diag','assign','p']],'직렬수 총손실차 진단손실차 배정손실차 양측p')}
<p>같은 반복 번호 20쌍으로 Wilcoxon 부호순위 검정을 수행했다. 같은 셀을 재사용해 p값은 참고용이다. 차이가 모두 0이면 검정을 생략했다. 보조 비교는 팩·지점별 세 방법에 Holm 보정을 적용했다. 총 400실행 모두 R ≤ 5%에 도달하지 않아 McNemar 검정을 생략했다.</p>
<h2>03　동일한 10사이클 기준 | 현행 대비 누적 용량 증가율 (%)</h2>
{table(w.reset_index(),'방법 ρ 4직렬 8직렬 12직렬 16직렬')}
<p>이력 + 입고 용량의 86셀 개선폭은 12.11~22.57%다. 64셀 재고 100개에서 평균은 14.94~17.34%, 하위 5% 지점은 4.29~9.27%, 현행을 이긴 비율은 99~100%였다. Deep Sorting에는 수명 순위와 64셀 원자료가 없어 해당 칸은 비웠다. GP 수명 정렬은 전체 재고 10회 평균이며, 이력 민감도의 GP 기준은 별도 결합 예측값이다.</p>
{fig('stage7/fig1.png')}{fig('stage7/fig2.png')}{fig('stage7/fig3.png')}
<h2>04　이력 보유율 50% | 입고 5사이클 현행 대비 증가율 (%)</h2>
{table(d[d.coverage==.5][['policy','diag_cells','saved_pct','gain_4','gain_8','gain_12','gain_16']],'정책 진단셀수 절감률(%) 4직렬 8직렬 12직렬 16직렬')}
<p>A는 전수, B는 이력이 없는 셀만, C는 B에 이력 보유 셀 중 편차 상위 25% 또는 50%를 더 진단한다. Z는 추가 진단을 하지 않는다. 5→10사이클 구간만 절감률에 반영했다.</p>
{fig('stage7/fig4.png')}
<h2>05　1,000셀 환산 | 이력 보유율 50%, 정책 B</h2>
{table(m[['pack_size','delta_kWh_at_V05','delta_kWh_at_V95','saved_discharge_channel_h_vs_A','LCOS_equiv_USD_1','LCOS_equiv_USD_2']],'직렬수 증가량①(kWh) 증가량②(kWh) 절감(채널·h) 비용환산①($) 비용환산②($)')}
<p>누적 방전량 증가는 입고 현행 대비, 채널 시간 절감은 전수 진단 대비다. 86셀의 팩 누적 Ah 차이에 직렬수, 셀 전압, 1,000/86을 곱하고 1,000으로 나눴다. 실측 6~10사이클 평균 방전 전압의 5·95백분위(3.56·3.76V)를 사용했다. 1,000셀을 새로 최적화한 결과가 아니며 전압 시나리오는 신뢰구간이 아니다.</p>
<p>2.4Ah 셀의 0.2C 방전 1회와 1C 방전 4회를 실측 용량÷전류로 환산하면 평균 6.80시간이다. 충전과 휴지 시간은 제외했다. 공칭 용량으로는 9시간이다. <a href="https://escholarship.org/uc/item/2ws2c6jw">재사용 ESS 연구 표 4</a>의 균등화 저장비용 0.234·0.278 USD/kWh를 각각 적용한 참고 규모다. 판매 수익이나 순이익을 뜻하지 않는다.</p></html>""",encoding='utf-8')
