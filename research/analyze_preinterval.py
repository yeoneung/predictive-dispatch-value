"""Independent pre-interval trajectory, causality and billing audit."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from inputs import load_split,data_path
from analyze import cycle_values
from analyze_extensions import audit,paired

ROOT=Path(__file__).resolve().parents[1]

def read(path): return json.loads(path.read_text(encoding='utf-8'))

def main(strict=False):
    manifest=read(ROOT/'data/manifest.json')['sites']; datasets={}
    for site,meta in manifest.items():
        for split in ['train','validation','test']:
            assert hashlib.sha256(data_path(meta,split).read_bytes()).hexdigest()==meta['sha256'][split]
        datasets[site]=load_split(meta,'test')
    sites=[]; months=[]; fine=[]; aging=[]; audited=0; maxerr=0.; clamp=[]; quantile_cases=0
    for path in sorted((ROOT/'extensions/preinterval_s41').glob('*/summary.json')):
        r=read(path); site=r['site']; data=datasets[site]; b=np.array(r['battery']); G=r['threshold']; lam=r['coefficient']
        key=dict(site=site,regime=r['regime'],spread=r['spread'],tariff=r['tariff'])
        assert r['selected_index']==int(np.argmin(r['candidate_scores']))
        assert r['selected']==r['candidates'][r['selected_index']]
        for src,digest in r['source_sha256'].items():
            assert hashlib.sha256((ROOT/'research'/src).read_bytes()).hexdigest()==digest,(path,src)
        original=read(ROOT/'extensions/prices'/path.parent.name/'summary.json')
        observed_rule=read(ROOT/'extensions/price_rules'/path.parent.name/'summary.json')
        np.testing.assert_array_equal(np.array(r['profile_kw']),np.array(original['profile_kw']))
        base=np.array(r['profile_kw'])[data['slot']]
        forecast=base.copy(); forecast[1:]+=np.exp(-.25)*(data['load_kw'][:-1]-base[:-1])
        forecast=np.clip(forecast,0,r['forecast_cap_kw'])
        observed_price=np.load(ROOT/'extensions/prices'/path.parent.name/'stochastic.npz')['price_eur_kwh']
        values={}; arrays={}
        def check(folder,method,reported,expected_forecast=None):
            nonlocal audited,maxerr
            z=dict(np.load(folder/f'{method}.npz'))
            np.testing.assert_array_equal(z['price_eur_kwh'],observed_price)
            np.testing.assert_allclose(z['forecast_kw'],forecast if expected_forecast is None else expected_forecast,atol=1e-11,rtol=0.)
            assert np.all(np.diff(z['utc_ns'])==900_000_000_000)
            a=z['action_kw']; u=z['command_kw']; prior=np.r_[.5,z['soc'][:-1]]
            lo=-np.minimum(b[1],(b[5]-prior)*b[0]/(.25*b[2]))
            hi=np.minimum(b[1],(prior-b[4])*b[0]*b[3]/.25)
            assert np.max(lo-u)<1e-7 and np.max(u-hi)<1e-7
            np.testing.assert_array_equal(a,np.minimum(u,data['load_kw']))
            bills,err=audit(data,z,b,observed_price,lambda ix,g:.25*lam*np.maximum(g[ix]-G,0).sum(),reported)
            if 'clamp_energy_kwh' in reported:
                assert abs(reported['clamp_energy_kwh']-.25*np.maximum(u-a,0).sum())<1e-9
                assert reported['clamp_intervals']==int(np.sum(u-a>1e-7))
            audited+=1; maxerr=max(maxerr,err)
            assert reported['total_eur']>=r['oracle_eur']-2e-4
            return bills,z
        for method in ['rule','frozen_rule','stochastic','deterministic','frozen_dp']:
            values[method],arrays[method]=check(path.parent,method,r[method])
            clamp.append(key|dict(method=method,intervals=len(forecast),clamp_intervals=r[method]['clamp_intervals'],
                                  clamp_energy_kwh=r[method]['clamp_energy_kwh']))
        qpath=ROOT/'extensions/preinterval_quantile_rules'/path.parent.name/'summary.json'
        qr=None
        if qpath.exists():
            qr=read(qpath); count=len(r['candidates']); choice=int(np.argmin(qr['scores']))
            assert choice==qr['selected_index']
            assert qr['forecast_quantile']==qr['levels'][choice//count]
            assert qr['selected']==r['candidates'][choice%count]
            np.testing.assert_allclose(qr['scores'][:count],r['candidate_scores'],atol=1e-7,rtol=0.)
            assert hashlib.sha256((ROOT/'research/preinterval_rule_check.py').read_bytes()).hexdigest()==qr['source_sha256']
            fq=forecast.copy()
            if qr['forecast_quantile'] is not None:
                idx=next(j for j,cum in enumerate(np.cumsum(r['weights'])) if cum>=qr['forecast_quantile'])
                group=(data['slot']//96>=5)*24+(data['slot']%96)//4
                fq=np.clip(fq+np.array(r['nodes'])[group,idx],0,r['forecast_cap_kw'])
            values['quantile_rule'],arrays['quantile_rule']=check(qpath.parent,'trajectory',qr['rule'],fq)
            qz=arrays['quantile_rule']; delta=qz['command_kw']-qz['action_kw']
            clamp.append(key|dict(method='quantile_rule',intervals=len(forecast),clamp_intervals=int(np.sum(delta>1e-7)),
                                  clamp_energy_kwh=float(.25*np.maximum(delta,0).sum())))
            quantile_cases+=1
        nmonths=len(values['rule'])
        sites.append(key|dict(case=path.parent.name,months=nmonths,selected_rule=r['selected'],
            rule_eur=r['rule']['total_eur'],stochastic_eur=r['stochastic']['total_eur'],
            saving_eur=r['rule']['total_eur']-r['stochastic']['total_eur'],
            frozen_rule_eur=r['frozen_rule']['total_eur'],frozen_dp_eur=r['frozen_dp']['total_eur'],
            observed_rule_eur=r['observed_rule_eur'],observed_stochastic_eur=r['observed_stochastic_eur'],
            observed_saving_eur=r['observed_rule_eur']-r['observed_stochastic_eur'],oracle_eur=r['oracle_eur'],
            forecast_rmse_kw=r['rule']['forecast_rmse_kw'],online_seconds=r['stochastic']['online_seconds']))
        if qr is not None:
            sites[-1].update(quantile_rule_eur=qr['rule']['total_eur'],quantile=qr['forecast_quantile'],
                            quantile_saving_eur=qr['rule']['total_eur']-r['stochastic']['total_eur'])
        for comparator in ['rule','frozen_rule']+(['quantile_rule'] if qr is not None else []):
            for method in ['stochastic','deterministic','frozen_dp']:
                for rb,mb in zip(values[comparator],values[method]):
                    assert rb['month']==mb['month']
                    months.append(key|dict(comparator=comparator,method=method,month=rb['month'],
                        saving_eur=rb['total_eur']-mb['total_eur'],cash_saving_eur=rb['cash_eur']-mb['cash_eur']))
        for method in ['rule','stochastic']+(['quantile_rule'] if qr is not None else []):
            cycles,_=cycle_values(arrays[method]['soc'],data['month'],b[0])
            for j,exponent in enumerate([1.,1.5,2.]):
                for scale in [.5,1.,2.]:
                    cost=sum(v['cash_eur']-v['credit_eur']+scale*cycles[v['month']][j] for v in values[method])
                    aging.append(key|dict(method=method,exponent=exponent,scale=scale,months=nmonths,total_eur=float(cost)))
        fpath=ROOT/'extensions/preinterval_s81'/path.parent.name/'summary.json'
        if fpath.exists():
            rf=read(fpath)
            assert rf['selected']==r['selected']; np.testing.assert_array_equal(rf['candidate_scores'],r['candidate_scores'])
            for method in ['rule','frozen_rule','stochastic']: check(fpath.parent,method,rf[method])
            fine.append(key|dict(months=nmonths,coarse_saving_eur=r['rule']['total_eur']-r['stochastic']['total_eur'],
                fine_saving_eur=r['rule']['total_eur']-rf['stochastic']['total_eur'],
                fine_cost_change_eur=rf['stochastic']['total_eur']-r['stochastic']['total_eur']))
            if qr is not None: fine[-1]['quantile_fine_saving_eur']=qr['rule']['total_eur']-rf['stochastic']['total_eur']
    out=ROOT/'analysis/preinterval'; out.mkdir(parents=True,exist_ok=True)
    for name,rows in dict(sites=sites,months=months,refinement=fine,cycle_costs=aging,clamps=clamp).items():
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    results=paired(pd.DataFrame(months),['regime','spread','tariff','comparator','method']) if months else []
    adf=pd.DataFrame(aging); cycle=[]
    if len(adf):
        for keys,g in adf.groupby(['regime','spread','tariff','exponent','scale']):
            costs=g.groupby('method')['total_eur'].sum(); nm=int(g[g.method=='rule']['months'].sum())
            for comparator in ['rule','quantile_rule']:
                if comparator in costs:
                    cycle.append(dict(zip(['regime','spread','tariff','exponent','scale'],keys))|
                         dict(comparator=comparator,saving_eur_per_month=(costs[comparator]-costs['stochastic'])/nm))
    report=dict(complete=len(sites)==32 and len(fine)==16 and quantile_cases==32,cases=len(sites),fine_cases=len(fine),quantile_cases=quantile_cases,
        audited_trajectories=audited,max_physical_error=maxerr,paired=results,cycle_revaluation=cycle,
        interpretation='Frozen and matched policies are separate; safety limiter is not tariff recourse; existing sites are reused.')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for row in results:
        if row['comparator'] in ['rule','quantile_rule'] and row['method']=='stochastic': print(json.dumps(row),flush=True)
    print('COMPLETE',report['complete'],'CASES',len(sites),'FINE',len(fine),'AUDIT',audited,'ERROR',maxerr,flush=True)
    if strict: assert report['complete']

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--complete',action='store_true'); main(p.parse_args().complete)
