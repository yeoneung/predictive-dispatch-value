"""Independent accounting and paired analysis of the extension trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from inputs import load_split,data_path
from analyze import ci,independently_bill,cycle_values

ROOT=Path(__file__).resolve().parents[1]
P=.2213; W=.0375

def read(path): return json.loads(path.read_text(encoding='utf-8'))

def audit(data,z,b,prices,fee,reported):
    a,s,g=(z[k] for k in ['action_kw','soc','grid_kw']); prev=np.r_[.5,s[:-1]]
    np.testing.assert_array_equal(data['utc_ns'],z['utc_ns'])
    expected=prev+.25*(b[2]*np.maximum(-a,0)-np.maximum(a,0)/b[3])/b[0]
    err=max(np.max(np.abs(s-expected)),np.max(np.abs(g-data['load_kw']+a)),
            max(0.,b[4]-s.min(),s.max()-b[5],np.max(np.abs(a))-b[1],-g.min()))
    assert err<2e-6,err
    bills=[]
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month)
        energy=float(.25*np.sum(prices[ix]*g[ix])); tariff=float(fee(ix,g)); wear=float(.25*W*np.abs(a[ix]).sum())
        credit=float(P*b[3]*b[0]*(s[ix[-1]]-prev[ix[0]]))
        bills.append(dict(month=month,energy_eur=energy,tariff_eur=tariff,wear_eur=wear,credit_eur=credit,
                          cash_eur=energy+tariff,total_eur=energy+tariff+wear-credit))
    assert abs(sum(x['total_eur'] for x in bills)-reported['total_eur'])<2e-4
    if 'months' in reported:
        for x,y in zip(bills,reported['months']):
            assert x['month']==y['month']
            for k in ['energy_eur','tariff_eur','wear_eur','credit_eur','total_eur']: assert abs(x[k]-y[k])<2e-4
    return bills,float(err)

def paired(frame,by):
    rows=[]
    for keys,g in frame.groupby(by,sort=False):
        keys=keys if isinstance(keys,tuple) else (keys,)
        x=g['saving_eur'].to_numpy(); groups=[v['saving_eur'].to_numpy() for _,v in g.groupby('site',sort=False)]
        rows.append(dict(zip(by,keys))|dict(mean_eur=float(x.mean()),total_eur=float(x.sum()),ci95=ci(groups),
                    months=len(x),sites=g['site'].nunique(),winning_months=int(np.sum(x>1e-5)),
                    winning_sites=int(sum(v['saving_eur'].sum()>1e-5 for _,v in g.groupby('site')))))
    return rows

def main(strict=False):
    out=ROOT/'analysis/extensions'; out.mkdir(parents=True,exist_ok=True)
    manifest=read(ROOT/'data/manifest.json')['sites']; datasets={}
    for site,meta in manifest.items():
        for split in ['train','validation','test']:
            assert hashlib.sha256(data_path(meta,split).read_bytes()).hexdigest()==meta['sha256'][split]
        datasets[site]=load_split(meta,'test')
    counts=dict(size=0,monthly_dp=0,monthly_lp=0,monthly_fine=0,prices=0,price_fine=0)
    audited=0; maxerr=0.; size=[]; price=[]; pm=[]; aging=[]; monthly=[]; mm=[]; fine=[]; pf=[]
    for path in sorted((ROOT/'extensions/size').glob('*/summary.json')):
        r=read(path); folder=path.parent; site=r['site']; data=datasets[site]; b=np.array(r['battery']); n=len(data['load_kw'])
        for method in ['rule','canonical','oracle']:
            if not (folder/f'{method}.npz').exists(): continue
            z=np.load(folder/f'{method}.npz'); value=r[method]
            if r['tariff']=='monthly':
                bills,err=audit(data,z,b,np.full(n,P),lambda ix,g:29.06*g[ix].max(),value)
            else:
                c=dict(site=site,battery=b,parameters=r['parameters'],wear=W)
                bills,err=independently_bill(data,z,c)
                assert abs(sum(v['total_eur'] for v in bills.values())-value.get('total_eur',value.get('objective')))<2e-4
            maxerr=max(maxerr,err); audited+=1
        counts['size']+=1
        upper=r['headroom_upper_eur']; lower=r['headroom_lower_eur']
        assert upper is not None and lower is not None and lower<=upper+2e-4
        if r['tariff']=='hinge': assert r['hinge_condition'] and r['canonical_gap_eur']<=r['K_eur']+2e-4
        size.append(dict(site=site,power_ratio=r['power_ratio'],duration_hours=r['duration_hours'],tariff=r['tariff'],
                    energy_kwh=b[0],power_kw=b[1],K_eur=r.get('K_eur'),months=len(set(data['month'])),
                    headroom_lower_eur=lower,headroom_upper_eur=upper,rule_eur=r['rule']['total_eur']))
    for path in sorted((ROOT/'extensions/prices').glob('*/summary.json')):
        r=read(path); folder=path.parent; site=r['site']; data=datasets[site]; b=np.array(r['battery']); G=r['threshold']; lam=r['coefficient']
        rr=read(ROOT/'extensions/price_rules'/folder.name/'summary.json')
        if rr['family']=='reserve': assert min(rr['scores'])<rr['original_best_score']
        else: assert min(rr['scores'])>=rr['original_best_score']
        values={}; trajectories={}; fee=lambda ix,g:.25*lam*np.maximum(g[ix]-G,0).sum()
        for method in ['rule','stochastic','deterministic','oracle','no_battery']:
            z=np.load(ROOT/'extensions/price_rules'/folder.name/'trajectory.npz') if method=='rule' else np.load(folder/f'{method}.npz')
            reported=rr['rule'] if method=='rule' else r[method]
            bills,err=audit(data,z,b,z['price_eur_kwh'],fee,reported); values[method]=bills; trajectories[method]=dict(z)
            maxerr=max(maxerr,err); audited+=1
        counts['prices']+=1
        R=sum(v['total_eur'] for v in values['rule']); J=r['stochastic']['total_eur']; L=r['oracle']['lower_bound_eur']
        assert abs(r['oracle']['total_eur']-L)<2e-4 and min(R,J)>=L-2e-4
        summary=dict(case=folder.name,site=site,regime=r['regime'],spread=r['spread'],tariff=r['tariff'],months=len(values['rule']),
                     rule_eur=R,stochastic_eur=J,deterministic_eur=r['deterministic']['total_eur'],oracle_eur=L,
                     saving_eur=R-J,headroom_eur=R-L,rule_family=rr['family'],rule_selection_test_change_eur=rr['rule_improvement_eur'])
        price.append(summary)
        for method in ['stochastic','deterministic','oracle']:
            for rb,mb in zip(values['rule'],values[method]):
                pm.append(dict(site=site,regime=r['regime'],spread=r['spread'],tariff=r['tariff'],method=method,month=rb['month'],
                    saving_eur=rb['total_eur']-mb['total_eur'],cash_saving_eur=rb['cash_eur']-mb['cash_eur'],
                    wear_saving_eur=rb['wear_eur']-mb['wear_eur'],credit_difference_eur=rb['credit_eur']-mb['credit_eur']))
        for method in ['rule','stochastic']:
            cycles,_=cycle_values(trajectories[method]['soc'],data['month'],b[0])
            for i,exponent in enumerate([1.,1.5,2.]):
                for scale in [.5,1.,2.]:
                    cost=sum(v['cash_eur']-v['credit_eur']+scale*cycles[v['month']][i] for v in values[method])
                    aging.append(dict(site=site,regime=r['regime'],spread=r['spread'],tariff=r['tariff'],method=method,
                                      exponent=exponent,scale=scale,total_eur=float(cost)))
        finepath=ROOT/'extensions/price_grid81'/folder.name/'summary.json'
        if finepath.exists():
            rf=read(finepath); z=np.load(finepath.parent/'stochastic.npz')
            _,err=audit(data,z,b,z['price_eur_kwh'],fee,rf['stochastic']); maxerr=max(maxerr,err); audited+=1; counts['price_fine']+=1
            pf.append(summary|dict(fine_saving_eur=R-rf['stochastic']['total_eur'],fine_cost_change_eur=rf['stochastic']['total_eur']-J))
    for site,meta in manifest.items():
        data=datasets[site]; b=np.array(meta['battery']); n=len(data['load_kw'])
        for label in ['reference','matched_training']:
            anchor=read(ROOT/f'monthly_anchor/{site}_{label}/summary.json'); rate=anchor['rate_eur_per_kw_month']; R=anchor['rule']['total_eur']
            for method in ['cached_dp','corrected_dp','lp24h']:
                folder=ROOT/f'extensions/monthly_control/{site}_{label}_s17_m41'
                path=folder/f'{method}.json'; arr=folder/f'{method}.npz'
                if method=='lp24h':
                    folder=ROOT/f'extensions/monthly_lp/{site}_{label}'; path=folder/'summary.json'; arr=folder/'trajectory.npz'
                if not path.exists(): continue
                r=read(path); z=np.load(arr); bills,err=audit(data,z,b,np.full(n,P),lambda ix,g:rate*g[ix].max(),r)
                maxerr=max(maxerr,err); audited+=1
                counts['monthly_lp' if method=='lp24h' else 'monthly_dp']+=1
                monthly.append(dict(site=site,variant=label,method=method,total_eur=r['total_eur'],saving_eur=R-r['total_eur'],
                                    rule_eur=R,headroom_eur=anchor['headroom_eur'],months=len(bills)))
                for rb,mb in zip(anchor['rule']['months'],bills):
                    mm.append(dict(site=site,variant=label,method=method,month=mb['month'],saving_eur=rb['total_eur']-mb['total_eur']))
            path=ROOT/f'extensions/monthly_control/{site}_{label}_s33_m81_firstmonth/corrected_dp.json'
            if path.exists():
                rf=read(path); z=np.load(path.with_suffix('.npz')); mask=data['month']==data['month'][0]
                subset={k:(v[mask] if k!='profile_kw' else v) for k,v in data.items()}
                _,err=audit(subset,z,b,np.full(mask.sum(),P),lambda ix,g:rate*g[ix].max(),rf)
                maxerr=max(maxerr,err); audited+=1; counts['monthly_fine']+=1
                coarse=read(ROOT/f'extensions/monthly_control/{site}_{label}_s17_m41/corrected_dp.json')['months'][0]['total_eur']
                rulecost=anchor['rule']['months'][0]['total_eur']
                fine.append(dict(site=site,variant=label,coarse_cost=coarse,fine_cost=rf['total_eur'],rule_cost=rulecost,
                                 change_eur=rf['total_eur']-coarse,fine_saving_eur=rulecost-rf['total_eur']))
    tables=dict(size=size,price_sites=price,price_months=pm,price_aging=aging,monthly_sites=monthly,monthly_pairs=mm,
                monthly_refinement=fine,price_refinement=pf)
    for name,rows in tables.items(): pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    expected=dict(size=252,monthly_dp=28,monthly_lp=14,monthly_fine=14,prices=60,price_fine=16)
    report=dict(complete=counts==expected,counts=counts,expected=expected,audited_trajectories=audited,max_physical_error=maxerr,
                price_paired=paired(pd.DataFrame(pm),['regime','spread','tariff','method']),
                monthly_paired=paired(pd.DataFrame(mm),['variant','method']),
                excluded_price_cases='OMIE 2012-2014 unavailable from the verified official public repository; no substitute-year prices used')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['price_paired']},indent=2),flush=True)
    print('PRICE STOCHASTIC',json.dumps([x for x in report['price_paired'] if x['method']=='stochastic'],indent=2),flush=True)
    if strict: assert report['complete'],counts

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--complete',action='store_true'); args=p.parse_args(); main(args.complete)
