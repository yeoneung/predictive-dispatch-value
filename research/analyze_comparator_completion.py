"""Independent replay accounting for stochastic monthly and price LP controls."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from inputs import load_split,data_path
from analyze_extensions import audit,paired
ROOT=Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text(encoding='utf-8'))

def main(strict=False):
    manifest=read(ROOT/'data/manifest.json')['sites']; datasets={}
    for site,meta in manifest.items():
        for split in ['train','validation','test']:
            assert hashlib.sha256(data_path(meta,split).read_bytes()).hexdigest()==meta['sha256'][split]
        datasets[site]=load_split(meta,'test')
    rows=[]; sites=[]; count=0; maxerr=0.; mc=0; pc=0
    def hashes(r):
        for file,digest in r['source_sha256'].items():
            assert hashlib.sha256((ROOT/'research'/file).read_bytes()).hexdigest()==digest,file
    def check(data,z,b,p,fee,r):
        nonlocal count,maxerr
        bills,err=audit(data,z,b,p,fee,r); maxerr=max(maxerr,err); count+=1
        assert len(bills)==len(r['months'])
        return bills
    def append(key,method,reference,cost):
        for a,b in zip(reference,cost):
            assert a['month']==b['month']
            rows.append(key|dict(method=method,month=a['month'],saving_eur=a['total_eur']-b['total_eur']))
    for path in sorted((ROOT/'extensions/monthly_stochastic').glob('*/summary.json')):
        r=read(path); hashes(r); site=r['site']; data=datasets[site]; b=np.array(r['battery'])
        anchor=read(ROOT/'monthly_anchor'/path.parent.name/'summary.json'); rate=anchor['rate_eur_per_kw_month']
        old=read(ROOT/f"extensions/monthly_control/{path.parent.name}_s17_m41/config.json")
        np.testing.assert_array_equal(old['profile_kw'],r['profile_kw']); assert old['forecast_cap_kw']==r['forecast_cap_kw']
        price_model=read(ROOT/f'extensions/preinterval_s41/{site}_tou0.2_hinge/summary.json')
        np.testing.assert_array_equal(r['nodes'],price_model['nodes'])
        np.testing.assert_array_equal(r['weights'],price_model['weights'])
        assert abs(sum(r['weights'])-1)<1e-12 and r['rate']==rate
        key=dict(experiment='monthly',site=site,regime=r['variant'],spread=0.,tariff='monthly',comparator='rule')
        methods={k:r[k] for k in ['cached_dp','corrected_dp']}
        for name,result in methods.items():
            z=dict(np.load(path.parent/f'{name}.npz'))
            bills=check(data,z,b,np.full(len(data['load_kw']),.2213),lambda ix,g:rate*g[ix].max(),result)
            assert result['total_eur']>=anchor['oracle']['lower_bound_eur']-2e-4
            append(key,'stochastic_'+name,anchor['rule']['months'],bills)
        for name in ['cached_dp','corrected_dp']:
            result=read(ROOT/f'extensions/monthly_control/{path.parent.name}_s17_m41/{name}.json')
            append(key,'deterministic_'+name,anchor['rule']['months'],result['months'])
            if name=='corrected_dp':
                append(key|dict(comparator='deterministic_corrected_dp'),'stochastic_corrected_dp',result['months'],r['corrected_dp']['months'])
        result=read(ROOT/f'extensions/monthly_lp/{path.parent.name}/summary.json')
        append(key|dict(comparator='lp'),'stochastic_corrected_dp',result['months'],r['corrected_dp']['months'])
        append(key,'lp',anchor['rule']['months'],result['months']); mc+=1
    for path in sorted((ROOT/'extensions/price_lp').glob('*/summary.json')):
        r=read(path); hashes(r); site=r['site']; data=datasets[site]; b=np.array(r['battery']); z=dict(np.load(path.parent/'trajectory.npz'))
        original=read(ROOT/'extensions/preinterval_s41'/path.parent.name/'summary.json')
        rule=read(ROOT/'extensions/preinterval_quantile_rules'/path.parent.name/'summary.json')['rule']
        base=np.array(r['profile_kw'])[data['slot']]; forecast=base.copy()
        forecast[1:]+=np.exp(-.25)*(data['load_kw'][:-1]-base[:-1]); forecast=np.clip(forecast,0,r['forecast_cap_kw'])
        np.testing.assert_allclose(z['forecast_kw'],forecast,atol=1e-10,rtol=0.)
        original_z=np.load(ROOT/'extensions/preinterval_s41'/path.parent.name/'stochastic.npz')
        np.testing.assert_array_equal(z['price_eur_kwh'],original_z['price_eur_kwh'])
        np.testing.assert_array_equal(z['action_kw'],np.minimum(z['command_kw'],data['load_kw']))
        prior=np.r_[.5,z['soc'][:-1]]; u=z['command_kw']
        lo=-np.minimum(b[1],(b[5]-prior)*b[0]/(.25*b[2])); hi=np.minimum(b[1],(prior-b[4])*b[0]*b[3]/.25)
        assert np.max(lo-u)<1e-7 and np.max(u-hi)<1e-7
        bills=check(data,z,b,z['price_eur_kwh'],lambda ix,g:.25*r['coefficient']*np.maximum(g[ix]-r['threshold'],0).sum(),r)
        assert r['total_eur']>=original['oracle_eur']-2e-4
        key=dict(experiment='price',site=site,regime=r['regime'],spread=r['spread'],tariff=r['tariff'],comparator='quantile_rule')
        append(key,'lp',rule['months'],bills)
        for name in ['deterministic','stochastic']: append(key,name,rule['months'],original[name]['months'])
        for name,reference in [('deterministic',original['deterministic']['months']),('lp',bills)]:
            append(key|dict(comparator=name),'stochastic',reference,original['stochastic']['months'])
        sites.append(key|dict(case=path.parent.name,months=len(bills),rule_eur=rule['total_eur'],lp_eur=r['total_eur'],
            deterministic_eur=original['deterministic']['total_eur'],stochastic_eur=original['stochastic']['total_eur'],
            oracle_eur=original['oracle_eur'],rule_headroom_eur=rule['total_eur']-original['oracle_eur']))
        pc+=1
    out=ROOT/'analysis/comparator_completion'; out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows); df.to_csv(out/'months.csv',index=False); pd.DataFrame(sites).to_csv(out/'price_sites.csv',index=False)
    summary=paired(df,['experiment','regime','spread','tariff','comparator','method']) if rows else []
    headroom=[]
    if sites:
        for key,g in pd.DataFrame(sites).groupby(['regime','spread','tariff']):
            headroom.append(dict(zip(['regime','spread','tariff'],key))|
                dict(months=int(g['months'].sum()),mean_eur=float(g['rule_headroom_eur'].sum()/g['months'].sum())))
    report=dict(complete=mc==14 and pc==32,monthly_cases=mc,price_cases=pc,audited_new_trajectories=count,max_physical_error=maxerr,paired=summary,price_headroom=headroom)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for r in summary:
        if r['tariff']!='none': print(json.dumps(r),flush=True)
    print('COMPLETE',report['complete'],'MONTHLY',mc,'PRICE',pc,'AUDITED',count,'ERROR',maxerr,flush=True)
    if strict: assert report['complete']

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--strict',action='store_true'); main(p.parse_args().strict)
