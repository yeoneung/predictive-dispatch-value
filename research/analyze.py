"""Independent trajectory/billing audit and paired analysis of frozen outputs.

Derived reports are replaceable; raw experiment files are only read. A report
cannot be marked complete without all 238 cases and 21 central oracle bounds.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from inputs import load_split,data_path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).parent/'deps'))
import rainflow

METHODS=['no_battery','rule','cached','corrected','lookahead4h','lookahead24h','stochastic_cached','stochastic_corrected']
EXTRA=['pooled_rule','adaptive_rule','canonical_rule','pooled_stochastic']
PRICE=.2213

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def core(c):
    return c['grid']==41 and c['mode']==2 and c['threshold_quantile']==.9 and c['intensity']==1 and c['tariff'] in ['step','ramp','hinge']

def phase(c):
    if c['grid']==81: return 'fine'
    if c['mode']==1: return 'causal'
    if c['tariff'].endswith('unmatched'): return 'unmatched'
    return 'sensitivity'

def ci(groups,seed=20261104):
    """Fixed observed sites, paired two-month circular blocks, monthly weighting."""
    rng=np.random.default_rng(seed)
    totals=np.zeros(4000); n=0
    for x in groups:
        x=np.asarray(x,dtype=float); m=len(x); n+=m
        starts=rng.integers(0,m,size=(4000,(m+1)//2))
        ix=(starts[:,:,None]+np.arange(2))%m
        ix=ix.reshape(4000,-1)[:,:m]
        totals+=x[ix].sum(axis=1)
    low,high=np.quantile(totals/n,[.025,.975])
    return [float(low),float(high)]

def independently_bill(data,arr,c):
    a,s,g=arr['action_kw'],arr['soc'],arr['grid_kw']
    b=np.array(c['battery']); t=np.array(c['parameters']); load=data['load_kw']
    prior=np.r_[.5,s[:-1]]
    expected=prior+.25*(b[2]*np.maximum(-a,0)-np.maximum(a,0)/b[3])/b[0]
    errs=[np.max(np.abs(s-expected)),np.max(np.abs(g-load+a)),max(0,b[4]-s.min(),s.max()-b[5],np.abs(a).max()-b[1],-g.min())]
    assert max(errs)<1e-7,(c['site'],errs)
    np.testing.assert_array_equal(arr['utc_ns'],data['utc_ns'])
    assert np.all(np.diff(data['utc_ns'])==900_000_000_000)
    if t[0]==0: fee=.25*t[3]*(a<load-t[1])
    elif t[0]==1: fee=.25*t[3]*np.clip((g-t[1])/t[2],0,1)
    else: fee=.25*t[3]*np.maximum(g-t[1],0)
    totals={}
    for key in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==key)
        energy=.25*PRICE*g[ix].sum(); charge=fee[ix].sum()
        wear=.25*c['wear']*np.abs(a[ix]).sum()
        credit=PRICE*b[3]*b[0]*(s[ix[-1]]-prior[ix[0]])
        totals[key]=dict(energy_eur=float(energy),tariff_eur=float(charge),wear_eur=float(wear),credit_eur=float(credit),
                         cash_eur=float(energy+charge),total_eur=float(energy+charge+wear-credit))
    return totals,float(max(errs))

def cycle_values(s,months,energy):
    # Include initial SOC. Attribute a closed/half cycle to its end index;
    # full-sequence totals retain cycles crossing month boundaries.
    sums={str(m):np.zeros(3) for m in dict.fromkeys(months.tolist())}
    counts=0
    for depth,mean,count,start,end in rainflow.extract_cycles(np.r_[.5,s]):
        month=str(months[max(0,min(end-1,len(months)-1))])
        sums[month]+=energy*(300/4000)*count*np.array([depth,depth**1.5,depth**2])
        counts+=1
    return sums,counts

def audit_and_report(require_complete=False):
    manifest=read(ROOT/'data/manifest.json')
    out=ROOT/'analysis'; out.mkdir(exist_ok=True)
    datasets={}; data_summary=[]
    for site,meta in manifest['sites'].items():
        for split,path in meta['paths'].items():
            assert hashlib.sha256(data_path(meta,split).read_bytes()).hexdigest()==meta['sha256'][split]
            datasets[site,split]=load_split(meta,split)
        tr=datasets[site,'train']; va=datasets[site,'validation']; te=datasets[site,'test']
        assert len(set(tr['utc_ns'])&set(te['utc_ns']))==0
        assert len(set(va['utc_ns'])&set(te['utc_ns']))==0
        G=meta['thresholds'][1]['threshold_kw']
        base=te['profile_kw'][te['slot']]; pred=base.copy()
        pred[1:]+=np.exp(-.25)*(te['load_kw'][:-1]-base[:-1])
        pred=np.clip(pred,0,meta['forecast_cap_kw'])
        summary=dict(site=site,months=len(set(te['month'])),quarters=len(te['load_kw']),energy_kwh=meta['battery'][0],power_kw=meta['battery'][1],threshold_kw=G,
                     train_mean_kw=float(tr['load_kw'].mean()),validation_mean_kw=float(va['load_kw'].mean()),test_mean_kw=float(te['load_kw'].mean()),
                     train_exceed=float(np.mean(tr['load_kw']>G)),validation_exceed=float(np.mean(va['load_kw']>G)),test_exceed=float(np.mean(te['load_kw']>G)),
                     forecast_exceed=float(np.mean(pred>G)),forecast_mae_kw=float(np.abs(pred-te['load_kw']).mean()))
        data_summary.append(summary)
        # Independently recompute the matched TRAINING burdens at every G.
        for th in meta['thresholds']:
            ex=np.maximum(tr['load_kw']-th['threshold_kw'],0)
            v=np.mean(ex>0)
            assert abs(v-np.clip(ex/th['width_kw'],0,1).mean()*th['ramp_multiplier'])<1e-12
            assert abs(v-ex.mean()*th['hinge_per_kw'])<1e-12
    cases=[]; rows=[]; aging=[]; oracle=[]; incomplete=[]; maxerr=0.; audited=0
    for folder in sorted((ROOT/'results').iterdir()):
        if not (folder/'config.json').exists(): continue
        c=read(folder/'config.json'); c['case']=folder.name; c['phase']=phase(c)
        if not all((folder/f'{m}.json').exists() for m in METHODS):
            incomplete.append(folder.name); continue
        assert c['rule']['cost_eur']==min(x['cost_eur'] for x in c['rule_candidates'])
        data=datasets[c['site'],'test']
        values={}
        available=METHODS+[m for m in EXTRA if (folder/f'{m}.json').exists()]
        for method in available:
            result=read(folder/f'{method}.json'); arr=dict(np.load(folder/f'{method}.npz'))
            monthly,err=independently_bill(data,arr,c)
            maxerr=max(maxerr,err); audited+=1
            assert abs(sum(x['total_eur'] for x in monthly.values())-result['total_eur'])<1e-5
            for reported in result['months']:
                for key in ['energy_eur','tariff_eur','wear_eur','credit_eur','total_eur']:
                    assert abs(monthly[reported['month']][key]-reported[key])<1e-5
            values[method]=result
            for month,bill in monthly.items():
                rows.append(dict(case=folder.name,site=c['site'],tariff=c['tariff'],phase=c['phase'],core=core(c),quantile=c['threshold_quantile'],intensity=c['intensity'],method=method,month=month,**bill))
            if core(c):
                cycles,ncycles=cycle_values(arr['soc'],data['month'],c['battery'][0])
                for exponent_index,exponent in enumerate([1.,1.5,2.]):
                    for scale in [.5,1.,2.]:
                        for month,bill in monthly.items():
                            cycle_cost=float(cycles[month][exponent_index]*scale)
                            aging.append(dict(case=folder.name,site=c['site'],tariff=c['tariff'],method=method,month=month,exponent=exponent,scale=scale,cycle_cost_eur=cycle_cost,total_eur=bill['cash_eur']-bill['credit_eur']+cycle_cost))
        c['totals']={m:values[m]['total_eur'] for m in available}; cases.append(c)
        opath=folder/'oracle_60s.json'
        if core(c) and opath.exists():
            o=read(opath); lower=o['lower_bound']
            assert lower is not None and lower <= min(c['totals'].values())+1e-4
            if 'objective' in o:
                a=np.load(folder/'oracle_60s_action.npy'); s=np.load(folder/'oracle_60s_soc.npy')
                m,e=independently_bill(data,dict(action_kw=a,soc=s,grid_kw=data['load_kw']-a,utc_ns=data['utc_ns']),c)
                v=sum(x['total_eur'] for x in m.values())
                assert abs(v-o['objective'])<1e-4
                assert lower<=v+1e-4
            R=c['totals']['rule']; U=o.get('objective',R); N=c['totals']['no_battery']
            pool=c['totals'].get('pooled_rule',R)
            canonical=c['totals'].get('canonical_rule',R)
            e,p,ec,ed,sl,sh=c['battery']; alpha=PRICE*(1-ec*ed)+c['wear']
            certificate=alpha/ec*e*(sh-sl)
            if c['tariff']=='hinge':
                assert c['parameters'][3]>=c['wear']+alpha/(ec*ed)
                assert canonical-lower<=certificate+1e-4
            oracle.append(dict(case=folder.name,site=c['site'],tariff=c['tariff'],rule_eur=R,lower_eur=lower,incumbent_eur=U,
                               headroom_low_eur=max(0,R-U),headroom_high_eur=R-lower,
                               pooled_rule_eur=pool,pooled_headroom_low_eur=max(0,pool-min(U,min(c['totals'].values()))),pooled_headroom_high_eur=pool-lower,
                               canonical_rule_eur=canonical,canonical_gap_eur=canonical-lower,hinge_certificate_eur=certificate if c['tariff']=='hinge' else None,
                               rule_fraction_of_upper_savings=(N-R)/(N-lower) if N>lower+1e-8 else None,
                               solve_success=o['success'],bound_gap_eur=U-lower))
    df=pd.DataFrame(rows); cf=pd.DataFrame(data_summary)
    monthly_anchor=[]; anchor_trajectories=0
    for site in manifest['sites']:
        for variant in ['reference','matched_training']:
            folder=ROOT/'monthly_anchor'/f'{site}_{variant}'
            if not (folder/'summary.json').exists(): continue
            record=read(folder/'summary.json'); data=datasets[site,'test']
            assert min(record['candidate_scores'])==record['candidate_scores'][record['candidate_parameters'].index(record['selected'])]
            for method in ['rule','oracle']:
                arr=dict(np.load(folder/f'{method}.npz'))
                dummy=dict(site=site,battery=manifest['sites'][site]['battery'],parameters=[2.,0.,1.,0.],wear=.0375)
                bills,err=independently_bill(data,arr,dummy); total=0.
                for month,basebill in bills.items():
                    peak=arr['grid_kw'][data['month']==month].max()
                    total+=basebill['total_eur']+record['rate_eur_per_kw_month']*peak
                assert abs(total-record[method]['total_eur'])<1e-4
                anchor_trajectories+=1; maxerr=max(maxerr,err)
            assert record['oracle']['lower_bound_eur']<=record['rule']['total_eur']+1e-4
            assert abs(record['oracle']['total_eur']-record['oracle']['lower_bound_eur'])<1e-4
            monthly_anchor.append(dict(site=site,variant=variant,headroom_eur=record['headroom_eur'],rate=record['rate_eur_per_kw_month']))
    df.to_csv(out/'monthly_costs.csv',index=False); cf.to_csv(out/'data_diagnostics.csv',index=False)
    pd.DataFrame(oracle).to_csv(out/'oracle_headroom.csv',index=False)
    adf=pd.DataFrame(aging); adf.to_csv(out/'cycle_revaluation.csv',index=False)
    paired=[]; pooled=[]
    for c in cases:
        sub=df[df.case==c['case']].pivot(index='month',columns='method',values='total_eur')
        for method in METHODS[2:]+[m for m in EXTRA if m in sub]:
            d=(sub['rule']-sub[method]).to_numpy()
            paired.append(dict(case=c['case'],site=c['site'],tariff=c['tariff'],phase=c['phase'],core=core(c),quantile=c['threshold_quantile'],intensity=c['intensity'],method=method,
                               saving_eur=float(d.sum()),monthly_saving_eur=float(d.mean()),positive_months=int(np.sum(d>1e-6)),months=len(d),ci=ci([d]) if core(c) else None))
    for tariff in ['step','ramp','hinge']:
        for method in METHODS[2:]+EXTRA:
            sub=df[(df.core)&(df.tariff==tariff)].pivot(index=['site','month'],columns='method',values='total_eur')
            if method not in sub or sub[method].isna().any(): continue
            d=sub['rule']-sub[method]
            groups=[g.to_numpy() for _,g in d.groupby(level='site')]
            pooled.append(dict(tariff=tariff,method=method,saving_eur=float(d.sum()),monthly_saving_eur=float(d.mean()),ci=ci(groups),sites=len(groups),months=len(d),positive_months=int((d>1e-6).sum())))
    counts={p:sum(c['phase']==p for c in cases) for p in ['sensitivity','fine','causal','unmatched']}
    extra_complete=sum(core(c) and all(m in c['totals'] for m in EXTRA) for c in cases)==21
    pooled_complete=all(c['mode']==1 or all(m in c['totals'] for m in ['pooled_rule','canonical_rule']) for c in cases)
    complete=counts==dict(sensitivity=189,fine=21,causal=21,unmatched=7) and len(oracle)==21 and extra_complete and pooled_complete and len(monthly_anchor)==14
    report=dict(complete=complete,completed_cases=counts,pending_folders=incomplete,audited_trajectories=audited,anchor_trajectories=anchor_trajectories,monthly_anchor=monthly_anchor,maximum_physical_error=maxerr,
                months=sum(x['months'] for x in data_summary),distinct_quarters=sum(x['quarters'] for x in data_summary),paired=paired,pooled=pooled,oracle=oracle,
                data=data_summary,cases=[{k:v for k,v in c.items() if k not in ['rule_candidates','source_sha256']} for c in cases],
                convention='Positive saving = rule cost minus comparator cost. CI conditional on seven observed sites; two-month paired circular blocks; seed 20261104; 4000 draws.',
                audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (out/'report.json').open('w',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('COMPLETE',complete,'CASES',counts,'TRAJECTORIES',audited,'MAXERROR',maxerr,'ORACLES',len(oracle),flush=True)
    for row in pooled:
        if row['method'] in ['corrected','stochastic_corrected']: print(row,flush=True)
    if require_complete: assert complete,'The planned matrix is not yet complete'
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--require-complete',action='store_true'); a=p.parse_args()
    audit_and_report(a.require_complete)
