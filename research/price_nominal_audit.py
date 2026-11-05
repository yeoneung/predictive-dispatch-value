"""Check certainty-equivalent LP against refined DP on actual planning states."""
import hashlib,json
from pathlib import Path
import numpy as np
from dispatch import PRICE,WEAR
from preinterval_extension import ROOT,prepare,read
from preinterval_dispatch import command_tables,command_action
from price_lp_extension import action

def main():
    rows=[]
    for path in sorted((ROOT/'extensions/price_lp').glob('*/summary.json')):
        r=read(path)
        if r['tariff']!='hinge' or r['regime']!='tou': continue
        original,_,meta,splits,prices,profile,_,_,cap,cuts,_,_=prepare(ROOT/'extensions/prices'/path.parent.name)
        data=splits['test']; b=np.array(meta['battery']); z=np.load(path.parent/'trajectory.npz'); base=profile[data['slot']]
        # Four predetermined positions per sequence, independent of savings.
        for k in np.linspace(0,len(base)-1,4,dtype=int):
            soc=.5 if k==0 else z['soc'][k-1]; end=cuts['test'][0][k]
            f=base[k:end].copy(); h=min(16,len(f)); residual=0 if k==0 else data['load_kw'][k-1]-base[k-1]
            f[:h]=np.clip(f[:h]+residual*np.exp(-(np.arange(h)+1)/4),0,cap)
            pp=prices['test'][k:end]; G=r['threshold']; lam=r['coefficient']
            u,lp,_=action(f,pp,soc,b,G,lam,True); groups=np.zeros(len(f),dtype=np.int64)
            nodes=np.zeros((48,1)); weights=np.ones(1); ends=np.full(len(f),len(f))
            result=dict(case=path.parent.name,index=int(k),horizon=len(f),lp_value=lp,lp_command=u)
            for ns in [41,81,161]:
                grid=np.linspace(.1,.9,ns)
                table=command_tables(f,pp,groups,ends,nodes,weights,cap,grid,b,G,lam,WEAR)
                du,q=command_action(soc,np.array([f[0]]),weights,pp[0],grid,table[1],b,G,lam,WEAR)
                value=q+PRICE*b[3]*b[0]*soc
                assert value>=lp-1e-5,(path,k,ns,value,lp)
                result[f'gap_{ns}']=value-lp; result[f'command_{ns}']=du
            assert result['gap_161']<=result['gap_41']+1e-5
            rows.append(result)
    assert len(rows)==56
    out=ROOT/'analysis/comparator_completion/nominal_audit.json'
    result=dict(cases=len(rows),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows,
        mean_gap_41=float(np.mean([r['gap_41'] for r in rows])),mean_gap_161=float(np.mean([r['gap_161'] for r in rows])))
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__': main()
