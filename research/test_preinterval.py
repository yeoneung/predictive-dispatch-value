"""Independent objective checks and nonanticipativity falsification tests."""
import unittest
import numpy as np
from scipy.optimize import minimize_scalar
from dispatch import limits,next_soc,WEAR
from variable_dispatch import action,daily_tables
from preinterval_dispatch import command_action,command_tables,replay_commands,rule_commands
from preinterval_rule_check import shifted_forecast,simulate

class PreintervalTests(unittest.TestCase):
    def setUp(self):
        self.b=np.array([18.,9.,.95,.94,.1,.9]); self.grid=np.linspace(.1,.9,17)

    def independent_q(self,u,s,loads,weights,p,v,G,lam):
        a=np.minimum(u,loads); g=loads-a
        sn=s+.25*(self.b[2]*np.maximum(-a,0)-np.maximum(a,0)/self.b[3])/self.b[0]
        return np.dot(weights,.25*(p*g+WEAR*np.abs(a)+lam*np.maximum(g-G,0))+np.interp(sn,self.grid,v))

    def test_exact_expected_action_against_independent_piecewise_minimizer(self):
        rng=np.random.default_rng(20261105)
        for _ in range(100):
            s=rng.uniform(.1,.9); loads=rng.uniform(0,25,8); w=rng.dirichlet(np.ones(8)); p=rng.uniform(.03,.6)
            v=rng.normal(0,10,len(self.grid)); G=15.; lam=.5
            u,q=command_action(s,loads,w,p,self.grid,v,self.b,G,lam,WEAR)
            lo,hi=limits(s,self.b); hi=min(hi,loads.max()); cuts=[lo,hi,0.,*loads,*(loads-G)]
            cuts += [(s-sn)*self.b[0]/(.25*self.b[2]) if sn>=s else (s-sn)*self.b[0]*self.b[3]/.25 for sn in self.grid]
            cuts=sorted(set(c for c in cuts if lo<=c<=hi))
            f=lambda c:self.independent_q(c,s,loads,w,p,v,G,lam)
            best=min(f(c) for c in cuts)
            for l,r in zip(cuts[:-1],cuts[1:]):
                if r-l>1e-9: best=min(best,minimize_scalar(f,bounds=(l,r),method='bounded').fun)
            self.assertAlmostEqual(q,best,places=8); self.assertAlmostEqual(q,f(u),places=8)

    def test_degenerate_distribution_matches_observed_action(self):
        rng=np.random.default_rng(15)
        for _ in range(100):
            s=rng.uniform(.1,.9); load=rng.uniform(0,40); p=.3; v=rng.normal(size=len(self.grid))
            expected=action(s,load,p,self.grid,v,self.b,20.,.4,WEAR)
            actual=command_action(s,np.array([load]),np.ones(1),p,self.grid,v,self.b,20.,.4,WEAR)
            np.testing.assert_allclose(actual,expected,atol=1e-9)

    def test_optimizing_before_revelation_cannot_improve_expected_minimum(self):
        rng=np.random.default_rng(16)
        for _ in range(100):
            s=rng.uniform(.1,.9); loads=rng.uniform(0,40,8); w=rng.dirichlet(np.ones(8)); v=rng.normal(size=len(self.grid))
            _,q=command_action(s,loads,w,.3,self.grid,v,self.b,20.,.4,WEAR)
            lower=sum(wi*action(s,l,.3,self.grid,v,self.b,20.,.4,WEAR)[1] for l,wi in zip(loads,w))
            self.assertGreaterEqual(q,lower-1e-9)

    def fixture(self):
        base=np.full(16,15.); prices=np.tile(np.linspace(.1,.4,8),2)
        groups=np.zeros(16,dtype=np.int64); ends=np.r_[np.full(8,8),np.full(8,16)]
        nodes=np.tile([-8.,0.,12.],(48,1)); w=np.array([.2,.5,.3])
        return base,prices,groups,ends,nodes,w

    def test_current_and_future_loads_do_not_enter_commands(self):
        base,p,groups,ends,nodes,w=self.fixture(); loads=base+np.sin(np.arange(16))
        for matched in [True,False]:
            table=(command_tables if matched else daily_tables)(base,p,groups,ends,nodes,w,80.,self.grid,self.b,20.,.5,WEAR)
            args=(base,p,groups,ends,nodes,w,80.,self.grid,table,self.b,20.,.5,WEAR,4,matched)
            original=replay_commands(loads,*args)
            for k in [0,1,7,8,12]:
                changed=loads.copy(); changed[k:]=np.linspace(0,60,16-k)
                other=replay_commands(changed,*args)
                np.testing.assert_array_equal(original[0][:k+1],other[0][:k+1])
                np.testing.assert_array_equal(original[2][:k],other[2][:k])

    def test_next_day_prices_do_not_enter_current_day(self):
        base,p,groups,ends,nodes,w=self.fixture(); changed=p.copy(); changed[8:]*=10
        outputs=[]
        for price in [p,changed]:
            table=command_tables(base,price,groups,ends,nodes,w,80.,self.grid,self.b,20.,.5,WEAR)
            outputs.append(replay_commands(base,base,price,groups,ends,nodes,w,80.,self.grid,table,self.b,20.,.5,WEAR,16)[0])
        np.testing.assert_array_equal(outputs[0][:8],outputs[1][:8])

    def test_rule_nonanticipativity_and_common_safety_clamp(self):
        base,p,_,_,_,_=self.fixture(); load=base.copy(); lag=np.ones(16,dtype=np.bool_); lag[0]=False
        for pars in [[0.,0.,0.,20.],[1.,.15,.3,20.],[1.,.15,.3,20.,.5]]:
            args=(base,p,self.b,20.,np.array(pars),p*.5,p*1.5,80.,lag)
            original=rule_commands(load,*args)
            for k in [0,4,8]:
                otherload=load.copy(); otherload[k:]=0.
                other=rule_commands(otherload,*args)
                np.testing.assert_array_equal(original[0][:k+1],other[0][:k+1])
                np.testing.assert_array_equal(other[1],np.minimum(other[0],otherload))

    def test_quantile_rule_uses_no_current_or_future_realized_load(self):
        base,p,_,_,nodes,w=self.fixture(); profile=np.full(672,15.)
        data=dict(slot=np.arange(16),load_kw=base.copy(),utc_ns=np.arange(16,dtype=np.int64)*900_000_000_000)
        pars=[1.,.15,.3,20.,.5]
        f=shifted_forecast(data,profile,nodes,w,.9,80.)
        original=simulate(data,p,f,self.b,20.,pars,{},80.)
        for k in [0,4,8]:
            other={key:v.copy() for key,v in data.items()}; other['load_kw'][k:]=0.
            cf=shifted_forecast(other,profile,nodes,w,.9,80.)
            changed=simulate(other,p,cf,self.b,20.,pars,{},80.)
            np.testing.assert_array_equal(original[0][:k+1],changed[0][:k+1])

    def test_zero_shift_reproduces_original_causal_rule(self):
        base,p,_,_,nodes,w=self.fixture(); profile=np.full(672,15.)
        load=base+np.sin(np.arange(16)); lag=np.r_[False,np.ones(15,dtype=np.bool_)]
        data=dict(slot=np.arange(16),load_kw=load,utc_ns=np.arange(16,dtype=np.int64)*900_000_000_000)
        pars=[1.,.15,.3,20.,.5]
        f=shifted_forecast(data,profile,nodes,w,None,80.)
        expected=rule_commands(load,base,p,self.b,20.,np.array(pars),p,p,80.,lag)
        actual=simulate(data,p,f,self.b,20.,pars,{},80.)
        for a,b in zip(actual,expected): np.testing.assert_array_equal(a,b)

if __name__=='__main__': unittest.main()
