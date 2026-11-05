"""Independent tests for newly added price and running-peak calculations."""
import unittest
import numpy as np
from scipy.optimize import minimize_scalar
from dispatch import PRICE,WEAR,limits,next_soc
from peak_dispatch import exact_action,objective,backward,prefix,backup
from variable_dispatch import action,stage,daily_tables,replay,rule
from price_extension import oracle,day_ends

class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.b=np.array([18.,9.,.95,.94,.1,.9]); self.grid=np.linspace(.1,.9,41)

    def test_peak_search_independent_piecewise_optimizer(self):
        rng=np.random.default_rng(20261104); s=np.linspace(.1,.9,7); m=np.linspace(0.,100.,11)
        for _ in range(60):
            soc=rng.uniform(.1,.9); peak=rng.uniform(0,65); load=rng.uniform(0,70)
            w=rng.normal(0,10,(len(s),len(m)))
            aa,qq=exact_action(soc,peak,load,s,m,w,self.b,PRICE,WEAR,12.)
            lo,hi=limits(soc,self.b); hi=min(hi,load)
            cuts=[lo,hi,0.,load-peak,load]
            cuts.extend([(soc-sn)*self.b[0]/(.25*self.b[2]) if sn>=soc else (soc-sn)*self.b[0]*self.b[3]/.25 for sn in s])
            cuts.extend(load-m); cuts=sorted(set(x for x in cuts if lo<=x<=hi))
            f=lambda x: objective(x,soc,peak,load,s,m,w,self.b,PRICE,WEAR,12.)
            best=min(f(x) for x in cuts)
            for left,right in zip(cuts[:-1],cuts[1:]):
                if right-left>1e-10: best=min(best,minimize_scalar(f,bounds=(left,right),method='bounded').fun)
            self.assertAlmostEqual(qq,best,places=7)

    def test_peak_pruning_preserves_action(self):
        s=np.linspace(.1,.9,9); m=np.linspace(0,100,21)
        rng=np.random.default_rng(7); w=rng.normal(size=(len(s),len(m))); load=np.array([35.,42.,30.])
        full=w.copy()
        for net in load[:0:-1]: full=backup(net,s,m,full,self.b,PRICE,WEAR,8.)
        expected=exact_action(.5,32.,load[0],s,m,full,self.b,PRICE,WEAR,8.)
        actual=prefix(load,.5,32.,s,m,w,self.b,PRICE,WEAR,8.)
        np.testing.assert_allclose(actual,expected,atol=1e-8)

    def test_variable_price_action_search(self):
        rng=np.random.default_rng(6); grid=self.grid
        for _ in range(60):
            soc=rng.uniform(.1,.9); load=rng.uniform(0,35); p=rng.uniform(.03,.6); G=20.; lam=.5
            value=rng.normal(size=len(grid)); aa,qq=action(soc,load,p,grid,value,self.b,G,lam,WEAR)
            lo,hi=limits(soc,self.b); hi=min(hi,load)
            cuts=[lo,hi,0.,load-G]
            cuts.extend([(soc-sn)*self.b[0]/(.25*self.b[2]) if sn>=soc else (soc-sn)*self.b[0]*self.b[3]/.25 for sn in grid])
            cuts=[x for x in cuts if lo<=x<=hi]
            expected=min(stage(x,load,p,G,lam,WEAR)+np.interp(next_soc(soc,x,self.b),grid,value) for x in cuts)
            self.assertAlmostEqual(qq,expected,places=8)

    def test_day_boundary_does_not_split_repeated_dst_hour(self):
        slots=np.r_[6*96+np.arange(12),6*96+np.arange(8,96),np.arange(8)]
        data=dict(slot=slots,utc_ns=np.arange(len(slots),dtype=np.int64)*900_000_000_000)
        ends,cuts=day_ends(data)
        np.testing.assert_array_equal(cuts,[0,100,108]); self.assertEqual(ends[10],100)

    def test_no_future_actual_load_in_price_action(self):
        grid=self.grid; b=self.b; base=np.full(8,20.); price=np.linspace(.1,.4,8)
        groups=np.zeros(8,dtype=np.int64); ends=np.full(8,8,dtype=np.int64)
        nodes=np.zeros((48,1)); weights=np.ones(1)
        table=daily_tables(base,price,groups,ends,nodes,weights,70.,grid,b,20.,.5,WEAR)
        load=base.copy(); changed=load.copy(); changed[1:]=60.
        args=(base,price,groups,ends,nodes,weights,70.,grid,table,b,20.,.5,WEAR,4)
        a=replay(load,*args)[0]; c=replay(changed,*args)[0]
        self.assertAlmostEqual(a[0],c[0],places=10)

    def test_price_lp_feasibility_and_greedy_lower_bound(self):
        rng=np.random.default_rng(91)
        for _ in range(12):
            n=24; load=rng.uniform(0,35,n); price=rng.uniform(.04,.6,n)
            data=dict(load_kw=load,month=np.repeat('test',n))
            result,a,s,g=oracle(data,price,self.b,20.,.4)
            self.assertLess(np.max(np.abs(a)),self.b[1]+1e-7)
            self.assertGreaterEqual(g.min(),-1e-7)
            self.assertAlmostEqual(result['total_eur'],result['lower_bound_eur'],places=5)

if __name__=='__main__': unittest.main()
