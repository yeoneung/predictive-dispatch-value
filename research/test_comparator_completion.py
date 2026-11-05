import unittest
import numpy as np
from dispatch import PRICE,WEAR
import peak_dispatch as det
import monthly_stochastic_dispatch as sto
from price_lp_extension import action,replay
from preinterval_dispatch import command_tables,replay_commands

class ComparatorTests(unittest.TestCase):
    def setUp(self):
        self.b=np.array([18.,9.,.95,.94,.1,.9]); self.s=np.linspace(.1,.9,9); self.m=np.linspace(0,100,21)

    def test_degenerate_monthly_distribution(self):
        rng=np.random.default_rng(40); base=rng.uniform(5,25,12); groups=np.zeros(12,dtype=np.int64)
        nodes=np.zeros((48,1)); weights=np.ones(1)
        terminal=np.broadcast_to((-PRICE*self.b[3]*self.b[0]*self.s)[:,None],(9,21)).copy()
        expected=det.backward(base,self.s,self.m,terminal,self.b,PRICE,WEAR,3.)
        actual=sto.backward(base,groups,nodes,weights,70.,self.s,self.m,terminal,self.b,PRICE,WEAR,3.)
        np.testing.assert_allclose(actual,expected,atol=1e-10)
        load=base+np.sin(np.arange(12))
        for depth in [1,4]:
            x=det.replay_month(load,base,.5,0.,self.s,self.m,expected,self.b,PRICE,WEAR,3.,70.,depth)
            y=sto.replay(load,base,groups,nodes,weights,.5,0.,self.s,self.m,actual,self.b,PRICE,WEAR,3.,70.,depth)
            np.testing.assert_allclose(x,y,atol=1e-9)

    def test_pruned_stochastic_prefix_equals_full(self):
        rng=np.random.default_rng(42); nodes=np.tile([-5.,0.,20.],(48,1)); weights=np.array([.2,.5,.3])
        for _ in range(15):
            means=rng.uniform(5,25,4); groups=np.zeros(4,dtype=np.int64)
            w=rng.normal(size=(9,21)); soc=rng.uniform(.15,.85); peak=rng.uniform(15,60)
            args=(20.,means,groups,nodes,weights,70.,soc,peak,self.s,self.m,w,self.b,PRICE,WEAR,3.)
            np.testing.assert_allclose(sto.prefix(*args,True),sto.prefix(*args,False),atol=1e-8)

    def test_monthly_no_future_load_leak(self):
        base=np.full(8,15.); groups=np.zeros(8,dtype=np.int64); nodes=np.tile([-5.,0.,10.],(48,1)); weights=np.array([.2,.5,.3])
        terminal=np.broadcast_to((-PRICE*self.b[3]*self.b[0]*self.s)[:,None],(9,21)).copy()
        table=sto.backward(base,groups,nodes,weights,70.,self.s,self.m,terminal,self.b,PRICE,WEAR,3.)
        args=(base,groups,nodes,weights,.5,0.,self.s,self.m,table,self.b,PRICE,WEAR,3.,70.,4)
        original=sto.replay(base,*args)
        other=base.copy(); other[4:]=40.
        changed=sto.replay(other,*args)
        np.testing.assert_array_equal(original[0][:4],changed[0][:4])

    def test_lp_independent_accounting(self):
        rng=np.random.default_rng(43)
        for _ in range(20):
            load=rng.uniform(1,30,8); prices=rng.uniform(.07,.5,8); G=20.; lam=.7
            u,value,x=action(load,prices,.5,self.b,G,lam,True); a=x[8:16]-x[:8]
            soc=.5+np.cumsum(.25*(self.b[2]*np.maximum(-a,0)-np.maximum(a,0)/self.b[3])/self.b[0])
            grid=load-a
            cost=.25*np.sum(prices*grid+WEAR*np.abs(a)+lam*np.maximum(grid-G,0))-PRICE*self.b[3]*self.b[0]*(soc[-1]-.5)
            self.assertAlmostEqual(value,cost,places=8)
            self.assertGreaterEqual(grid.min(),-1e-8); self.assertGreaterEqual(soc.min(),.1-1e-8); self.assertLessEqual(soc.max(),.9+1e-8)

    def test_price_lp_information_order(self):
        base=np.full(8,15.); prices=np.tile([.1,.1,.4,.4],2); ends=np.r_[np.full(4,4),np.full(4,8)]
        original=replay(base,base,prices,ends,70.,self.b,20.,.7)
        for k in [0,2,4,6]:
            load=base.copy(); load[k:]=1.
            changed=replay(load,base,prices,ends,70.,self.b,20.,.7)
            np.testing.assert_allclose(original[0][:k+1],changed[0][:k+1],atol=1e-10)
        changed_prices=prices.copy(); changed_prices[4:]=2.
        changed=replay(base,base,changed_prices,ends,70.,self.b,20.,.7)
        np.testing.assert_allclose(original[0][:4],changed[0][:4],atol=1e-10)

    def test_fine_deterministic_dp_approaches_lp(self):
        base=np.array([5.,25.,12.,30.]); prices=np.array([.1,.4,.1,.4]); ends=np.full(4,4); groups=np.zeros(4,dtype=np.int64)
        grid=np.linspace(.1,.9,1601); nodes=np.zeros((48,1)); weights=np.ones(1)
        table=command_tables(base,prices,groups,ends,nodes,weights,70.,grid,self.b,20.,.5,WEAR)
        _,optimum,_=action(base,prices,.5,self.b,20.,.5,True)
        dpvalue=np.interp(.5,grid,table[0])+PRICE*self.b[3]*self.b[0]*.5
        self.assertGreaterEqual(dpvalue,optimum-1e-7); self.assertLess(dpvalue-optimum,.02)

if __name__=='__main__': unittest.main()
