import unittest
import numpy as np
from scipy.optimize import minimize_scalar
from dispatch import action,stage,next_soc,limits,backward,solve,interpolated,replay,run_rule,cost,PRICE

B = np.array([50.,25.,.95,.95,.1,.9])

class Tests(unittest.TestCase):
    def test_piecewise_search_independent(self):
        rng = np.random.default_rng(812)
        grid = np.linspace(.1,.9,41)
        for kind in range(3):
            t = np.array([kind,50.,5.,12.79 if kind<2 else 2.])
            for _ in range(30):
                soc,load = rng.uniform(.1,.9),rng.uniform(20,100)
                value = rng.normal(0,5,len(grid))
                a,q = action(soc,load,grid,value,B,t)
                lo,hi = limits(soc,B)
                hi = min(hi,load)
                cuts = [lo,hi,0.,load-t[1],load-t[1]-t[2]]
                for sn in grid:
                    cuts.append((soc-sn)*B[0]/(.25*B[2]) if sn>=soc else (soc-sn)*B[0]*B[3]/.25)
                cuts = sorted(set(x for x in cuts if lo<=x<=hi))
                def objective(a):
                    return stage(a,load,t)+np.interp(next_soc(soc,a,B),grid,value)
                reference = min(objective(x) for x in cuts)
                for l,r in zip(cuts[:-1],cuts[1:]):
                    if r-l>1e-10:
                        reference = min(reference,minimize_scalar(objective,bounds=(l+1e-12,r-1e-12),method='bounded').fun)
                self.assertAlmostEqual(q,reference,places=8)
    def test_milp_short_reference(self):
        for kind in range(3):
            t = np.array([kind,50.,5.,12.79 if kind<2 else 2.])
            load = np.array([30.,75.,55.,58.,35.,68.,43.,52.])
            ref = solve(load,.5,B,t)
            self.assertTrue(ref['success'])
            values = []
            for size in [41,161]:
                grid = np.linspace(.1,.9,size)
                table = backward(load,grid,B,t)
                v = interpolated(.5,grid,table[0])+PRICE*B[3]*B[0]*.5
                values.append(v)
            self.assertGreaterEqual(values[-1],ref['lower_bound']-1e-6)
            self.assertLess(values[-1]-ref['objective'],.25)
    def test_month_terminal_not_next_month(self):
        grid = np.linspace(.1,.9,41)
        t = np.array([0.,50.,5.,12.79])
        load = np.array([60.,30.,80.,40.])
        table = np.zeros((5,41))
        starts,ends = np.array([0,0,2,2]),np.array([2,2,4,4])
        for x,y in [(0,2),(2,4)]:
            table[x:y] = backward(load[x:y],grid,B,t)[:-1]
        a = replay(load,load,starts,ends,grid,table,B,t,16,2,200.)
        # Last-month entry can be corrupted without changing preceding action.
        table[2] = 1e8*grid
        b = replay(load,load,starts,ends,grid,table,B,t,16,2,200.)
        np.testing.assert_allclose(a[0][:2],b[0][:2],atol=1e-10)
    def test_rule_saturation_and_refill(self):
        t = np.array([0.,50.,5.,12.79])
        load = np.array([100.,60.,40.,55.])
        a,s,g = run_rule(load,B,t,np.array([50.,25.,2.]),base=load)
        self.assertLess(a[0],0.)
        self.assertAlmostEqual(g[1],50.)
        self.assertTrue(np.all((s>=.1-1e-9)&(s<=.9+1e-9)))
    def test_tariff_boundary(self):
        t = np.array([0.,50.,5.,12.79])
        for load in [60.,61.123456789,70.888888888]:
            a = load-50.
            self.assertAlmostEqual(stage(a,load,t),.25*(.2213*50+.0375*a))

    def test_stochastic_backup_and_zero_noise(self):
        from stochastic import backup as stochastic_backup
        from dispatch import backup as deterministic_backup
        grid=np.linspace(.1,.9,41)
        value=17*grid**2-40*grid
        t=np.array([0.,50.,5.,12.79])
        errors=np.array([-10.,2.,30.]); weights=np.array([.2,.5,.3])
        reference=sum(w*deterministic_backup(50+err,grid,value,B,t) for err,w in zip(errors,weights))
        np.testing.assert_allclose(stochastic_backup(50.,errors,weights,200.,grid,value,B,t,.0375),reference,atol=1e-11)
        np.testing.assert_allclose(stochastic_backup(50.,np.zeros(3),weights,200.,grid,value,B,t,.0375),deterministic_backup(50.,grid,value,B,t),atol=1e-11)

    def test_future_load_does_not_change_past_actions(self):
        from stochastic import replay as stochastic_replay
        grid=np.linspace(.1,.9,41); t=np.array([0.,50.,5.,12.79])
        base=np.full(6,55.); load=np.array([40.,60.,75.,30.,45.,90.])
        altered=load.copy(); altered[4:]=[120.,5.]
        table=backward(base,grid,B,t)
        starts=np.zeros(6,dtype=np.int64); ends=np.full(6,6,dtype=np.int64)
        for mode in [1,2]:
            a=replay(load,base,starts,ends,grid,table,B,t,4,mode,200.)[0]
            b=replay(altered,base,starts,ends,grid,table,B,t,4,mode,200.)[0]
            np.testing.assert_array_equal(a[:4],b[:4])
            nodes=np.zeros((48,3)); weights=np.array([.2,.5,.3]); groups=np.zeros(6,dtype=np.int64)
            a=stochastic_replay(load,base,groups,ends,nodes,weights,200.,grid,table,B,t,4,mode,.0375)[0]
            b=stochastic_replay(altered,base,groups,ends,nodes,weights,200.,grid,table,B,t,4,mode,.0375)[0]
            np.testing.assert_array_equal(a[:4],b[:4])

    def test_preinterval_action_uses_no_current_load(self):
        grid=np.linspace(.1,.9,41); t=np.array([0.,50.,5.,12.79])
        base=np.full(4,60.); table=backward(base,grid,B,t)
        starts=np.zeros(4,dtype=np.int64); ends=np.full(4,4,dtype=np.int64)
        a=replay(np.array([70.,70.,70.,70.]),base,starts,ends,grid,table,B,t,4,1,200.)[0]
        b=replay(np.array([100.,70.,70.,70.]),base,starts,ends,grid,table,B,t,4,1,200.)[0]
        self.assertEqual(a[0],b[0])

    def test_rainflow_depth_count(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).parent/'deps'))
        import rainflow
        cycles=list(rainflow.extract_cycles([0.,1.,0.,1.,0.]))
        self.assertAlmostEqual(sum(r[2]*r[0] for r in cycles),2.)
        self.assertAlmostEqual(sum(r[2]*r[0]**2 for r in cycles),2.)

if __name__ == '__main__':
    unittest.main()
