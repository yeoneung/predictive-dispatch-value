"""Independent LP falsification tests for the constant-price hinge certificate."""
import unittest
import numpy as np
from dispatch import solve,run_rule,cost,PRICE

class HingeStructureTests(unittest.TestCase):
    def test_random_and_adversarial_sequences(self):
        rng=np.random.default_rng(90517)
        largest=0.; ratios=[]
        for case in range(600):
            e=rng.uniform(5,150); power=rng.uniform(1,80)
            ec,ed=rng.uniform(.75,1,2); wear=rng.uniform(0,.15)
            b=np.array([e,power,ec,ed,.1,.9]); rho=ec*ed
            threshold=rng.uniform(5,180)
            alpha=PRICE*(1-rho)+wear
            breakeven=alpha/rho+wear
            lam=breakeven+rng.uniform(.001,4.)
            t=np.array([2.,threshold,threshold/10,lam])
            n=int(rng.integers(2,75))
            load=rng.uniform(0,2*threshold,n)
            if case%5==0: load.sort()
            if case%5==1: load=np.sort(load)[::-1].copy()
            if case%5==2: load[:n//2]=0.
            if case%5==3: load[-n//2:]=0.
            a,s,g=run_rule(load,b,t,np.array([threshold,power,0.]),wear,base=load)
            greedy=cost(a,s,load,b,t,wear)
            result=solve(load,.5,b,t,wear)
            self.assertTrue(result['success'])
            gap=greedy-result['lower_bound']
            bound=alpha/ec*e*(b[5]-b[4])
            self.assertGreaterEqual(gap,-1e-6)
            self.assertLessEqual(gap,bound+1e-6,(case,gap,bound))
            largest=max(largest,gap); ratios.append(gap/bound)
        print('Hinge certificate checked against 600 independent LPs. Maximum gap/bound:',max(ratios))

if __name__=='__main__': unittest.main()
