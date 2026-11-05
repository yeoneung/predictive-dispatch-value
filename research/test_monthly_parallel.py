import unittest
import numpy as np
from numba import set_num_threads
import monthly_stochastic_dispatch as serial
import monthly_parallel_dispatch as parallel
from dispatch import PRICE,WEAR
class ParallelTests(unittest.TestCase):
    def test_bitwise_backup_and_trajectory(self):
        set_num_threads(6)
        rng=np.random.default_rng(584); b=np.array([54.,27.,.95,.95,.1,.9]); s=np.linspace(.1,.9,17); m=np.linspace(0,500,41)
        weights=np.array([.1,.2,.2,.2,.2,.05,.04,.01])
        for _ in range(30):
            errors=rng.uniform(-100,150,8); w=rng.normal(size=(17,41)); mean=rng.uniform(0,300)
            args=(mean,errors,weights,450.,s,m,w,b,PRICE,WEAR,29.06)
            np.testing.assert_array_equal(serial.expected_backup(*args),parallel.expected_backup(*args))
        base=rng.uniform(10,200,40); load=rng.uniform(0,300,40); groups=np.arange(40,dtype=np.int64)%48
        nodes=rng.uniform(-50,150,(48,8)); terminal=np.broadcast_to((-PRICE*b[3]*b[0]*s)[:,None],(17,41)).copy()
        args=(base,groups,nodes,weights,450.,s,m,terminal,b,PRICE,WEAR,29.06)
        a=serial.backward(*args); c=parallel.backward(*args); np.testing.assert_array_equal(a,c)
        args=(load,base,groups,nodes,weights,.5,0.,s,m)
        x=serial.replay(*args,a,b,PRICE,WEAR,29.06,450.,16)
        y=parallel.replay(*args,c,b,PRICE,WEAR,29.06,450.,16)
        np.testing.assert_array_equal(x,y)
if __name__=='__main__': unittest.main()
