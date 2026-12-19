import numpy as np
from research.stage2 import review_select

def test_large_audit_count_no_uint8_overflow():
    p=np.linspace(0,1,5000)
    _,_,flags,_=review_select('priority_audit',p,.12,.4,np.random.default_rng(13))
    correct=int(np.asarray(flags,dtype=np.int64).sum())
    assert correct==240 and correct>255/2
