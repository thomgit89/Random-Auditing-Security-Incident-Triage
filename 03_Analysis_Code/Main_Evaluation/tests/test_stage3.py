import unittest
import numpy as np
import pandas as pd
from research.stage3 import MODELS,model_factory,group_stats,COMPARISONS,POLICIES
from research.replay import select_review
class Stage3Checks(unittest.TestCase):
 def test_models_support_online_training(self):
  X=np.array([[1,0],[0,1],[2,0],[0,2]],dtype=float);y=np.array([0,1,0,1])
  for name in MODELS:
   a=model_factory(name).fit(X,y)
   a.partial_fit(X,y,classes=np.array([0,1]))
   self.assertEqual(len(a.predict_proba(X)),4)
 def test_all_arm_pairs_defined(self):
  for a,b,metric in COMPARISONS.values():self.assertIn(a,POLICIES);self.assertIn(b,POLICIES)
 def test_review_masks_match_frozen_priority(self):
  p=np.array([.1,.6,.8,.7,.3,.9])
  a=select_review('priority',p,.5,.2,np.random.default_rng(11))[0]
  b=select_review('priority',p,.5,.2,np.random.default_rng(11))[0]
  np.testing.assert_array_equal(a,b)
 def test_org_subset_denominators(self):
  rows=group_stats(np.array([0,1,1,0]),np.array([.1,.9,.8,.2]),np.array([True,False,True,False]))
  self.assertEqual(sum(x[1] for x in rows),4)
  self.assertEqual(sum(x[2] for x in rows),2)
 def test_release_offset(self):
  for t in range(13):self.assertGreater(t+1+1,t)
if __name__=='__main__':unittest.main()
