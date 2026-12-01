import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from baked_human_runtime import interpolate_alignment

class AlignmentTests(unittest.TestCase):
 def setUp(self):
  self.a=np.eye(4);self.a[:3,:3]*=2
  self.b=self.a.copy();self.b[0,3]=4
  self.ref=np.eye(4);self.ref[:3,3]=[1,2,3]
  self.rows=[dict(timestamp_us=100,asset_frame=0,world_from_native=self.a.tolist()),dict(timestamp_us=200,asset_frame=4,world_from_native=self.b.tolist())]
 def test_reference_coordinate_change_composes_once(self):
  world,slot=interpolate_alignment(self.rows,150,self.ref,5)
  expected=self.a.copy();expected[0,3]=2
  point=np.array([.2,.3,.4,1])
  np.testing.assert_allclose(world@self.ref@point,expected@point)
  self.assertEqual(slot,2)
 def test_exact_endpoints_and_no_extrapolation(self):
  for t,slot,m in [(100,0,self.a),(200,4,self.b)]:
   world,value=interpolate_alignment(self.rows,t,self.ref,5)
   self.assertEqual(value,slot);np.testing.assert_allclose(world@self.ref,m)
  for t in [99,201]:
   with self.assertRaises(ValueError):interpolate_alignment(self.rows,t,self.ref,5)
 def test_invalid_action_and_duplicate_time_rejected(self):
  with self.assertRaises(ValueError):interpolate_alignment(self.rows,200,self.ref,4)
  self.rows[1]['timestamp_us']=100
  with self.assertRaises(ValueError):interpolate_alignment(self.rows,100,self.ref,5)

if __name__=='__main__':unittest.main()
