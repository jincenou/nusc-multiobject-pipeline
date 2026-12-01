import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from audit_subset_locality import locality_metrics, evidence_roles


class LocalityTests(unittest.TestCase):
    def test_extended_masks_are_required_and_bound_to_instance(self):
        files={k:dict(path=k+'.png') for k in ['input','target','gt','removed','alpha',
               'native_actor_alpha','unoccluded_asset_alpha','instance_0_alpha','edit_envelope']}
        view=dict(files=files,object_visibility=[dict(instance_token='car',visible_mask='instance_0_alpha.png')])
        self.assertEqual(evidence_roles(view,['car']),set(files))
        view['object_visibility'][0]['visible_mask']='wrong.png'
        with self.assertRaisesRegex(ValueError,'mask differs'):evidence_roles(view,['car'])
        view['object_visibility'][0]['visible_mask']='instance_0_alpha.png'
        del files['unoccluded_asset_alpha']
        with self.assertRaisesRegex(ValueError,'Incomplete'):evidence_roles(view,['car'])

    def test_changes_inside_two_selected_objects_are_not_background_damage(self):
        target=np.zeros((8,8,3),dtype=np.uint8);removed=target.copy()
        support=np.zeros((8,8));support[1:3,1:3]=1;support[5:7,5:7]=1
        removed[1,1]=255;removed[5,5]=255
        self.assertEqual(locality_metrics(target,removed,support)['exterior_changed_pixels'],0)
        removed[4,4]=255
        self.assertEqual(locality_metrics(target,removed,support)['exterior_changed_pixels'],1)

    def test_uint8_subtraction_and_invisible_view(self):
        target=np.full((4,4,3),255,dtype=np.uint8);removed=target.copy();removed[0,0]=0
        m=locality_metrics(target,removed,np.zeros((4,4)))
        self.assertEqual(m['exterior_max_difference'],255)
        self.assertEqual(m['exterior_changed_pixels'],1)

    def test_rounding_tolerance_and_bad_dimensions(self):
        a=np.zeros((4,4,3),dtype=np.uint8)
        self.assertEqual(locality_metrics(a,a+2,np.zeros((4,4)))['changed_pixels'],0)
        with self.assertRaises(ValueError):locality_metrics(a,a,np.zeros((2,2)))


if __name__=='__main__':unittest.main()
