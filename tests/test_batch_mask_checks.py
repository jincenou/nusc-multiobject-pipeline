import unittest
import numpy as np
from tools.check_source_masks_batch import mask_metrics, reject_reasons


class BatchMaskChecksTests(unittest.TestCase):
    def test_compact_object_accepted_but_background_spill_held(self):
        mask=np.zeros((100,120),dtype=bool);mask[30:65,25:90]=True
        self.assertEqual(reject_reasons(mask_metrics(mask,[20,20,100,80]),.98),[])
        mask[:,:]=True
        self.assertIn('mask_spills_outside_GT_box',reject_reasons(mask_metrics(mask,[20,20,100,80]),.98))

    def test_disconnected_neighbor_held_even_with_high_model_score(self):
        mask=np.zeros((100,120),dtype=bool);mask[30:65,25:60]=True;mask[30:65,70:90]=True
        self.assertIn('fragmented_foreground',reject_reasons(mask_metrics(mask,[20,20,100,80]),.999))

    def test_nonfinite_model_confidence_is_not_accepted(self):
        mask=np.zeros((100,120),dtype=bool);mask[30:65,25:90]=True
        self.assertIn('low_SAM_confidence',reject_reasons(mask_metrics(mask,[20,20,100,80]),float('nan')))


if __name__=='__main__':unittest.main()
