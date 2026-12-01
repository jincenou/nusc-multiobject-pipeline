import tempfile
import unittest
from pathlib import Path

from tools.segment_asset_supplement import correction_controls
from tools.source_screening_state import segmentation_key, digest, sha


class MaskCorrectionTest(unittest.TestCase):
    def test_box_cache_preserved_but_corrections_are_distinct(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'image';p.write_bytes(b'same source')
            row=dict(scene='scene',instance_token='instance')
            view=dict(source=str(p),sample_data_token='exposure',bbox_xyxy=[1,2,30,40])
            original=segmentation_key(row,view,'sam')
            self.assertEqual(original,digest(dict(protocol='sam_native_mask_v2',scene='scene',
                instance_token='instance',token='exposure',bbox=[1,2,30,40],source_sha256=sha(p),model_revision='sam')))
            view['sam_prompt']=dict(points=[[10,20]],labels=[0])
            negative=segmentation_key(row,view,'sam')
            self.assertNotEqual(original,negative)
            view['sam_prompt']['labels']=[1]
            self.assertNotEqual(negative,segmentation_key(row,view,'sam'))
            view.pop('sam_prompt');view['mask_postprocess']={'largest_component':True}
            self.assertNotEqual(original,segmentation_key(row,view,'sam'))

    def test_native_bounds_and_paired_labels_are_required(self):
        for prompt in [dict(points=[[1600,0]],labels=[0]),dict(points=[[-1,3]],labels=[1]),
                       dict(points=[[3,4]],labels=[]),dict(points=[[3,4]],labels=[2]),
                       dict(points=[[float('nan'),4]],labels=[1])]:
            with self.assertRaises(ValueError):correction_controls({'sam_prompt':prompt},(1600,900))
        self.assertEqual(correction_controls({'sam_prompt':{'points':[[1599,899]],'labels':[0]}},(1600,900)),
                         ([[1599,899]],[0],False,None))
        with self.assertRaises(ValueError):
            correction_controls({'sam_prompt':{'box_xyxy':[0,0,1601,900]}},(1600,900))
        self.assertEqual(correction_controls({'sam_prompt':{'box_xyxy':[1,2,30,40]}},(1600,900))[3],
                         [1,2,30,40])


if __name__=='__main__':unittest.main()
