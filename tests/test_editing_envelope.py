import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from editing_envelope import box_envelope


class PhysicalEnvelopeTests(unittest.TestCase):
    def test_real_camera_frustum_and_actual_box_pose_determine_support(self):
        import torch
        K=torch.tensor([[100.,0.,100.],[0.,100.,100.],[0.,0.,1.]])
        camera=torch.eye(4);box=torch.eye(4);box[2,3]=5
        dimensions=torch.tensor([2.,2.,2.])
        def project():return box_envelope(K,camera,box,dimensions,200,200,padding_m=0,halo_pixels=0,feather_pixels=0)
        mask=project();ys,xs=mask.nonzero(as_tuple=True)
        self.assertEqual((int(xs.min()),int(xs.max()),int(ys.min()),int(ys.max())),(75,124,75,124))
        # The rear physical camera must not receive a copy of front support.
        camera[0,0]=-1;camera[2,2]=-1
        self.assertEqual(int(project().sum()),0)
        camera=torch.eye(4);box[0,3]=8
        self.assertEqual(int(project().sum()),0)
        box[0,3]=0;box[2,3]=-5
        self.assertEqual(int(project().sum()),0)

    def test_frame_edge_does_not_fade_a_box_covering_the_whole_view(self):
        import torch
        K=torch.tensor([[10.,0.,10.],[0.,10.,10.],[0.,0.,1.]])
        camera=torch.eye(4);box=torch.eye(4);box[2,3]=2
        mask=box_envelope(K,camera,box,torch.tensor([20.,20.,2.]),20,20)
        self.assertTrue(torch.equal(mask,torch.ones_like(mask)))

    def test_padding_cannot_create_an_edit_when_physical_box_is_outside_camera(self):
        import torch
        K=torch.tensor([[100.,0.,100.],[0.,100.,100.],[0.,0.,1.]])
        camera=torch.eye(4);box=torch.eye(4);box[2,3]=5;box[0,3]=7.1
        # The nearest possible core ray is x/z=6.1/6 > 1, beyond the image.
        # A padded box alone would enter the image (5.85/6.25 < 1).
        mask=box_envelope(K,camera,box,torch.tensor([2.,2.,2.]),200,200)
        self.assertEqual(int(mask.sum()),0)


if __name__=='__main__':unittest.main()
