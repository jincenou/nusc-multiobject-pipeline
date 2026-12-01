import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools.prepare_rigid_dimension_variant import transform_gaussians


def test_affine_covariance_preserves_rotated_ellipsoids():
    rotations=Rotation.from_euler('xyz',[[17,39,-28],[55,-31,12]],degrees=True)
    quats=rotations.as_quat()[:,[3,0,1,2]]
    scales=np.array([[.01,.2,.035],[.09,.007,.04]])
    means=np.array([[1.,2.,0.],[2.,-3.,.4]])
    factors=np.array([1.006,1.067,.932])
    shifted, q, s, error=transform_gaussians(means,quats,scales,factors)
    before=rotations.as_matrix()*scales[:,None,:]
    expected=(factors[None,:,None]*before)@(factors[None,:,None]*before).transpose(0,2,1)
    after=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()*s[:,None,:]
    np.testing.assert_allclose(after@after.transpose(0,2,1),expected,rtol=1e-10,atol=1e-15)
    np.testing.assert_allclose(shifted,means*factors)
    assert shifted[0,2]==0 and error<1e-10


@pytest.mark.parametrize('factors',[[1,0,1],[1,float('nan'),1],[-1,1,1]])
def test_invalid_affine_rejected(factors):
    with pytest.raises(ValueError):
        transform_gaussians(np.zeros((1,3)),np.array([[1,0,0,0]]),np.ones((1,3)),factors)
