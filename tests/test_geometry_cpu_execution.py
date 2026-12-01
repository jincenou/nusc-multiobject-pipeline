import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from tools.score_generated_geometry_batch import configure_execution


def arguments(batch):
    return Namespace(batch=batch, device='cuda', cpu_threads=16, batch_size=16)


def test_existing_cuda_launch_is_redirected_before_model_load(tmp_path):
    batch = tmp_path/'generation_batches/batch0001'
    batch.mkdir(parents=True)
    policy = tmp_path/'parallel_resource_authorization_20261130.json'
    policy.write_text(json.dumps({'geometry_scoring_device': 'cpu'}))
    args = arguments(batch)
    with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '6'}):
        result = configure_execution(args)
        import os
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert result['requested_device'] == 'cuda'
    assert result['effective_device'] == args.device == 'cpu'
    assert args.cpu_threads == args.batch_size == 8
    assert Path(result['policy']['path']) == policy


def test_authorized_gpu_execution_remains_explicit_without_cpu_policy(tmp_path):
    args = arguments(tmp_path/'generation_batches/batch0001')
    with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '4'}):
        result = configure_execution(args)
        import os
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '4'
    assert args.device == 'cuda'
    assert result['policy'] is None


def test_unrelated_directory_does_not_inherit_fresh_cohort_policy(tmp_path):
    (tmp_path/'parallel_resource_authorization_20261130.json').write_text(
        json.dumps({'geometry_scoring_device': 'cpu'}))
    args = arguments(tmp_path/'unrelated/batch0001')
    assert configure_execution(args)['effective_device'] == 'cuda'


def test_explicit_cpu_execution_hides_visible_devices(tmp_path):
    args = arguments(tmp_path/'batch0001')
    args.device = 'cpu'
    with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '0,1'}):
        configure_execution(args)
        import os
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
