from tools.reconcile_existing_preparation import outside_task_dataset, payload_exists


def test_collection_alias_is_not_another_dataset():
    assert not outside_task_dataset({'dataset': 'vehicles_json_20261105'})
    assert not outside_task_dataset({'dataset': 'nuscenes'})
    assert not outside_task_dataset({})
    assert outside_task_dataset({'dataset': 'waymo'})


def test_human_directory_payload_is_supported(tmp_path):
    assert not payload_exists(tmp_path)
    (tmp_path/'manifest.json').write_text('{}')
    assert payload_exists(tmp_path)
