import pytest
from tools.render_supplement_assets import selected_generated_rows


def test_disjoint_shards_preserve_successes_and_skip_failures():
    state={'assets':[dict(item_index=i,status='failed' if i%7==0 else 'generated') for i in range(128)]}
    accepted=selected_generated_rows(state)
    parts=[[r['item_index'] for r in accepted][i::8] for i in range(8)]
    observed=[r['item_index'] for part in parts for r in selected_generated_rows(state,part)]
    assert len(observed)==len(set(observed))==len(accepted)
    assert set(observed)=={r['item_index'] for r in accepted}


@pytest.mark.parametrize('indices',[[1,1],[0],[99]])
def test_duplicate_failed_or_unknown_index_rejected(indices):
    state={'assets':[dict(item_index=0,status='failed'),dict(item_index=1,status='generated')]}
    with pytest.raises(AssertionError):selected_generated_rows(state,indices)


def test_duplicate_source_indices_rejected():
    with pytest.raises(AssertionError):selected_generated_rows({'assets':[dict(item_index=1,status='generated')]*2})
