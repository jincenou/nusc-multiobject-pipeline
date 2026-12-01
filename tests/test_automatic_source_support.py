from tools.check_source_masks_batch import automatic_source_support_reasons
from tools.prepare_automatic_source_intake import source_view_reasons


def test_big_box_does_not_compensate_for_tiny_real_foreground():
    assert automatic_source_support_reasons(dict(foreground_pixels=1000,foreground_width=100,foreground_height=100))
    assert automatic_source_support_reasons(dict(foreground_pixels=10000,foreground_width=500,foreground_height=20))
    assert not automatic_source_support_reasons(dict(foreground_pixels=20000,foreground_width=300,foreground_height=100))


def test_exact_previously_rejected_source_stays_rejected():
    v=dict(visibility_token=4,in_frame_fraction=1,bbox_xyxy=[0,0,300,200],sample_token='sample',sample_data_token='exposure',size_wlh_m=[2,4,1.5])
    e=dict(view=v,instance_token='a'*32,category='vehicle.car',scene='scene-test')
    reasons=source_view_reasons(e,'/tmp',set([('a'*32,'exposure')]))
    assert reasons==['this_exact_source_was_previously_rejected']
