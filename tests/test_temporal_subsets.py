import unittest

from temporal_subsets import plan_temporal_subsets


class TemporalSubsetsTests(unittest.TestCase):
    def plan(self, rows):
        return plan_temporal_subsets(rows, scene='s', seed=42,
                                    additional_budget=4, max_gap_us=200000)

    def test_occlusion_does_not_randomize_members_and_order_is_reproducible(self):
        rows = [dict(capture_id=str(i), timestamp_us=i*100000,
                     supported_instances=['car','human','cone','bus'],
                     visible_instances=[] if i == 1 else ['car','human']) for i in range(4)]
        result = self.plan(rows)
        self.assertEqual(result, self.plan(list(reversed(rows))))
        self.assertEqual([r['frame_index'] for r in result], [0,1,2,3])
        self.assertTrue(all(r['combinations'] == result[0]['combinations'] for r in result))
        self.assertEqual(len(result[0]['subsets']), 8)

    def test_unsupported_motion_and_missing_time_start_new_segments(self):
        rows = [dict(capture_id=str(i), timestamp_us=t, supported_instances=members)
                for i,t,members in [(0,0,['car','human']), (1,100000,['car']),
                                    (2,200000,['car']), (3,900000,['car'])]]
        result = self.plan(rows)
        self.assertEqual(result[1]['segment_id'], result[2]['segment_id'])
        self.assertNotEqual(result[0]['segment_id'], result[1]['segment_id'])
        self.assertNotEqual(result[2]['segment_id'], result[3]['segment_id'])
        self.assertEqual(result[1]['subsets'], [('car',)])

    def test_duplicate_capture_rejected(self):
        row = dict(capture_id='a', timestamp_us=0, supported_instances=['car'])
        with self.assertRaises(ValueError):
            self.plan([row,row])

    def test_all_eligible_natural_entry_exit_keeps_one_clip(self):
        memberships = [['car', 'cone'], ['car'], ['bus', 'car'], ['car', 'cone']]
        rows = [dict(capture_id=str(i), timestamp_us=i*100000, supported_instances=m)
                for i, m in enumerate(memberships)]
        result = plan_temporal_subsets(rows, scene='s', seed=42, additional_budget=100,
                                       max_gap_us=200000, combination_policy='all_eligible_once')
        self.assertEqual(len({r['segment_id'] for r in result}), 1)
        self.assertEqual([r['frame_index'] for r in result], [0, 1, 2, 3])
        self.assertEqual([r['subsets'] for r in result], [[tuple(sorted(m))] for m in memberships])
        self.assertEqual(len({r['combinations'][0]['temporal_variant_id'] for r in result}), 1)
        rows[-1]['timestamp_us'] = 900000
        result = plan_temporal_subsets(rows, scene='s', seed=42, additional_budget=0,
                                       max_gap_us=200000, combination_policy='all_eligible_once')
        self.assertNotEqual(result[2]['segment_id'], result[3]['segment_id'])
        self.assertEqual(result[3]['frame_index'], 0)
