import unittest
from temporal_subsets import plan_temporal_subsets

class AllEligibleOnceTests(unittest.TestCase):
    def plan(self, rows, seed=7, budget=4):
        return plan_temporal_subsets(rows, scene='scene', seed=seed,
            additional_budget=budget, max_gap_us=600000,
            combination_policy='all_eligible_once')

    def test_one_full_combination_even_with_large_random_budget(self):
        rows=[dict(capture_id=str(i), timestamp_us=i*100000,
                   supported_instances=['car_b','human','car_a']) for i in range(3)]
        result=self.plan(rows,budget=100)
        self.assertEqual([r['subsets'] for r in result],[[('car_a','car_b','human')]]*3)
        self.assertEqual(result,self.plan(list(reversed(rows)),seed=999,budget=0))
        self.assertEqual([r['frame_index'] for r in result],[0,1,2])
        self.assertEqual(len({r['segment_id'] for r in result}),1)

    def test_single_object_and_changed_eligible_set(self):
        rows=[dict(capture_id='a',timestamp_us=0,supported_instances=['human','car']),
              dict(capture_id='b',timestamp_us=100000,supported_instances=['human'])]
        a,b=self.plan(rows)
        self.assertEqual(a['subsets'],[('car','human')])
        self.assertEqual(b['subsets'],[('human',)])
        self.assertNotEqual(a['segment_id'],b['segment_id'])

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            plan_temporal_subsets([],scene='s',seed=0,additional_budget=0,
                max_gap_us=100,combination_policy='typo')
