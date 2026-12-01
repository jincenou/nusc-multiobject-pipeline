import unittest
from tools.one_group_per_capture import select


def record(name, members, time=1, scene='s', reverse=False):
    exposures=[['A','a',time],['B','b',time+1]]
    if reverse: exposures.reverse()
    return (name,name,{'scene':scene,'recipe':{'exposures':exposures,
        'members':{m:{} for m in members}}},'valid')

class OneCaptureTests(unittest.TestCase):
    def test_reuse_full_combination_drop_subsets(self):
        full=record('full',['a','b','c'])
        kept,drop=select([record('a',['a']),record('ab',['a','b']),full])
        self.assertEqual(kept,[full]);self.assertEqual(len(drop),2)

    def test_keep_different_times_and_scenes(self):
        rows=[record('a',['a']),record('b',['a'],time=2),record('c',['a'],scene='t')]
        self.assertEqual(len(select(rows)[0]),3)

    def test_no_union_search_and_order_independent(self):
        rows=[record('b',['a','b']),record('a',['b','c'],reverse=True)]
        self.assertEqual(select(rows),select(list(reversed(rows))))
        self.assertEqual(select(rows)[0],[rows[1]])

    def test_single_object_kept(self):
        a=record('a',['human']);self.assertEqual(select([a]),([a],[]))
