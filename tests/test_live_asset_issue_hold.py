import unittest
from unittest.mock import patch
from tools.capture_execution_membership import validate_current_asset_holds


class LiveIssueHoldTests(unittest.TestCase):
    def test_later_hold_blocks_already_frozen_asset(self):
        spec={'assets':[{'instance_token':'held','package':'/tmp/batch/package/asset.json'}]}
        with patch('tools.freeze_reviewed_supplement.batch_deferrals',return_value={'held':{'state':'hold'}}):
            with self.assertRaisesRegex(ValueError,'current explicit issue hold'):
                validate_current_asset_holds(spec)

    def test_unrelated_issue_does_not_block_batch(self):
        spec={'assets':[{'instance_token':'usable','package':'/tmp/batch/package/asset.json'}]}
        with patch('tools.freeze_reviewed_supplement.batch_deferrals',return_value={'another':{'state':'hold'}}):
            validate_current_asset_holds(spec)


if __name__=='__main__':unittest.main()
