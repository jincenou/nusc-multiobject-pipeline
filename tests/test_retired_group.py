import hashlib
import json
from tools.retired_group import retirement
import pytest


def test_retirement_is_explicit_and_bound_to_unchanged_audit(tmp_path):
    audit = tmp_path / 'audit.json'
    audit.write_text('{}')
    assert retirement(audit) is None
    marker = dict(schema=1, reason='redundant_combination_same_capture',
                  audit_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
                  retained_audit_sha256='a' * 64, published_dataset='/published')
    (tmp_path / 'retired_output.json').write_text(json.dumps(marker))
    assert retirement(audit) == marker
    audit.write_text('{"changed": true}')
    with pytest.raises(ValueError, match='changed retirement'):
        retirement(audit)


def test_unrecognized_reason_is_not_silently_skipped(tmp_path):
    audit = tmp_path / 'audit.json'
    audit.write_text('{}')
    (tmp_path / 'retired_output.json').write_text(json.dumps(dict(schema=1,
        reason='missing_files', audit_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
        retained_audit_sha256='a'*64, published_dataset='/published')))
    with pytest.raises(ValueError):
        retirement(audit)
