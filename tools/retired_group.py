"""Recognize deliberately retired redundant outputs without accepting missing files."""
import hashlib
import json
from pathlib import Path


def retirement(audit):
    audit = Path(audit)
    marker = audit.parent / 'retired_output.json'
    if not marker.exists():
        return None
    value = json.loads(marker.read_text())
    if (value.get('schema') != 1
            or value.get('reason') != 'redundant_combination_same_capture'
            or value.get('audit_sha256') != hashlib.sha256(audit.read_bytes()).hexdigest()
            or not value.get('retained_audit_sha256')
            or not value.get('published_dataset')):
        raise ValueError('Invalid or changed retirement evidence: ' + str(audit))
    return value
