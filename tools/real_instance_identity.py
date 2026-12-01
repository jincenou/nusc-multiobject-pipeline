"""Confirmed physical identities, while retaining official annotation bindings."""
import hashlib
import json
from pathlib import Path
import re

POLICY_PATH = Path(__file__).resolve().parents[1] / 'policies/raw_instance_identity_aliases.json'


def identity_aliases():
    if not POLICY_PATH.exists():
        return {}
    policy = json.loads(POLICY_PATH.read_text())
    if policy['schema_version'] != 1:
        raise ValueError('Unsupported physical identity policy')
    if hashlib.sha256(Path(policy['evidence']).read_bytes()).hexdigest() != policy['evidence_sha256']:
        raise ValueError('Physical identity evidence changed')
    aliases = {}
    for group in policy['groups']:
        canonical, members = group['canonical_instance_token'], group['instance_tokens']
        if group['status'] != 'confirmed_same_physical_instance' or canonical not in members:
            raise ValueError('Unconfirmed physical identity alias')
        for token in members:
            if not re.fullmatch('[0-9a-f]{32}', token) or token in aliases:
                raise ValueError('Invalid or overlapping physical identity groups')
            aliases[token] = canonical
    return aliases


def canonical_instance(token, aliases=None):
    aliases = identity_aliases() if aliases is None else aliases
    return aliases.get(token, token)


def related_instances(token, aliases):
    canonical = canonical_instance(token, aliases)
    return sorted({token, canonical} | {t for t, c in aliases.items() if c == canonical})
