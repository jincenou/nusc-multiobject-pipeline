"""Explicit user scene exclusions shared by preparation and publication."""
import json
from pathlib import Path

POLICY = Path(__file__).resolve().parents[1] / 'policies/scene_exclusions.json'


def excluded_scenes():
    if not POLICY.exists():
        return {}
    data = json.loads(POLICY.read_text())
    return {row['scene']: row['reason'] for row in data['scene_exclusions']}
