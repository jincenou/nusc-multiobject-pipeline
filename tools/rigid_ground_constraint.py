"""Bound a rigid registration's nominal bottom using audited local LiDAR evidence."""
import hashlib
import json
import math
from pathlib import Path


def stable_near_native_support(row, points_path):
    """Additional evidence for a borderline ratio; never authorize a large ground move."""
    import numpy as np
    from scipy.spatial import Delaunay, QhullError
    if (row.get('status') != 'local_plane_diagnostic'
            or not .75 <= row['inlier_fraction'] < .8
            or row['plane_inliers'] < 1000
            or row['median_inlier_residual_m'] > .01
            or abs(row['native_box_bottom_above_plane_m']) > .03
            or abs(row['nominal_asset_bottom_above_plane_m']) > .03):
        return None
    if not points_path.is_file():
        return None
    with np.load(points_path, allow_pickle=False) as data:
        points = data['local_points'][data['inliers']]
        plane = data['plane']
    if (len(points) != row['plane_inliers'] or not np.isfinite(points).all()
            or not np.allclose(plane, row['plane_z_from_xy'], atol=1e-10)):
        return None
    query = np.asarray(row['nominal_asset_bottom_local'][:2])
    try:
        if Delaunay(points[:, :2]).find_simplex(query) < 0:
            return None
    except QhullError:
        return None
    rng = np.random.default_rng(0)
    heights = []
    for _ in range(100):
        sample = points[rng.choice(len(points), len(points)//2, replace=False)]
        coefficients = np.linalg.lstsq(np.c_[sample[:, :2], np.ones(len(sample))], sample[:, 2], rcond=None)[0]
        heights.append(float(np.r_[query, 1.] @ coefficients))
    spread = float(np.ptp(heights))
    if spread > .01:
        return None
    return dict(mode='stable_near_native_borderline_ratio', points_path=str(points_path.resolve()),
        points_sha256=hashlib.sha256(points_path.read_bytes()).hexdigest(),
        resampled_height_range_m=spread, resamples=100, seed=0,
        original_inlier_fraction=row['inlier_fraction'], original_inlier_count=len(points),
        limitation='Stability is not a semantic road label; final insertion must still be checked.')


def load_ground_constraint(report, plan_path, tolerance=.03, allow_stable_near_native=False):
    report, plan_path = Path(report), Path(plan_path)
    plan = json.loads(plan_path.read_text())
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    rows = [r for r in json.loads(report.read_text())['results']
            if r['plan_sha256'] == digest and r['instance_token'] == plan['instance_token']]
    if len(rows) != 1:
        raise ValueError('Ground evidence must match exactly one current plan and instance')
    row = rows[0]
    support = None
    if (row['status'] != 'local_plane_diagnostic' or row['plane_inliers'] < 100
            or row['inlier_fraction'] < .8 or row['median_inlier_residual_m'] > .025):
        if allow_stable_near_native:
            support = stable_near_native_support(row, report.parent / (plan_path.parent.name + '_points.npz'))
        if support is None:
            raise ValueError('Insufficient local surface evidence for ground constraint')
    plane = row['plane_z_from_xy']
    if (len(plane) != 3 or not all(math.isfinite(v) for v in plane)
            or math.hypot(*plane[:2]) > .25 or not 0 < tolerance <= .1):
        raise ValueError('Invalid ground plane or tolerance')
    return dict(plane_z_from_xy=plane, tolerance_m=tolerance, supplemental_support=support,
                evidence_path=str(report.resolve()), evidence_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                plan_sha256=digest, instance_token=plan['instance_token'],
                limitation=row['limitation'])


def bottom_and_z_interval(values, base_bottom, constraint):
    """Return signed bottom/plane gap and feasible z translations for fixed xy/yaw/scale."""
    tx, ty, tz, yaw, log_scale = map(float, values)
    bx, by, bz = map(float, base_bottom)
    scale, c, s = math.exp(log_scale), math.cos(yaw), math.sin(yaw)
    x, y = scale * (c*bx - s*by) + tx, scale * (s*bx + c*by) + ty
    a, b, d = constraint['plane_z_from_xy']
    target_z = a*x + b*y + d - scale*bz
    tolerance = constraint['tolerance_m']
    return tz-target_z, (target_z-tolerance, target_z+tolerance)


def project_ground_z(values, base_bottom, constraint, lower_z, upper_z):
    _, (lo, hi) = bottom_and_z_interval(values, base_bottom, constraint)
    lo, hi = max(lo, float(lower_z)), min(hi, float(upper_z))
    if lo > hi:
        raise ValueError('Ground constraint conflicts with bounded registration; requires review')
    return min(max(float(values[2]), lo), hi)


def evidence_z_bound(base_bottom, constraint, maximum=.35, scale_range=(1/1.10, 1.10)):
    """Bound a measured box/road offset without relaxing the ground tolerance.

    This only proposes a fit; source geometry and final-image review still apply.
    """
    if not .15 <= maximum <= .35:
        raise ValueError('Ground-informed z limit must remain within 0.15 to 0.35 m')
    required = .15
    for scale in (*scale_range, 1.):
        _, interval = bottom_and_z_interval([0., 0., 0., 0., math.log(scale)], base_bottom, constraint)
        required = max(required, *(abs(value) for value in interval))
    return min(maximum, required)


def registration_ground_args(report, plan_path, maximum=None, allow_stable=False, allow_native_fallback=False):
    """Never turn a corrupt/mismatched report into a native-pose fallback."""
    try:
        constraint = load_ground_constraint(report, plan_path, allow_stable_near_native=allow_stable)
    except ValueError as error:
        if allow_native_fallback and str(error) == 'Insufficient local surface evidence for ground constraint':
            return ['--native-pose-only']
        raise
    args = ['--ground-report', str(report)]
    if allow_stable:
        args.append('--allow-stable-near-native-ground')
    if maximum:
        plan = json.loads(Path(plan_path).read_text())
        bottom = [row[3] for row in plan['initial_box_from_asset'][:3]]
        bound = evidence_z_bound(bottom, constraint, maximum)
        args += ['--translation-bounds', '.30', '.40', str(bound)]
    return args
