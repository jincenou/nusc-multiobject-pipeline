"""Offline source-review triage experiment. Never writes production decisions.

Labels refer to a reviewed set of source views, not permanent instance quality.
All views of an instance and all scenes of a collection log stay in one fold.
No image, mask, asset, temporal, or placement acceptance is emitted by this tool.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def corpus(root, raw):
    scene_map = {s['name']: s for s in json.loads((raw / 'v1.0-trainval/scene.json').read_text())}
    rows, inputs, identities = [], [], set()
    for path in sorted(root.glob('scenes/*/source_gallery/source_reviews.json')):
        review = json.loads(path.read_text())
        inventory_path = path.parent / 'index.json'
        assert sha(inventory_path) == review['inventory_sha256']
        inventory = json.loads(inventory_path.read_text())
        members = {m['review_id']: m for m in inventory['members']}
        inputs.append(dict(path=str(path), sha256=sha(path), inventory_sha256=sha(inventory_path)))
        for decision in review['decisions']:
            assert decision['decision'] in {'accept_source_pending_mask_dedup_and_binding', 'reject_source'}
            token = decision['instance_token']
            assert token not in identities, 'Repeated physical identity requires grouped deduplication'
            identities.add(token)
            m = members[decision['review_id']]
            assert m['instance_token'] == token and not m['category'].startswith('human.')
            rows.append(dict(scene=review['scene'], log_token=scene_map[review['scene']]['log_token'],
                             instance_token=token, review_id=m['review_id'], category=m['category'],
                             label=int(decision['decision'].startswith('accept_')),
                             reason=decision['reason'], observations=m['observations']))
    return rows, inputs


def view_features(obs):
    assert sha(obs['crop']) == obs['crop_sha256']
    v = obs['selected_view']
    x0, y0, x1, y1 = v['bbox_xyxy']
    width, height = x1-x0, y1-y0
    geom = [np.log1p(width), np.log1p(height), np.log1p(width*height), width/max(height, 1),
            v['in_frame_fraction'], v['visibility_token'], np.log1p(v['distance_m']), *v['size_wlh_m']]
    gray = cv2.imread(obs['crop'], cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(obs['crop'])
    # Native-resolution measurements: enlarging a small crop must not raise its apparent detail.
    dx, dy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float) / gray.size
    image = [gray.mean()/255, gray.std()/255, *list(np.percentile(gray, [5, 25, 50, 75, 95])/255),
             (gray < 20).mean(), (gray > 235).mean(),
             np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()),
             np.log1p(np.sqrt(dx*dx + dy*dy).mean()), float(-(hist[hist > 0]*np.log(hist[hist > 0])).sum())]
    return geom, image


def aggregate(arr):
    arr = np.asarray(arr, dtype=np.float32)
    return np.concatenate([arr.mean(0), arr.min(0), arr.max(0)])


def embeddings(rows, output, repo, weights, batch_size):
    import torch
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    sys.path.insert(0, str(repo))
    from dinov2.hub.backbones import dinov2_vitl14_reg
    model = dinov2_vitl14_reg(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    model.eval().cuda()
    views = [o for r in rows for o in r['observations']]
    cache_key = hashlib.sha256(json.dumps(dict(crops=[o['crop_sha256'] for o in views],
        weights_sha256=sha(weights), transform='RGB_letterbox224_ImageNet_v1'), sort_keys=True).encode()).hexdigest()
    target = output / ('features_' + cache_key + '.npz')
    if target.exists():
        vectors = np.load(target)['features']
        assert vectors.shape == (len(views), 1024)
        seconds = 0
    else:
        vectors, started = [], time.monotonic()
        mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
        with torch.inference_mode():
            for start in range(0, len(views), batch_size):
                batch = []
                for o in views[start:start+batch_size]:
                    im = ImageOps.pad(Image.open(o['crop']).convert('RGB'), (224, 224),
                                      method=Image.Resampling.BICUBIC, color=(124, 116, 104))
                    batch.append(np.asarray(im).transpose(2, 0, 1).copy())
                x = torch.from_numpy(np.stack(batch)).cuda().float()/255
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = model((x-mean)/std)
                vectors.append(z.float().cpu().numpy())
                if start % (batch_size*10) == 0:
                    print('embedding', start, '/', len(views), flush=True)
        torch.cuda.synchronize()
        seconds = time.monotonic()-started
        vectors = np.concatenate(vectors)
        np.savez_compressed(target, features=vectors)
    pooled, at = [], 0
    for row in rows:
        z = vectors[at:at+len(row['observations'])]
        pooled.append(np.concatenate([z.mean(0), z.max(0)])); at += len(z)
    return np.asarray(pooled), dict(path=str(target), sha256=sha(target), views=len(views),
        inference_seconds=seconds, weights=str(weights), weights_sha256=sha(weights),
        repo=str(repo), input_size=224, frozen=True, language_model=False)


def metrics(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
    result = dict(n=len(y), positives=int(y.sum()), roc_auc=float(roc_auc_score(y, p)),
        average_precision=float(average_precision_score(y, p)),
        balanced_accuracy_05=float(balanced_accuracy_score(y, p >= .5)))
    # Fixed, predeclared score bands. These are not calibrated probabilities or deployment thresholds.
    result['score_bands_not_calibrated'] = []
    for low, high in [(0.05, .95), (.1, .9), (.2, .8)]:
        accept, reject = p >= high, p <= low
        result['score_bands_not_calibrated'].append(dict(low=low, high=high,
            proposed_accept=int(accept.sum()), bad_in_proposed_accept=int(((y==0)&accept).sum()),
            proposed_reject=int(reject.sum()), good_in_proposed_reject=int(((y==1)&reject).sum()),
            remaining_manual=int((~(accept|reject)).sum())))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--raw', type=Path, default=Path('/mnt/public_data/nuScenes'))
    p.add_argument('--dino-repo', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--batch-size', type=int, default=32)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(a.output).free > 5.25*2**30
    rows, inputs = corpus(a.root, a.raw)
    if (a.output/'dataset.json').exists():
        assert json.loads((a.output/'dataset.json').read_text()) == dict(rows=rows, inputs=inputs)
    else:
        write(a.output/'dataset.json', dict(rows=rows, inputs=inputs))
    views = [o for r in rows for o in r['observations']]
    with ThreadPoolExecutor(max_workers=8) as pool:
        features = list(pool.map(view_features, views))
    categories = sorted({r['category'] for r in rows})
    meta, full, at = [], [], 0
    for r in rows:
        feats = features[at:at+len(r['observations'])]; at += len(feats)
        cat = [int(r['category']==c) for c in categories]
        m = np.r_[aggregate([f[0] for f in feats]), cat]
        meta.append(m); full.append(np.r_[m, aggregate([f[1] for f in feats])])
    variants = dict(metadata_only=np.asarray(meta), metadata_and_pixels=np.asarray(full))
    embed_receipt = None
    if a.dino_repo:
        assert a.weights
        z, embed_receipt = embeddings(rows, a.output, a.dino_repo, a.weights, a.batch_size)
        variants['metadata_pixels_dinov2'] = np.c_[full, z]
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    y = np.array([r['label'] for r in rows]); groups = np.array([r['log_token'] for r in rows])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261130).split(meta, y, groups))
    assignments = np.full(len(rows), -1); fold_info = []
    for k, (train, test) in enumerate(folds):
        assert not set(groups[train]) & set(groups[test])
        assignments[test] = k
        fold_info.append(dict(fold=k, train_instances=len(train), test_instances=len(test),
            train_logs=sorted(set(groups[train])), test_logs=sorted(set(groups[test]))))
    report = dict(mode='offline_research_only_no_production_decisions', instances=len(rows),
        scenes=len({r['scene'] for r in rows}), collection_logs=len(set(groups)), positives=int(y.sum()),
        views=len(views), dataset_sha256=sha(a.output/'dataset.json'), script_sha256=sha(__file__),
        split='five folds grouped by nuScenes log; no physical instance or log crosses folds',
        folds=fold_info, feature_extraction=embed_receipt, models={},
        limitations=['Historical Codex source-view-set labels, not independent user ground truth.',
            'No human, mask, final asset geometry, temporal or insertion validation in this experiment.',
            'Already rule-filtered candidates only; cannot estimate objects missed before candidate selection.',
            'Historical accepted barriers remain accepted; new policy must be applied separately.',
            'Scores are uncalibrated. Bands are exploratory and must not approve or reject production objects.',
            'Positive/negative instance decisions do not label every alternate view separately.',
            'Saving review-item count is not an estimate of billed Codex token savings.'])
    predictions = []
    for name, x in variants.items():
        pred = np.zeros(len(y))
        for train, test in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000, random_state=20261130))
            model.fit(x[train], y[train]); pred[test] = model.predict_proba(x[test])[:, 1]
        result = metrics(y, pred)
        result['by_category'] = {}
        for cat in categories:
            ix = np.array([r['category']==cat for r in rows])
            if len(set(y[ix])) > 1:
                result['by_category'][cat] = metrics(y[ix], pred[ix])
        result['model'] = 'StandardScaler trained within fold + LogisticRegression(C=0.01), fixed before scoring'
        report['models'][name] = result
        for i, r in enumerate(rows):
            predictions.append(dict(model=name, scene=r['scene'], instance_token=r['instance_token'],
                review_id=r['review_id'], category=r['category'], label=int(y[i]), fold=int(assignments[i]),
                held_out_log_score=float(pred[i])))
        print(name, json.dumps({k:v for k,v in result.items() if k not in ['by_category','model']}), flush=True)
    write(a.output/'report.json', report); write(a.output/'predictions.json', predictions)
    print('saved', a.output/'report.json', flush=True)


if __name__ == '__main__':
    main()
