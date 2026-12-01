"""Multi-endpoint Qwen screening with stage-specific evidence and resumable cache.

python -m tools.qwen_source_screening --jobs jobs.json --output review \
  --base-urls http://127.0.0.1:18822/v1 http://127.0.0.1:18823/v1 \
  --model-revision <deployment-fingerprint>

Only visual observations go to Qwen. Identity, size, exclusions, time budgets,
native ownership and generation readiness are decided outside the model.
"""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import time

from tools.source_screening_state import read, write, sha, digest, reserve
from tools.raw_source_candidate_policy import size_rejection, reviewed_rejection, feedback

COMMON = '''Assess only the specified physical target using observed pixels. An enlarged crop adds no detail. Ordinary front, rear or side views are allowed; do not require unseen surfaces. Moderate night noise, rain, minor edges or missing lights alone are not a failure if the main shape and appearance are usable. Never certify identity tokens, metric geometry, final generated appearance, motion or removability from an image. For every field use yes, no or uncertain. Return only the required JSON. Describe concrete evidence briefly.'''
PROMPTS = {
    'raw_source': COMMON + ''' Images: marked full scene then native crop of ONE target. Is there enough actual visible structure and appearance to construct a matching asset? Inspect the whole intended object, not the occluding foreground car. For a truck/trailer, a readable cargo logo alone is insufficient if the cab/chassis/main body is hidden or its total shape is unconstrained. Describe visible body parts and which major parts are hidden. A bounding box is only an upper bound on useful object pixels. usable_detail includes sharpness, exposure and effective foreground size. main_shape_supported allows a normal one-sided view but not an isolated fragment. occlusion_acceptable allows minor occlusion, not loss of most useful structure.''',
    'mask': COMMON + ''' Images: original crop and actual masked white input (optionally an alpha overlay). Compare them directly, paying attention to the bottom edge, cutouts connected to the exterior, disconnected fragments, human pieces and neighboring objects. Do not treat an invented notch as a genuine opening just because it reaches the bottom. True barrier base openings visible in the ORIGINAL are allowed. observed_structure_retained asks whether the mask preserves the originally visible main silhouette; do not demand hidden pixels behind a real occluder. clean_target_only asks whether substantial foreign foreground remains. Ignore tiny edge defects.''',
    'human_input': COMMON + ''' This is the ACTUAL model input, not a source crop substitute. In the supplied contact sheet each row is a time: left original, middle actual white input, right pose overlay. Inspect the middle images: one consistent person, no extra head/torso, major body parts preserved, backpack/bag preserved. Incomplete large handled carts/strollers/bicycles/signs are unacceptable. Normal complete bags and mild hand/foot blur are allowed. These snapshots cannot certify full motion. Do not claim full motion is verified.''',
}
FIELDS = {
    'raw_source': ['target_identifiable', 'usable_detail', 'main_shape_supported', 'occlusion_acceptable'],
    'mask': ['observed_structure_retained', 'clean_target_only', 'mask_correspondence_clear'],
    'human_input': ['one_consistent_person', 'major_body_preserved', 'accessories_preserved', 'handled_objects_complete'],
}
POLICY = Path(__file__).resolve().parents[1]/'policies/qwen_source_screening_policy.json'


def schema(stage):
    props = {k: {'type': 'string', 'enum': ['yes', 'no', 'uncertain']} for k in FIELDS[stage]}
    props['evidence'] = {'type': 'string'}
    return dict(type='object', additionalProperties=False, properties=props, required=list(props))


def visual_decision(stage, response):
    from jsonschema import validate
    validate(response, schema(stage))
    if not response['evidence'].strip():
        return 'review', ['empty_evidence']
    failures = [k for k in FIELDS[stage] if response[k] == 'no']
    unknown = [k for k in FIELDS[stage] if response[k] == 'uncertain']
    return ('reject', failures) if failures else ('review', unknown) if unknown else ('accept', [])


def exact_source_override(job):
    if job['stage'] != 'raw_source':
        return None
    view = job['view']
    reason = reviewed_rejection(job['scene'], job['instance_token'], view['sample_token'], view['sample_data_token'])
    if reason:
        return dict(decision='reject', reasons=[reason], authority='recorded_source_exclusion')
    for row in feedback()['decisions']:
        # A positive applies to this observed source only, not another time/mask.
        if (row['decision'] == 'accept_source_candidate' and row.get('author') == 'user'
                and row['scene'] == job['scene'] and row['instance_token'] == job['instance_token']
                and view['sample_data_token'] in row.get('source_sample_data_tokens', [])
                and sha(view['source']) == row.get('source_sha256')):
            return dict(decision='accept', reasons=['user_accepted_exact_source'], authority='user',
                        annotation_id=row.get('annotation_id'))
    return None


def hard_decision(job):
    # These hold even if a user-approved source or model output says "accept".
    if job.get('scene_excluded'):
        return dict(decision='reject', reasons=['scene_excluded_by_this_task_contract'])
    if job.get('identity_verified') is not True:
        return dict(decision='review', reasons=['official_identity_not_verified'])
    if job['stage'] == 'raw_source':
        v = job['view']
        if sha(v['source']) != job['source_sha256']:
            return dict(decision='review', reasons=['source_changed_rebuild_packet'])
        if job['category'].startswith('human.'):
            return dict(decision='review', reasons=['human_requires_specialized_actual_input_and_motion_intake'])
        reason = size_rejection(job['category'], v['bbox_xyxy'])
        if reason:
            return dict(decision='reject', reasons=[reason])
        return exact_source_override(job)
    if job['stage'] == 'mask':
        from tools.source_screening_state import valid_segment
        if not valid_segment(job['view']):
            return dict(decision='review', reasons=['mask_pixels_or_mapping_invalid'])
        if job.get('deterministic_mask_holds'):
            return dict(decision='review', reasons=job['deterministic_mask_holds'])
    return None


def cache_key(job, model, revision):
    stage = job['stage']
    return digest(dict(stage=stage, scene=job.get('scene'), instance=job.get('instance_token'),
                       view=job.get('view'), metadata=job.get('metadata'),
                       images=[sha(p) for p in job['images']],
                       prompt=PROMPTS[stage], schema=schema(stage), model=model, revision=revision,
                       inference={'temperature': 0, 'seed': 42, 'max_tokens': 600}))


def image_url(path):
    mime = 'image/png' if Path(path).suffix.lower() == '.png' else 'image/jpeg'
    return 'data:' + mime + ';base64,' + base64.b64encode(Path(path).read_bytes()).decode()


async def run_jobs(jobs, output, base_urls, model, revision, per_endpoint=2, diagnostic=False, cache_root=None):
    """One worker pool per replica; errors are held, never cached as acceptance.

    Workers pull from a queue (bounded live requests even for a large job file).
    Endpoint identity does not affect the cache: all endpoints must serve the
    same deployment revision. Process lock prevents duplicate concurrent work.
    """
    from openai import AsyncOpenAI
    import fcntl
    output = Path(output)
    cache_root = Path(cache_root) if cache_root else output/'cache'
    reserve(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'.review.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    clients, results = [], []
    start = time.monotonic()
    admission_policy = read(POLICY)
    queue = asyncio.Queue()
    try:
        for url in base_urls:
            client = AsyncOpenAI(base_url=url, api_key='local-only', timeout=120, max_retries=1)
            clients.append(client)
            if model not in [m.id for m in (await client.models.list()).data]:
                raise ValueError('Unexpected model at ' + url)
        # Resolve duplicates up front. Clip references stay in jobs.json, while
        # the visual evidence of the same instance/exposure is requested once.
        unique, aliases = {}, {}
        for job in jobs:
            try:
                key = cache_key(job, model, revision)
            except (OSError, KeyError, ValueError) as error:
                results.append(dict(job_id=job['job_id'],job_ids=[job['job_id']],stage=job.get('stage'),
                    decision='review',reasons=['invalid_or_missing_review_input'],error=str(error),
                    image_sha256=[],model_called=False,cache_hit=False,authority='error_hold'))
                continue
            aliases.setdefault(key, []).append(job['job_id'])
            unique.setdefault(key, job)
        for key, job in unique.items():
            queue.put_nowait((key, job))

        async def worker(client, url):
            while True:
                try:
                    key, job = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                started = time.monotonic()
                record = dict(job_ids=aliases[key], job_id=job['job_id'], cache_key=key,
                              scene=job.get('scene'), instance_token=job.get('instance_token'),
                              stage=job['stage'], endpoint=url, model_revision=revision,
                              image_sha256=[sha(p) for p in job['images']])
                cache = cache_root/key[:2]/(key+'.json')
                key_lock = None
                try:
                    forced = hard_decision(job)
                    if forced and not diagnostic:
                        record.update(forced)
                        record.update(authority=forced.get('authority', 'deterministic_gate'),
                                      model_called=False, cache_hit=False)
                    else:
                        reserve(cache)
                        cache.parent.mkdir(parents=True,exist_ok=True)
                        key_lock=cache.with_suffix('.lock').open('a')
                        # Coordinate shared cache writers across distinct batch
                        # controllers without blocking this asyncio event loop.
                        while True:
                            try:
                                fcntl.flock(key_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                                break
                            except BlockingIOError:
                                await asyncio.sleep(.2)
                        if cache.is_file():
                            cached = read(cache)
                            value = cached['response']
                            if cached['cache_key'] != key:
                                raise ValueError('Invalid cache identity')
                            record['cache_hit'] = True
                        else:
                            content = [dict(type='text', text=json.dumps(job.get('metadata', {}), ensure_ascii=False))]
                            content += [dict(type='image_url', image_url={'url': image_url(p)}) for p in job['images']]
                            record['model_called'] = True
                            reply = await client.chat.completions.create(model=model, temperature=0, seed=42, max_tokens=600,
                                messages=[dict(role='system', content=PROMPTS[job['stage']]), dict(role='user', content=content)],
                                response_format={'type': 'json_schema', 'json_schema': dict(name=job['stage'], strict=True, schema=schema(job['stage']))})
                            if reply.choices[0].finish_reason != 'stop':
                                raise ValueError('Truncated or incomplete structured output')
                            value = json.loads(reply.choices[0].message.content)
                            visual_decision(job['stage'], value)
                            write(cache, dict(cache_key=key, response=value, model=model, revision=revision))
                            record['cache_hit'] = False
                        decision, reasons = visual_decision(job['stage'], value)
                        record.update(response=value, decision=decision, reasons=reasons,
                                      authority='qwen_visual_only', model_called=not record['cache_hit'])
                        record['model_only_decision'] = decision
                        if decision == 'accept' and not admission_policy['autonomous_acceptance_validated']:
                            record.update(decision='review', reasons=['model_recommends_accept_explicit_admission_pending'])
                        if job['stage'] == 'human_input' and decision == 'accept':
                            record.update(decision='review', reasons=['specialized_human_temporal_admission_required'])
                        if forced:
                            record['model_only_decision'] = decision
                            record.update(forced)
                except Exception as error:
                    record.update(decision='review', reasons=['review_error'], error=str(error),
                                  authority='error_hold', model_called=record.get('model_called', False))
                finally:
                    if key_lock is not None:key_lock.close()
                record['elapsed_s'] = time.monotonic()-started
                results.append(record)
                write(output/'results'/(key+'.json'), record)
                print(job['job_id'], record['decision'], 'cached' if record.get('cache_hit') else '', flush=True)
                queue.task_done()

        await asyncio.gather(*(worker(client, url) for client, url in zip(clients, base_urls)
                               for _ in range(per_endpoint)))
        report = dict(schema_version=1, jobs=len(jobs), unique_reviews=len(results),
                      requests=sum(r.get('model_called', False) for r in results),
                      cache_hits=sum(r.get('cache_hit', False) for r in results),
                      wall_s=time.monotonic()-start, model=model, model_revision=revision,
                      diagnostic=diagnostic, production_enabled=False,
                      admission_policy_sha256=sha(POLICY),
                      counts={v:sum(r['decision']==v for r in results) for v in ['accept','reject','review']},
                      results=results)
        write(output/'review.json', report)
        return report
    finally:
        for client in clients:
            await client.close()
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    endpoints=p.add_mutually_exclusive_group(required=True)
    endpoints.add_argument('--base-urls', nargs='+')
    endpoints.add_argument('--pool',type=Path,help='Read endpoints and model revision from managed replica pool')
    p.add_argument('--model', default='Qwen/Qwen3-VL-8B-Instruct')
    p.add_argument('--model-revision')
    p.add_argument('--cache',type=Path,help='Persistent shared review cache across batches')
    p.add_argument('--per-endpoint', type=int, default=2)
    p.add_argument('--diagnostic', action='store_true', help='Also call model on already decided examples; never changes hard decisions')
    a = p.parse_args()
    if a.pool:
        endpoint_info=read(a.pool/'endpoints.json')
        revision=read(a.pool/'model_revision.json')['revision']
        if any(r['model_revision']!=revision for r in endpoint_info['servers']):
            p.error('Replica model revisions differ')
        a.base_urls=endpoint_info['base_urls'];a.model_revision=revision
    if not a.base_urls or not a.model_revision:
        p.error('Live endpoints and an explicit deployment revision are required')
    if a.per_endpoint < 1 or a.per_endpoint > 8:
        p.error('Use 1..8 concurrent requests per endpoint')
    report = asyncio.run(run_jobs(read(a.jobs), a.output, a.base_urls, a.model, a.model_revision,
                                 a.per_endpoint, a.diagnostic,a.cache))
    print(json.dumps({k:v for k,v in report.items() if k!='results'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
