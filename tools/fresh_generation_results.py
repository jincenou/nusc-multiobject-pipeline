"""Accept terminal mixed fresh batches while retaining each failed object."""
from pathlib import Path
from tools.source_screening_state import sha


PARTIAL_READY='generated_with_holds_pending_geometry_and_insertion_review'


def final_failed_rows(state):
    """An in-flight legacy OOM result can still change during its old retry loop."""
    rows=state.get('assets',[])
    single_attempt=(state.get('maximum_attempts_per_stage')==1
                    and state.get('failed_stage_resume_allowed') is False)
    terminal=(state.get('status') in ['generated_pending_curation','incomplete']
              and state.get('counts')==dict(queries=len(rows),generated=sum(r.get('status')=='generated' for r in rows))
              and all(r.get('status') in ['generated','failed'] for r in rows))
    if not single_attempt and not terminal:return []
    return [r for r in rows if r.get('status')=='failed'
            and any(v.get('status')=='failed' for v in r.get('stages',{}).values())]


def terminal_results(state,expected_ids):
    rows=state.get('assets',[])
    if state.get('status') not in ['generated_pending_curation','incomplete']:
        raise ValueError('Generation has not reached a terminal result')
    ids=[r['obj_id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected_ids):
        raise ValueError('Terminal results do not cover the frozen generation input')
    generated=[];held=[]
    for row in rows:
        if row.get('status')=='generated':
            if not Path(row['raw_path']).is_file() or sha(row['raw_path'])!=row['raw_sha256']:
                raise ValueError('Generated payload is missing or changed')
            generated.append(row['obj_id'])
        elif row.get('status')=='failed' and any(r.get('status')=='failed' for r in row.get('stages',{}).values()):
            held.append(dict(obj_id=row['obj_id'],item_index=row['item_index'],instance_token=row['source']['instance_token'],
                stages=row['stages'],state='failed_no_automatic_retry'))
        else:raise ValueError('Pending or unaccounted object in terminal generation result')
    if state.get('counts')!=dict(queries=len(rows),generated=len(generated)):
        raise ValueError('Terminal generation counts do not match object results')
    return dict(generated_obj_ids=generated,held=held,total=len(rows),generated=len(generated),failed=len(held))


def previews_allowed(stage,fresh):
    return stage=='generated_pending_geometry_and_insertion_review' or (fresh and stage==PARTIAL_READY)
