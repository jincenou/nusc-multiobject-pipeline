"""Remove reviewed packets from the live work queue without rerunning the GPU."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read, write, sha


def refresh(folder):
    summary = read(folder/'summary.json')
    ranked = folder/'ranked_packets.json'
    assert sha(ranked) == summary['output_hashes']['ranked_packets.json']
    reviews = folder.parent/'cohort01/temporal_review/member_reviews.json'
    done = {(r['scene'], r['review_id']) for r in read(reviews)['reviews']}
    rows = read(ranked)
    pending = [r for r in rows if (r['scene'], r['review_id']) not in done]
    result = dict(updated=time.time(),ranking=dict(path=str(ranked),sha256=sha(ranked)),
        reviewed=dict(path=str(reviews),sha256=sha(reviews)),original_packets=len(rows),
        newly_reviewed=len(rows)-len(pending),pending=len(pending),rows=pending,
        gpu_rerun_required=False,automatic_generation_approval=False)
    write(folder/'pending_queue.json',result)
    print(json.dumps({k:result[k] for k in ['original_packets','newly_reviewed','pending','gpu_rerun_required']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True)
    refresh(parser.parse_args().folder.resolve())
