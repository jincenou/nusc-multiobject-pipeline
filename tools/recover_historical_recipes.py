"""Recover hash-verified historical JSON recipes without restoring deleted RGB."""
import gzip,hashlib,json,tarfile,time,os
from pathlib import Path,PurePosixPath
ROOT=Path('/mnt/ojc/workplace2/splatad_pair')
ARCHIVE=ROOT/'experiments/final_cleanup_20261103'
OUT=ROOT/'experiments/full_frame_20261124/historical_recipes_v1'

def selected(name):
 p=PurePosixPath(name)
 if p.suffix not in {'.json','.jsonl'}:return False
 if '/data_generation/production_20261102_v1/' in name:
  return '/control/' in name or '/jobs/' in name or '/scenes/' in name and (p.name in {'plan.json','capture_plan.json','admission.json','recipe.json','audit.json'} or p.name=='manifest.json' and '/motion/' not in name)
 return name.startswith('dataset/versions/') and '/metadata/' in name

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 with gzip.open(ARCHIVE/'archived_files.jsonl.gz','rt') as f:all_index={d['path']:d for line in f if (d:=json.loads(line))}
 index={name:d for name,d in all_index.items() if selected(name)}
 needed_hashes={d['sha256'] for d in index.values()};content_paths={};deferred=[]
 status=dict(state='extracting_metadata_only',selected_members=len(index),selected_bytes=sum(v['size'] for v in index.values()),completed=0,bytes=0,started=time.time(),historical_quality_not_transferred=True)
 def report():
  status['updated']=time.time();(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n')
 report();last=time.monotonic();seen=set()
 with tarfile.open(ARCHIVE/'experiment_records.tar.gz','r|gz') as archive,(OUT/'recovered_files.jsonl').open('w') as receipt:
  for member in archive:
   name=member.name.removeprefix('./')
   if name not in all_index or all_index[name]['sha256'] not in needed_hashes:continue
   path=PurePosixPath(name)
   if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe archive path: '+name)
   if member.islnk():
    if name in index:deferred.append(name)
    continue
   if not member.isfile():raise ValueError('Unexpected archive member type: '+name)
   if name in seen:raise ValueError('Duplicate archive member: '+name)
   expected=all_index[name];content=archive.extractfile(member).read()
   digest=hashlib.sha256(content).hexdigest()
   if digest!=expected['sha256'] or len(content)!=expected['size']:raise ValueError('Archive member differs from saved receipt: '+name)
   target=OUT/'files'/path if name in index else OUT/'verified_link_sources'/digest
   target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise ValueError('Recovered destination changed: '+name)
   if not target.exists():target.write_bytes(content)
   content_paths[digest]=target
   if name not in index:continue
   seen.add(name)
   receipt.write(json.dumps(dict(archive_member=name,path=str(target),sha256=digest,bytes=len(content)))+'\n')
   status['completed']+=1;status['bytes']+=len(content)
   if time.monotonic()-last>10:report();receipt.flush();last=time.monotonic()
  # Resolve archived hardlinks only through independently hash-verified bytes;
  # do not follow the archive's link target or any external filesystem path.
  for name in deferred:
   expected=index[name];digest=expected['sha256'];source=content_paths.get(digest)
   if source is None:continue
   target=OUT/'files'/PurePosixPath(name);target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():
    if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise ValueError('Changed hardlink destination')
   else:os.link(source,target)
   seen.add(name);receipt.write(json.dumps(dict(archive_member=name,path=str(target),sha256=digest,bytes=expected['size'],restored_hardlink=True))+'\n')
   status['completed']+=1;status['bytes']+=expected['size']
 missing=sorted(set(index)-seen)
 status.update(state='verified_metadata_recovered' if not missing else 'incomplete',missing=missing,finished=time.time());report()
 print(json.dumps(status),flush=True)
if __name__=='__main__':main()
