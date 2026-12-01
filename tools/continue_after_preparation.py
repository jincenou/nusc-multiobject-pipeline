"""Wait for the exact preparation supervisor, then run continuation persistently."""
import argparse,json,time,os,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();c=json.loads(a.config.read_text());r=Path(c['run_root']);launch=json.loads((r/'launch.json').read_text())
while True:
 proc=Path('/proc')/str(launch['pid'])/'cmdline'
 try:alive=proc.read_bytes().rstrip(b'\0').split(b'\0')==[x.encode() for x in launch['command']]
 except FileNotFoundError:alive=False
 status=json.loads((r/'service_status.json').read_text())
 if not alive:
  if status.get('state')!='finished':raise RuntimeError('Preparation ended abnormally; inspect before continuing')
  break
 time.sleep(15)
cmd=['/mnt/ojc/miniconda3/bin/python','-u',str(Path(__file__).with_name('continue_prepared_scenes.py')),'--config',str(a.config)]
(r/'continuation_handoff.json').write_text(json.dumps(dict(pid=os.getpid(),state='continuation_starting',command=cmd,updated=time.time()),indent=2))
os.execv(cmd[0],cmd)
