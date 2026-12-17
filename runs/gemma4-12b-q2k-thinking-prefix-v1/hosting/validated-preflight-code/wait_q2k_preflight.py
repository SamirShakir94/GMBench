"""Run integration probes after this exact model is ready, leaving formal gate held."""
import json,subprocess,time
from pathlib import Path
root=Path('/workspace/benchmark');model=json.loads((root/'queue-q2k.json').read_text())[0];directory=root/'deployments'/model['label']
deadline=time.monotonic()+3600
while time.monotonic()<deadline:
 s=json.loads((root/'status.json').read_text())
 meta=directory/'server-info.json'
 current=meta.exists() and s.get('timestamp','')>=json.loads(meta.read_text())['started_at']
 if current and s.get('model')==model['label']:
  if s['event']=='awaiting_validation':break
  if s['event']=='model_failed':raise RuntimeError(str(s))
 time.sleep(10)
else:raise TimeoutError('Q2_K server readiness timeout')
with (directory/'preflight.log').open('a') as log:
 results=[]
 for script in ['pilot_q2k.py','q2k_load_probe.py','q2k_context_probe.py','q2k_penalty_probe.py']:
  started=time.time();result=subprocess.run(['/workspace/venv/bin/python',str(root/script)],cwd=root/'repo',stdout=log,stderr=subprocess.STDOUT,timeout=3600)
  results.append({'script':script,'returncode':result.returncode,'elapsed_s':time.time()-started})
  (directory/'preflight-status.json').write_text(json.dumps({'model':model['label'],'checks':results,'all_complete':False},indent=2))
  assert result.returncode==0,script+' failed; inspect preflight.log'
 (directory/'preflight-status.json').write_text(json.dumps({'model':model['label'],'checks':results,'all_complete':True},indent=2))
 print('All Q2_K infrastructure checks complete; formal gate remains held',flush=True)
