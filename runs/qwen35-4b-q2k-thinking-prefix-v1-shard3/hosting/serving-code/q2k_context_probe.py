"""Replay one saved long input to check tokenization and serving at observed lengths."""
import json,time
from pathlib import Path
import httpx
root=Path('/workspace/benchmark');m=json.loads((root/'queue-q2k.json').read_text())[0]
d=root/'deployments'/m['label'];source=json.loads((d/'context-probe-input.json').read_text())
extra=json.loads((d/'extra-body.json').read_text())
request={'model':m['served_model'],'messages':source['messages'],'temperature':1.0,'max_tokens':1024,**extra}
start=time.monotonic();r=httpx.post('http://127.0.0.1:8000/v1/chat/completions',json=request,timeout=900)
record={'purpose':'Infrastructure-only long-input replay from saved 4-bit actual history; intentional 1024-token cap; not a scored benchmark turn','source':{k:v for k,v in source.items() if k!='messages'},'request':request,'http_status':r.status_code,'elapsed_s':time.monotonic()-start,'response':r.json()}
(d/'context-probe.json').write_text(json.dumps(record,indent=2))
r.raise_for_status()
assert record['response']['usage']['prompt_tokens']==source['prompt_tokens'],'Input tokenization differs from the saved 4-bit condition'
print(json.dumps({'context_tokens':source['prompt_tokens'],'seconds':record['elapsed_s'],'tokenization_identical':True}),flush=True)
