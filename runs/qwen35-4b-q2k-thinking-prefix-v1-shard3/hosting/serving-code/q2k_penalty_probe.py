"""Check that prompt tokens are excluded from configured presence penalties."""
import json,time
from pathlib import Path
import httpx
root=Path('/workspace/benchmark');m=json.loads((root/'queue-q2k.json').read_text())[0];d=root/'deployments'/m['label']
results=[]
for penalty in [0.0,1.5]:
 request=dict(model=m['served_model'],prompt='Repeat the word tree. tree tree tree tree',max_tokens=2,temperature=1.0,seed=123,top_k=20,top_p=.95,min_p=0.0,presence_penalty=penalty,frequency_penalty=0.0,repeat_penalty=1.0,repeat_last_n=16384,samplers=['penalties','temperature','top_k','top_p'],cache_prompt=False,return_tokens=True,verbose=True,logprobs=20,post_sampling_probs=True)
 r=httpx.post('http://127.0.0.1:8000/v1/completions',json=request,timeout=300);r.raise_for_status();body=r.json()
 results.append({'request':request,'response':body})
 d.joinpath('penalty-probe-requests.json').write_text(json.dumps(results,indent=2))
a,b=[x['response']['choices'][0]['logprobs']['content'] for x in results]
assert a[0]==b[0],'First generated distribution changes with prompt presence penalty; compatibility patch ineffective'
result={'purpose':'Sampling infrastructure check, excluded from benchmark scores','first_generated_distribution_identical':True,'second_generated_distribution_differs':a[1]!=b[1] if min(len(a),len(b))>1 else None,'all_requests_http_200':True}
(d/'penalty-probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
