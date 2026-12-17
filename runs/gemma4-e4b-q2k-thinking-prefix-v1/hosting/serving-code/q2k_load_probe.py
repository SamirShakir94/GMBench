"""Short concurrent API exercise, separate from real-input pilots and scoring."""
import asyncio,json,time
from pathlib import Path
import httpx
root=Path('/workspace/benchmark');m=json.loads((root/'queue-q2k.json').read_text())[0]
d=root/'deployments'/m['label']/'load-test';d.mkdir(exist_ok=False)
extra=json.loads((d.parent/'extra-body.json').read_text())
async def main():
    metrics=[]
    async with httpx.AsyncClient(timeout=600,limits=httpx.Limits(max_connections=m['concurrency']+2)) as client:
        async def probe(i):
            request={'model':m['served_model'],'messages':[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':f'Calculate {i+3} plus 2. Give a short answer.'}],'temperature':1.0,'max_tokens':128,**extra}
            start=time.monotonic();r=await client.post('http://127.0.0.1:8000/v1/chat/completions',json=request)
            body=r.json();record={'index':i,'request':request,'http_status':r.status_code,'elapsed_s':time.monotonic()-start,'response':body}
            (d/f'{i:02}.json').write_text(json.dumps(record,indent=2))
            r.raise_for_status();assert body['usage']['prompt_tokens']>0
            return {'index':i,'seconds':record['elapsed_s'],'completion_tokens':body['usage']['completion_tokens']}
        tasks=[asyncio.create_task(probe(i)) for i in range(m['concurrency'])]
        start=time.monotonic()
        while not all(task.done() for task in tasks):
            r=await client.get('http://127.0.0.1:8000/metrics')
            metrics.append({'elapsed_s':time.monotonic()-start,'lines':[line for line in r.text.splitlines() if not line.startswith('#') and any(k in line for k in ['requests_processing','requests_deferred','kv_cache_usage_ratio'])]})
            await asyncio.sleep(.5)
        rows=await asyncio.gather(*tasks)
        result={'purpose':'Concurrent infrastructure load test; intentional 128-token limit, excluded from benchmark scores','requests':len(rows),'target_concurrency':m['concurrency'],'http_errors':0,'elapsed_s':time.monotonic()-start,'responses':rows,'engine_samples':metrics}
        (d/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['responses','engine_samples']}),flush=True)
asyncio.run(main())
