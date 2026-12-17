"""Fixed-work TPS replay, kept outside frozen benchmark runs."""
import hashlib,json,os,shutil,statistics,subprocess,sys,threading,time,traceback
from pathlib import Path
import httpx
sys.path.insert(0,'/workspace/benchmark')
import controller as common
import controller_q2k as native
from read_gguf_metadata import inspect

D=Path(sys.argv[1]);model=json.loads((D/'job.json').read_text());fixtures=json.loads((D/'replay-inputs.json').read_text());server=None;finish=threading.Event()

def save(name,value):common.save(D/name,value)
def state(stage,**extra):
    value=dict(stage=stage,timestamp=common.now(),quantization=model['quantization'],**extra)
    save('status.json',value);print(json.dumps(value),flush=True)
def digest(path):return native.digest(path)
def sample():
    while not finish.is_set():
        p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu','--format=csv,noheader,nounits'],text=True,capture_output=True)
        with (D/'gpu.jsonl').open('a') as f:f.write(json.dumps({'timestamp':common.now(),'csv':p.stdout.strip(),'error':p.stderr.strip()})+'\n')
        finish.wait(2)
def request(messages,length):
    payload=dict(model=model['served_model'],messages=messages,temperature=1.0,max_tokens=length,stream=False,seed=123,top_p=.95,top_k=20,min_p=0.0,presence_penalty=1.5,frequency_penalty=0.0,repeat_penalty=1.0,repeat_last_n=16384,samplers=['penalties','temperature','top_k','top_p'],chat_template_kwargs={'enable_thinking':True},cache_prompt=True,return_tokens=True,verbose=True,ignore_eos=True)
    start=time.perf_counter();response=httpx.post('http://127.0.0.1:8000/v1/chat/completions',json=payload,timeout=1200);elapsed=time.perf_counter()-start
    return {'request':payload,'http_status':response.status_code,'response':response.json(),'elapsed_s':elapsed,'timestamp':common.now()}

try:
    assert 'RTX 3090' in subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
    assert all(int(x)<1000 for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).split())
    assert not (D/'summary.json').exists(),'Do not overwrite a completed calibration'
    state('downloading');path=native.weights(model);meta=inspect(path);save('gguf-metadata.json',meta)
    args=[str(native.BIN/'llama-server'),'-m',str(path),'--alias',model['served_model'],'--host','127.0.0.1','--port','8000','-ngl','999','-fa','on','--cache-type-k','bf16','--cache-type-v','bf16','--parallel','1','--kv-unified','--kv-unified-per-slot','65536','--ctx-size','65536','--batch-size','8192','--ubatch-size','1024','--threads','8','--threads-batch','8','--cache-ram','512','--ctx-checkpoints','2','--no-context-shift','--metrics','--slots','--jinja','--chat-template-file',str(D/'chat-template.txt'),'--reasoning','on','--reasoning-format','deepseek','--reasoning-budget','-1','--no-reasoning-preserve','--repeat-last-n','16384','--repeat-penalty','1.0','--skip-chat-parsing']
    for name in ['build-receipt.json','build-spec.json','sampling-compatibility.patch','install-receipt.json']:
        shutil.copy2(native.BACKEND/name,D/name)
    shutil.copy2(Path(__file__),D/'calibration-source.py')
    save('server-info.json',dict(model,launch_args=args,backend='llama.cpp b12977',binary_sha256=digest(native.BIN/'llama-server'),weight_sha256=digest(path),fixture_sha256=digest(D/'replay-inputs.json'),template_sha256=digest(D/'chat-template.txt'),concurrency=1,thinking=True,prefix_caching=True,context_tokens=65536,output_tokens_per_request=512,ignore_eos=True,gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total,power.limit,clocks.max.sm','--format=csv,noheader'],text=True).strip(),started_at=common.now(),scope='TPS calibration only, not scored benchmark turns'))
    state('loading');server=subprocess.Popen(args,env=native.env,stdout=(D/'server.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    save('pids.json',{'server':server.pid,'calibration':os.getpid()})
    deadline=time.time()+900
    while time.time()<deadline:
        assert server.poll() is None,'Calibration server exited'
        try:
            if httpx.get('http://127.0.0.1:8000/health',timeout=3).status_code==200:break
        except httpx.HTTPError:pass
        time.sleep(3)
    else:raise TimeoutError('Server not ready')
    state('warmup');warm=[]
    for i in range(2):
        item=request([{'role':'user','content':'Diagnostic: name a prime greater than10.'}],64);warm.append(item)
        assert item['http_status']==200 and item['response']['usage']['completion_tokens']==64
    save('warmup.json',{'scope':'Excluded from formal TPS replay; fixed64tokens, unrelated input','records':warm})
    assert warm[-1]['response']['usage']['prompt_tokens_details']['cached_tokens']>0,'Cache not observed'
    state('ready')
    while not (D/'GO').exists():
        assert server.poll() is None;time.sleep(3)
    state('measuring');thread=threading.Thread(target=sample,daemon=True);thread.start();start=time.monotonic();rows=[]
    for fixture in fixtures:
        output=D/f"turn-{fixture['turn']:02d}.json"
        assert not output.exists(),'Do not repeat a completed measurement'
        item=request(fixture['messages'],512);item.update(turn=fixture['turn'],source_request_id=fixture['source_request_id']);save(output.name,item)
        assert item['http_status']==200, str(item['response'])[:500]
        body=item['response'];raw=body['__verbose'];usage=body['usage'];timings=raw['timings']
        assert usage['completion_tokens']==len(raw['tokens'])==512,'Output length differs'
        assert not raw['truncated'],'Calibration exceeded context'
        assert timings['predicted_ms']>0 and timings['predicted_n']>0
        row={'turn':fixture['turn'],'prompt_tokens':usage['prompt_tokens'],'cached_prompt_tokens':usage['prompt_tokens_details']['cached_tokens'],'completion_tokens':usage['completion_tokens'],'engine_predicted_tokens':timings['predicted_n'],'decode_seconds':timings['predicted_ms']/1000,'prefill_seconds':timings['prompt_ms']/1000,'decode_tps':timings['predicted_per_second'],'end_to_end_seconds':item['elapsed_s'],'end_to_end_tps':512/item['elapsed_s']}
        rows.append(row);state('measuring',completed_requests=len(rows),last_decode_tps=row['decode_tps'])
    finish.set();thread.join(timeout=5);save('per-turn-metrics.json',rows)
    result={'status':'complete','quantization':model['quantization'],'requests':len(rows),'generated_tokens':sum(x['completion_tokens'] for x in rows),'aggregate_decode_tps':sum(x['engine_predicted_tokens'] for x in rows)/sum(x['decode_seconds'] for x in rows),'median_decode_tps':statistics.median(x['decode_tps'] for x in rows),'aggregate_end_to_end_tps':sum(x['completion_tokens'] for x in rows)/sum(x['end_to_end_seconds'] for x in rows),'mean_prefill_seconds':statistics.mean(x['prefill_seconds'] for x in rows),'cached_prompt_tokens':sum(x['cached_prompt_tokens'] for x in rows),'elapsed_measurement_seconds':time.monotonic()-start,'completed_at':common.now(),'rows':rows}
    save('summary.json',result);state('complete',aggregate_decode_tps=result['aggregate_decode_tps'],aggregate_end_to_end_tps=result['aggregate_end_to_end_tps'])
except Exception as error:
    traceback.print_exc();state('failed',error=str(error));raise
finally:
    finish.set();common.stop(server)
