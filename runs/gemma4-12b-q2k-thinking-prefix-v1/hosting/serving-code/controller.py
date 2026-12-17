"""Run a pinned model queue on one GPU; save every attempt and GPU sample."""
import hashlib
import json
import math
import os
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import httpx

ROOT = Path('/workspace/benchmark')
REPO = ROOT/'repo'
PY = '/workspace/venv/bin/python'
os.environ.update(HF_HOME='/workspace/hf', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', PYTHONUNBUFFERED='1')

def now(): return datetime.now(timezone.utc).isoformat()
def json_metadata(obj):
    # Some upstream configs use Infinity for unbounded limits; preserve that
    # meaning as a string in metadata without changing the actual checkpoint.
    if isinstance(obj,float) and not math.isfinite(obj):return str(obj)
    if isinstance(obj,dict):return {k:json_metadata(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [json_metadata(v) for v in obj]
    return obj

def save(path, obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(json_metadata(obj),indent=2,allow_nan=False));tmp.replace(path)
def event(kind, **details):
    obj=dict(timestamp=now(),event=kind,**details)
    with (ROOT/'events.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')
    save(ROOT/'status.json',obj)
    print(json.dumps(obj),flush=True)
def stop(proc):
    if proc is None or proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=30)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
def sample(directory):
    out=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
    with (directory/'gpu.jsonl').open('a') as f:f.write(json.dumps(dict(timestamp=now(),csv=out.stdout.strip(),error=out.stderr.strip()))+'\n')
    try:
        response=httpx.get('http://127.0.0.1:8000/metrics',timeout=3)
        selected=[line for line in response.text.splitlines() if not line.startswith('#') and any(key in line for key in ['kv_cache_usage_perc','num_requests_running','num_requests_waiting','num_preemptions_total','generation_tokens_total','prompt_tokens_total','prefix_cache_hits','prefix_cache_queries'])]
        if response.status_code==200:
            with (directory/'engine-metrics.jsonl').open('a') as f:f.write(json.dumps(dict(timestamp=now(),metrics=selected))+'\n')
    except httpx.HTTPError:pass

def hosting_metrics(directory, meta):
    samples=[json.loads(line) for line in (directory/'gpu.jsonl').read_text().splitlines()]
    values=[]
    for row in samples:
        try:values.append((row['timestamp'],float(row['csv'].split(',')[1].strip())))
        except (ValueError,IndexError):pass
    ready=[v for timestamp,v in values if timestamp>=meta.get('ready_at','z')]
    save(directory/'hosting-metrics.json',dict(source='nvidia-smi samples; 30-second interval during inference',started_at=meta['started_at'],completed_at=meta.get('completed_at'),samples=len(values),first_ready_reserved_memory_mib=ready[0] if ready else None,peak_sampled_memory_mib=max((v for _,v in values),default=None),rental_cost_per_hour=meta.get('hosting',{}).get('cost'),note='Memory includes reserved KV cache. Sampled peak may miss brief peaks. Rental cost excludes separately billed storage; model interval excludes earlier setup and later idle time.'))
def progress(run):
    count=0;latest=0
    for f in run.glob('tracks/*/turns.jsonl'):
        latest=max(latest,f.stat().st_mtime)
        for line in f.read_text().splitlines():
            r=json.loads(line)
            count+=isinstance(r.get('assistant_message'),str)
    return count,latest
def wait_server(proc, directory, timeout_s=1800):
    until=time.monotonic()+timeout_s
    while time.monotonic()<until:
        if proc.poll() is not None:raise RuntimeError('Inference server exited during startup')
        sample(directory)
        try:
            if httpx.get('http://127.0.0.1:8000/health',timeout=3).status_code==200:return
        except httpx.HTTPError:pass
        time.sleep(15)
    raise TimeoutError(f'Server startup exceeded {timeout_s} seconds')
def smoke(model, extra, directory):
    # Three concurrent probes establish actual thinking and separate final answers.
    import concurrent.futures
    def request(i):
        body=dict(model=model.get('served_model',model['label']),messages=[{'role':'system','content':'Think through the problem. Return only a JSON object in your final answer.'},{'role':'user','content':f'A chest has {17+i} coins. You spend 4 and find 2. How many remain? Return {{"coins": number}}.'}],temperature=model.get('temperature',.6),max_tokens=2048,**extra)
        start=time.monotonic()
        r=httpx.post('http://127.0.0.1:8000/v1/chat/completions',json=body,timeout=600)
        result=dict(request=body,status=r.status_code,elapsed_s=time.monotonic()-start,response=r.json())
        save(directory/f'smoke-{i}.json',result);r.raise_for_status()
        msg=result['response']['choices'][0]['message']
        if not (msg.get('reasoning') or msg.get('reasoning_content')):raise RuntimeError('Smoke test has no separated reasoning')
        content=msg.get('content') or ''
        if content.count('Ġ')+content.count('Ċ')>2:raise RuntimeError('Decoded answer contains raw byte-level tokenizer symbols')
        if not result['response'].get('usage',{}).get('prompt_tokens'):raise RuntimeError('No prompt token usage')
        return dict(elapsed_s=result['elapsed_s'],has_final=bool(content))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:probes=list(pool.map(request,range(3)))
    # Budget exhaustion is a model outcome; the main runner records and scores
    # empty final answers. Coherent reasoning plus valid HTTP/usage verifies
    # this API path even when a small probe spends its budget thinking.
    return probes

def run_model(model):
    directory=ROOT/'deployments'/model['label'];directory.mkdir(parents=True,exist_ok=True)
    server=runner=None
    try:
        tokenizer_model=model.get('tokenizer_model',model['model'])
        tokenizer_revision=model.get('tokenizer_revision',model['revision'])
        args=[PY,'-m','vllm.entrypoints.openai.api_server','--model',model['model'],'--revision',model['revision'],'--tokenizer',tokenizer_model,'--tokenizer-revision',tokenizer_revision,'--served-model-name',model['label'],'--host','127.0.0.1','--port','8000','--max-model-len','65536','--max-num-seqs',str(model['concurrency']),'--max-num-batched-tokens','8192','--gpu-memory-utilization',str(model.get('gpu_memory_utilization',.92)),'--enable-prefix-caching','--generation-config','vllm','--reasoning-parser',model['parser']]
        if model.get('enforce_eager',True):args+=['--enforce-eager']
        elif model.get('compilation_config'):args+=['--compilation-config',json.dumps(model['compilation_config'])]
        if 'Qwen3.5' in model['model'] or 'gemma-4' in model['model']:
            args+=['--language-model-only']
        if model.get('reasoning_plugin'):
            args+=['--reasoning-parser-plugin',model['reasoning_plugin']]
        if model.get('served_model'):
            args[args.index('--served-model-name')+1]=model['served_model']
        args+=model.get('server_args',[])
        extra={'seed':123,'top_p':.95,'top_k':-1,'presence_penalty':0.0,'chat_template_kwargs':{'enable_thinking':True}}
        extra.update(model.get('extra_body',{}))
        if model.get('capture_token_ids'):
            extra.update(return_token_ids=True,return_prompt_text=True)
        save(directory/'extra-body.json',extra)
        if (directory/'server-info.json').exists():
            archive=directory/'startup-history'/str(time.time_ns());archive.mkdir(parents=True)
            for p in [directory/'server-info.json',directory/'extra-body.json',*directory.glob('smoke-*.json')]:
                if p.exists():shutil.copyfile(p,archive/p.name)
        meta=dict(model,launch_args=args,thinking=True,temperature=model.get('temperature',.6),max_output_tokens=16384,max_model_len=65536,prefix_caching=True,started_at=now(),pod_id=os.environ.get('RUNPOD_POD_ID'),gpu=subprocess.getoutput('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'),pip_freeze=subprocess.getoutput(PY+' -m pip freeze'),protocol=model.get('protocol','main-thinking-int4-v1'),benchmark_source=json.loads((ROOT/'source.json').read_text()))
        try:
            response=httpx.get('https://api.runpod.io/v2/pods/'+os.environ['RUNPOD_POD_ID'],headers={'Authorization':'Bearer '+os.environ['RUNPOD_API_KEY']},timeout=20)
            response.raise_for_status();hosting=response.json()
            meta['hosting']={k:hosting.get(k) for k in ['id','name','cost','createdAt','startedAt','image','cudaVersion','disk','mounts','gpu','dataCenterId']}
        except Exception as error:meta['hosting_error']=type(error).__name__
        save(directory/'server-info.json',meta)
        if model.get('reasoning_plugin'):
            plugin=Path(model['reasoning_plugin'])
            shutil.copyfile(plugin,directory/plugin.name)
            meta['reasoning_plugin_sha256']=hashlib.sha256(plugin.read_bytes()).hexdigest()
            save(directory/'server-info.json',meta)
        event('model_starting',model=model['label'])
        server=subprocess.Popen(args,cwd=REPO,stdout=open(directory/'server.log','a'),stderr=subprocess.STDOUT,start_new_session=True)
        save(directory/'pids.json',{'server':server.pid})
        wait_server(server,directory,model.get('startup_timeout_s',1800))
        meta['ready_at']=now();meta['smoke_elapsed_s']=smoke(model,extra,directory)
        # Preserve the exact template and tokenizer version used by the service.
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(tokenizer_model,revision=tokenizer_revision,use_fast=True)
        if Path(tokenizer_model).is_dir():
            shutil.copytree(tokenizer_model,directory/'tokenizer',dirs_exist_ok=True)
            meta['tokenizer_files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (directory/'tokenizer').iterdir() if p.is_file()}
        elif model.get('capture_token_ids'):
            tok.save_pretrained(directory/'tokenizer')
            meta['tokenizer_files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (directory/'tokenizer').iterdir() if p.is_file()}
        template=str(tok.chat_template)
        (directory/'chat-template.txt').write_text(template)
        meta['chat_template_sha256']=hashlib.sha256(template.encode()).hexdigest()
        save(directory/'server-info.json',meta)
        if model.get('benchmark_gate'):
            event('awaiting_validation',model=model['label'])
            deadline=time.monotonic()+model.get('validation_timeout_s',1800)
            while not Path(model['benchmark_gate']).exists():
                if server.poll() is not None:raise RuntimeError('Server exited during validation')
                if time.monotonic()>deadline:raise TimeoutError('Validation gate exceeded configured timeout')
                sample(directory);time.sleep(15)
        run=REPO/'runs'/model['label']
        event('benchmark_starting',model=model['label'],concurrency=model['concurrency'])
        for attempt in range(3):
            command=[PY,'-m','gmbench']
            if (run/'run.json').exists():command+=['resume',str(run)]
            else:
                command+=['run','--output',str(run),'--temperature',str(model.get('temperature',.6)),'--max-output-tokens','16384','--timeout','1800','--retries','2','--extra-body-file',str(directory/'extra-body.json')]
                if model.get('tracks'):command+=['--tracks',*model['tracks']]
            command+=['--base-url','http://127.0.0.1:8000/v1','--model',model.get('served_model',model['label']),'--concurrency',str(model['concurrency']),'--server-info',str(directory/'server-info.json')]
            runner=subprocess.Popen(command,cwd=REPO,stdout=open(directory/'runner.log','a'),stderr=subprocess.STDOUT,start_new_session=True)
            save(directory/'pids.json',{'server':server.pid,'runner':runner.pid})
            started=time.time();last_event=0
            while runner.poll() is None:
                sample(directory)
                count,latest=progress(run)
                if time.time()-last_event>900:
                    event('benchmark_progress',model=model['label'],recorded_responses=count,attempt=attempt+1);last_event=time.time()
                if server.poll() is not None:raise RuntimeError('Server exited during benchmark')
                if time.time()-max(latest,started)>3600:raise TimeoutError('No turn completed for one hour')
                if time.time()-started>8*3600:raise TimeoutError('Model exceeded eight-hour safety limit')
                time.sleep(30)
            if (run/'summary.json').exists():
                summary=json.loads((run/'summary.json').read_text())
                if summary['status']=='complete':
                    meta['completed_at']=now();save(directory/'server-info-final.json',meta)
                    hosting_metrics(directory,meta)
                    event('model_complete',model=model['label'],correct_turns=summary.get('correct_turns'),authored_turns=summary.get('authored_turns'),average_story_accuracy=summary.get('average_story_accuracy'));return
            event('retry_incomplete_run',model=model['label'],attempt=attempt+1,returncode=runner.returncode)
        raise RuntimeError('Benchmark remains incomplete after three resumptions')
    finally:
        stop(runner);stop(server)
        sample(directory)

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    models=json.loads((ROOT/'queue.json').read_text())
    errors=[]
    for model in models:
        try:run_model(model)
        except Exception as e:
            import traceback
            traceback.print_exc()
            if model.get('graph_fallback') and not model.get('enforce_eager',True):
                event('decode_graph_fallback',model=model['label'],error=str(e))
                fallback=dict(model,enforce_eager=True,gpu_memory_utilization=.92,optimization_note='Decode graph attempt failed; resumed with eager execution.')
                try:
                    run_model(fallback)
                    continue
                except Exception as retry_error:
                    traceback.print_exc();e=retry_error
            errors.append(dict(model=model['label'],error=str(e)))
            event('model_failed',**errors[-1])
    event('queue_finished',errors=errors)
