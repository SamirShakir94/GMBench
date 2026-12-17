"""Serve a pinned Q2_K checkpoint and run the unchanged frozen benchmark."""
import hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import httpx
import controller as common
from read_gguf_metadata import inspect

ROOT=Path('/workspace/benchmark');REPO=ROOT/'repo';PY='/workspace/venv/bin/python'
BACKEND=Path('/workspace/setup/llama-q2k');BIN=BACKEND/'bin'
env=dict(os.environ,LD_LIBRARY_PATH=str(BIN)+':'+os.environ.get('LD_LIBRARY_PATH',''),PYTHONUNBUFFERED='1')
env.pop('GGML_BACKEND_PATH',None)  # This variable names a plugin FILE, not a directory.

def sample(directory):
    common.sample(directory)
    memory={}
    for key,name in [('usage','memory.usage_in_bytes'),('peak','memory.max_usage_in_bytes'),('limit','memory.limit_in_bytes'),('oom','memory.oom_control')]:
        p=Path('/sys/fs/cgroup/memory')/name
        if p.exists():memory[key]=p.read_text().strip()
    with (directory/'host-memory.jsonl').open('a') as f:f.write(json.dumps({'timestamp':common.now(),**memory})+'\n')
    try:
        r=httpx.get('http://127.0.0.1:8000/metrics',timeout=3)
        if r.status_code==200:
            with (directory/'llama-engine-metrics.jsonl').open('a') as f:f.write(json.dumps({'timestamp':common.now(),'metrics':[x for x in r.text.splitlines() if not x.startswith('#')]})+'\n')
    except httpx.HTTPError:pass

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def weights(model):
    target=Path('/workspace/models-q2k')/model['gguf']['name'];target.parent.mkdir(exist_ok=True)
    if target.exists() and digest(target)==model['gguf']['sha256']:return target
    url=f'https://huggingface.co/{model["model"]}/resolve/{model["revision"]}/{model["gguf"]["name"]}'
    import requests
    for attempt in range(3):
        try:
            r=requests.get(url,stream=True,timeout=180);r.raise_for_status()
            with target.with_suffix('.part').open('wb') as f:
                for chunk in r.iter_content(4*1024*1024):f.write(chunk)
            assert digest(target.with_suffix('.part'))==model['gguf']['sha256'],'GGUF checksum mismatch'
            target.with_suffix('.part').replace(target);return target
        except Exception:
            if attempt==2:raise
            time.sleep(10)

def launch(args,directory):
    server=subprocess.Popen(args,cwd=REPO,env=env,stdout=(directory/'server.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    common.save(directory/'pids.json',{'server':server.pid})
    try:common.wait_server(server,directory,1200)
    except Exception:
        common.stop(server);raise
    return server

def run(model):
    server=runner=adapter=None;directory=ROOT/'deployments'/model['label'];directory.mkdir(parents=True,exist_ok=True)
    prior_run=REPO/'runs'/model['label']/'run.json'
    assert not prior_run.exists() or model.get('resume_existing') is True,'Explicit resume authorization required for an existing condition'
    try:
        common.event('model_downloading',model=model['label'])
        path=weights(model);gguf=inspect(path);common.save(directory/'gguf-metadata.json',gguf)
        assert gguf['tensor_counts_by_type'].get('Q2_K',0)>0,'Not the pinned Q2_K format'
        for name in ['build-receipt.json','build-spec.json','sampling-compatibility.patch','install-receipt.json']:
            shutil.copy2(BACKEND/name,directory/name)
        template=directory/'chat-template.txt';original=Path(model['template_path']).read_text();adapted=original
        if model['base_model'].startswith('google/gemma-4'):
            # vLLM's multimodal processor supplies system text as a one-element
            # content list. The HF template appends a space to that list branch.
            # Reproduce its actual model input while keeping API messages intact.
            old="{{- messages[0]['content'] | trim -}}"
            assert original.count(old)==1,'System rendering compatibility patch did not match'
            adapted=original.replace(old,"{{- messages[0]['content'] | trim + ' ' -}}")
            (directory/'template-compatibility.json').write_text(json.dumps({'purpose':'Match vLLM system-content-list rendering, including its one trailing space. Benchmark API messages and all state/evaluation logic are unchanged.','source_template_sha256':hashlib.sha256(original.encode()).hexdigest(),'adapted_template_sha256':hashlib.sha256(adapted.encode()).hexdigest(),'replaced':old},indent=2))
        template.write_text(adapted)
        shutil.copytree(model['tokenizer_path'],directory/'tokenizer',dirs_exist_ok=True)
        serving=directory/'serving-code';serving.mkdir(exist_ok=True)
        for name in ['controller.py','controller_q2k.py','read_gguf_metadata.py','pilot_q2k.py','q2k_load_probe.py','q2k_context_probe.py','q2k_penalty_probe.py','wait_q2k_preflight.py','gemma_native_adapter.py','controller_gemma_lossless.py','terminal_context_receipt.py']:
            shutil.copy2(ROOT/name,serving/name)
        extra=dict(seed=123,top_p=model['top_p'],top_k=model['top_k'],min_p=0.0,presence_penalty=model['presence_penalty'],frequency_penalty=0.0,repeat_penalty=1.0,repeat_last_n=16384,samplers=['penalties','temperature','top_k','top_p'],chat_template_kwargs={'enable_thinking':True},cache_prompt=True,return_tokens=True,verbose=True,reasoning_format='deepseek',reasoning_budget=-1)
        common.save(directory/'extra-body.json',extra)
        if prior_run.exists():
            original_run=json.loads(prior_run.read_text());cfg=original_run['settings']
            assert cfg['extra_body']==extra and cfg['model']==model['served_model'] and cfg['temperature']==1.0 and cfg['max_output_tokens']==16384,'Cannot change a resumed model sampling condition'
            assert original_run['dataset_version']=='1.6.0','Cannot change the frozen dataset'
        n=model['concurrency']
        args=[str(BIN/'llama-server'),'-m',str(path),'--alias',model['served_model'],'--host','127.0.0.1','--port','8002','-ngl','999','-fa','on','--cache-type-k','bf16','--cache-type-v','bf16','--parallel',str(n),'--kv-unified','--kv-unified-per-slot','65536','--ctx-size','589824','--batch-size','8192','--ubatch-size','1024','--threads','8','--threads-batch','8','--cache-ram','8192','--ctx-checkpoints','32','--no-context-shift','--metrics','--slots','--jinja','--chat-template-file',str(template),'--reasoning','on','--reasoning-format','deepseek','--reasoning-budget','-1','--no-reasoning-preserve','--repeat-last-n','16384','--repeat-penalty','1.0','--skip-chat-parsing']
        args[args.index('--cache-ram')+1]=str(model.get('cache_ram_mib',8192))
        args[args.index('--ctx-checkpoints')+1]=str(model.get('ctx_checkpoints',32))
        meta=dict(model,backend='llama.cpp',quantization='Q2_K',weight_bits='2-bit-class mixed precision; see gguf-metadata.json',launch_args=args,thinking=True,temperature=1.0,max_output_tokens=16384,max_model_len=65536,prefix_caching=True,cache_prompt=True,kv_cache_dtype='BF16',reasoning_format='deepseek',parser='vLLM Gemma4 reasoning parser over lossless native raw content',started_at=common.now(),pod_id=os.environ.get('RUNPOD_POD_ID'),gpu=subprocess.getoutput('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader'),protocol='gguf-q2k-prefix-thinking-v1',benchmark_source=json.loads((ROOT/'source.json').read_text()),backend_build=json.loads((BACKEND/'build-receipt.json').read_text()),chat_template_sha256=digest(template),gguf_sha256=digest(path),gguf_summary={k:gguf[k] for k in ['stored_parameter_elements','file_effective_bits_per_stored_element','tensor_counts_by_type','parameter_elements_by_type','special_token_ids']})
        common.save(directory/'server-info.json',meta)
        meta['serving_sources_sha256']={p.name:digest(p) for p in serving.iterdir() if p.is_file()}
        common.save(directory/'server-info.json',meta)
        adapter_env=dict(env,GEMMA_ADAPTER_DIRECTORY=str(directory))
        adapter=subprocess.Popen([PY,str(ROOT/'gemma_native_adapter.py')],env=adapter_env,stdout=(directory/'adapter.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        common.event('model_starting',model=model['label']);server=launch(args,directory)
        meta['ready_at']=common.now();common.save(directory/'server-info.json',meta)
        if model.get('recovery_cache_probe'):
            probes=[]
            for i in range(2):
                payload=dict(model=model['served_model'],messages=[{'role':'user','content':'Diagnostic: calculate 42 plus 1.'}],temperature=1.0,max_tokens=64,**extra)
                response=httpx.post('http://127.0.0.1:8000/v1/chat/completions',json=payload,timeout=180);response.raise_for_status();probes.append({'request':payload,'response':response.json()})
            common.save(directory/'recovery-cache-probe.json',{'scope':'Infrastructure only; intentional64-token cap, excluded from scores','probes':probes})
            assert probes[-1]['response']['usage']['prompt_tokens_details']['cached_tokens']>0,'Prefix caching not observed after recovery'
        common.event('awaiting_validation',model=model['label'])
        deadline=time.monotonic()+8*3600
        while not (ROOT/'Q2K_FULL_RUN_VALIDATED').exists():
            assert server.poll() is None,'Server exited while awaiting validation'
            if time.monotonic()>deadline:raise TimeoutError('Q2_K validation not completed in eight hours')
            sample(directory);time.sleep(15)
        # A restart clears every GPU/CPU prompt cache after the integration pilot.
        common.stop(server);server=None
        common.event('formal_cache_reset',model=model['label']);server=launch(args,directory)
        meta['formal_ready_at']=common.now();common.save(directory/'server-info.json',meta)
        run=REPO/'runs'/model['label'];common.event('benchmark_starting',model=model['label'],concurrency=n)
        for attempt in range(3):
            command=[PY,'-m','gmbench']
            if (run/'run.json').exists():command+=['resume',str(run)]
            else:command+=['run','--output',str(run),'--temperature','1.0','--max-output-tokens','16384','--timeout','3600','--retries','0','--extra-body-file',str(directory/'extra-body.json')]
            command+=['--base-url','http://127.0.0.1:8000/v1','--model',model['served_model'],'--concurrency',str(n),'--server-info',str(directory/'server-info.json')]
            if not (run/'run.json').exists():command+=['--tracks',*model['tracks']]
            runner=subprocess.Popen(command,cwd=REPO,stdout=(directory/'runner.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
            common.save(directory/'pids.json',{'server':server.pid,'runner':runner.pid})
            started=time.time();last_event=0
            while runner.poll() is None:
                sample(directory);count,latest=common.progress(run)
                if time.time()-last_event>900:
                    common.event('benchmark_progress',model=model['label'],recorded_responses=count,attempt=attempt+1);last_event=time.time()
                assert server.poll() is None,'Server exited during benchmark'
                if time.time()-max(latest,started)>7200:raise TimeoutError('No turn completed for two hours')
                if time.time()-started>24*3600:raise TimeoutError('Q2_K attempt exceeded 24-hour safety limit')
                time.sleep(30)
            if (run/'summary.json').exists():
                summary=json.loads((run/'summary.json').read_text())
                from terminal_context_receipt import terminal_receipt
                terminal=terminal_receipt(run) if summary['status']!='complete' else None
                if summary['status']=='complete' or terminal:
                    meta['completed_at']=common.now();common.save(directory/'server-info-final.json',meta);common.hosting_metrics(directory,meta)
                    common.event('model_complete',model=model['label'],correct_turns=summary['correct_turns'],authored_turns=summary['authored_turns']);return
            common.event('retry_incomplete_run',model=model['label'],attempt=attempt+1,returncode=runner.returncode)
        raise RuntimeError('Incomplete after three infrastructure resumptions')
    finally:
        common.stop(runner);common.stop(server);common.stop(adapter);sample(directory)

if __name__=='__main__':
    errors=[]
    for model in json.loads((ROOT/'queue-q2k.json').read_text()):
        try:run(model)
        except Exception as error:
            import traceback
            traceback.print_exc();errors.append({'model':model['label'],'error':str(error)});common.event('model_failed',**errors[-1])
    common.event('queue_finished',errors=errors)
