"""Read-only audit of all completed model conditions, including Gemma shards."""
import collections,hashlib,json,sys
from pathlib import Path

ROOT=Path(__file__).parent
REPO=ROOT.parent if (ROOT.parent/'manifest.json').exists() else ROOT.parent/'GMBench'
sys.path.insert(0,str(REPO))
from gmbench.runner import load_run
from gmbench.parsing import parse_response
from gmbench.scoring import grade,summarize,latest_turns
from jsonschema import Draft202012Validator

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def journal(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []
def typed_equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(typed_equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(typed_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,bool) or isinstance(b,bool):return type(a) is type(b) and a==b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return a==b
    return type(a) is type(b) and a==b

manifest=read(REPO/sys.argv[1])
stage=manifest['protocol']
if len(sys.argv)>2:
 manifest['models']=[m for m in manifest['models'] if m['label'] in sys.argv[2:]]
 assert manifest['models'],'No matching condition'
conditions=[{'label':m['label'],'runs':[s['run'] for s in m['shards']] if m.get('shards') else [m['run']],'checkpoint':m.get('checkpoint',m.get('model')),'revision':m['revision']} for m in manifest['models']]
baseline=read(REPO/'runs/qwen35-4b-int4-thinking-recommended/run.json')
report={'conditions':[],'integrity_issues':[],'consensus_candidates':[]}
answers=collections.defaultdict(list)
issues=report['integrity_issues']
for condition in conditions:
    count=collections.Counter();track_ids=[];samples={};hosting=[]
    for relative in condition['runs']:
        run=REPO/relative;dataset,meta=load_run(run);cfg=meta['settings'];server=cfg['server_info']
        def check(ok,what,where=None):
            if not ok:issues.append({'condition':condition['label'],'run':relative,'where':where,'issue':what})
        check(meta['runner_files']==baseline['runner_files'],'Runner hash differs from primary')
        for name,digest in meta['runner_files'].items():check(hashlib.sha256((run/'code/gmbench'/name).read_bytes()).hexdigest()==digest,'Modified code snapshot',name)
        for name,digest in meta['dataset_files'].items():check(digest==baseline['dataset_files'].get(name),'Dataset snapshot differs',name)
        check(server['model']==condition['checkpoint'] and server['revision']==condition['revision'],'Checkpoint identity differs')
        check(server['prefix_caching'] is True,'Unexpected prefix caching')
        check(cfg['response_parser']=='json-extract-v1','Wrong response parser')
        check(cfg['extra_body']['seed']==123,'Wrong seed')
        check(cfg['extra_body']['chat_template_kwargs']['enable_thinking'] is True,'Thinking not enabled')
        check(server['max_model_len']==65536 and cfg['max_output_tokens']==16384,'Unexpected context/output ceiling')
        args=server['launch_args']
        check(('--enable-prefix-caching' in args if stage.startswith('int8') else server.get('prefix_caching') is True),'Launch prefix-cache flag differs')
        check(('--generation-config' in args and args[args.index('--generation-config')+1]=='vllm') if stage.startswith('int8') else server.get('backend')=='llama.cpp','Unexpected generation backend/defaults')
        quant=server.get('config',{}).get('quantization_config',{})
        bits=sorted(set([g['weights']['num_bits'] for g in quant.get('config_groups',{}).values() if g.get('weights')]+([quant['bits']] if 'bits' in quant else [])))
        check(bits==[8] if stage.startswith('int8') else server.get('quantization')=='Q2_K','Unexpected weight bit configuration')
        hosting.append({'run':relative,'model':server['model'],'revision':server['revision'],'parser':server.get('parser',server.get('reasoning_format')),'gpu':server['gpu'],'concurrency':cfg['concurrency'],'temperature':cfg['temperature'],'extra_body':{k:v for k,v in cfg['extra_body'].items() if k not in ['return_token_ids','return_prompt_text']},'weight_bits':bits})
        actual=summarize(dataset,run);saved=read(run/'summary.json')
        for key in ['status','authored_turns','responses_received','correct_turns','pooled_turn_accuracy','average_story_accuracy','tracks']:
            check(actual[key]==saved[key],'Summary differs from fresh journals: '+key)
        terminal=read(run/'collection_status.json') if (run/'collection_status.json').exists() else {}
        accepted_terminal=terminal.get('status')=='complete_with_context_failures'
        check(actual['status']=='complete' or accepted_terminal,'Incomplete formal run')
        actual_dirs={p.name for p in (run/'tracks').iterdir() if p.is_dir()}
        check(actual_dirs==set(meta['track_ids']),'Unassigned/missing track directory')
        for track in dataset.tracks:
            track_ids.append(track.track_id);d=run/'tracks'/track.track_id
            all_rows=journal(d/'turns.jsonl');selected=latest_turns(d);rows=[selected[k] for k in sorted(selected)];req=journal(d/'requests.jsonl');responses=journal(d/'responses.jsonl')
            where=track.track_id
            context_stop=bool(accepted_terminal and rows and rows[-1].get('status')=='context_limit' and rows[-1].get('assistant_message') is None)
            expected_rows=len(rows) if context_stop else len(track.turns)
            check([r['turn'] for r in rows]==list(range(1,expected_rows+1)),'Missing/repeated/out-of-order scored turn',where)
            if context_stop:
                count['not_run_after_context_failure']+=len(track.turns)-len(rows)
                count['terminal_context_failures']+=1
                check(rows[-1]['score']==0 and rows[-1]['turn']<=len(track.turns),'Invalid terminal context record',where)
            successful=collections.Counter(r['turn'] for r in responses if r.get('http_status')==200)
            check(dict(successful)=={r['turn']:1 for r in rows if isinstance(r.get('assistant_message'),str)},'Missing/duplicated successful model answer; possible resampling',where)
            check(all(r.get('status') in ['transport_error','rate_limited','api_error','context_limit'] for r in all_rows if r.get('assistant_message') is None),'Non-infrastructure failed turn was retried',where)
            count['http_attempts']+=len(responses)
            count['failed_http_attempts']+=sum(r.get('http_status')!=200 for r in responses)
            count['failed_turn_attempts']+=sum(r.get('assistant_message') is None for r in all_rows)
            count['unanswered_requests']+=len({r['request_id'] for r in req}-{r['request_id'] for r in responses})
            check(len({r['request_id'] for r in req})==len(req),'Repeated request identifier',where)
            requests={r['request_id']:r for r in req};raws={r['request_id']:r for r in responses}
            history=[{'role':'system','content':dataset.system}];validator=Draft202012Validator(track.schema)
            previous_correct=True
            for row in rows:
                n=row['turn'];where=f'{track.track_id}/{n}'
                check(row['attempt_count']>=1,'Missing attempt count',where)
                user={'player_action':track.turns[n-1]['player_action']}
                if n==1:user={'story_setup':track.setup,**user}
                check(json.loads(row['user_message'])==user,'Incorrect/leaking input',where)
                history.append({'role':'user','content':row['user_message']})
                payload=requests[row['request_id']]['body']
                wanted=dict(model=cfg['model'],temperature=cfg['temperature'],max_tokens=16384,stream=False,**cfg['extra_body'])
                check({k:v for k,v in payload.items() if k!='messages'}==wanted,'Generation parameters differ from frozen condition',where)
                check(payload['messages']==history,'History not exact actual chronological final replies',where)
                for requested in req:
                    if requested['turn']==n:check(requested['body']==payload,'Infrastructure resumption changed the input or resampled a completed answer',where)
                check(row['session_id']==requests[row['request_id']]['session_id'],'Session mismatch',where)
                raw=raws[row['request_id']]
                if row.get('assistant_message') is None:
                    check(context_stop and row is rows[-1] and raw['http_status']==400,'Unexpected failed API response',where)
                    check('context_length_exceeded' in raw['raw_body'],'Missing raw context error',where)
                    check(row['score']==0 and row['status']=='context_limit','Capacity failure not scored0',where)
                    count['turns']+=1;count['context_limit']+=1
                    continue
                check(raw['http_status']==200 and raw['error'] is None,'API failure',where)
                body=json.loads(raw['raw_body']);choice=body['choices'][0];msg=choice['message'];usage=body['usage']
                check(body['model']==cfg['model'],'Wrong served model alias',where)
                check((msg.get('content') or '')==row['assistant_message'],'Final text differs from raw response',where)
                check((msg.get('reasoning') or msg.get('reasoning_content') or None)==row.get('reasoning_message'),'Reasoning differs from raw response',where)
                check(usage==row['usage'] and choice['finish_reason']==row['finish_reason'],'Usage/finish reason differs from raw',where)
                check(usage['prompt_tokens']+usage['completion_tokens']==usage['total_tokens'],'Bad token sum',where)
                check((usage['prompt_tokens']+16384<=65536) if stage.startswith('int8') else usage['total_tokens']<=65536,'Generated tokens exceed context ceiling',where)
                check(0<=usage['completion_tokens']<=16384,'Bad completion count',where)
                scored=grade(row['assistant_message'],track.references[n-1]['state'],validator,row['response_parser'])
                for key in ['score','status','differences','schema_errors','response_format']:
                    check(row[key]==scored[key],'Rescore differs: '+key,where)
                try:
                    value,_=parse_response(row['assistant_message'])
                    envelope=isinstance(value,dict) and set(value)=={'narration','state'} and isinstance(value['narration'],str) and isinstance(value['state'],dict)
                    independent=int(envelope and validator.is_valid(value['state']) and typed_equal(value['state'],track.references[n-1]['state']))
                    if envelope and validator.is_valid(value['state']) and row['score']==0 and previous_correct:
                        answers[(track.track_id,n,json.dumps(value['state'],sort_keys=True))].append({'model':condition['label'],'differences':row['differences'],'action':user['player_action']})
                except ValueError:independent=0
                check(independent==row['score'],'Independent typed comparison disagrees',where)
                history.append({'role':'assistant','content':row['assistant_message']})
                count['turns']+=1;count['correct']+=row['score'];count[row['status']]+=row['status']!='correct'
                count['successful_http_responses']+=1;count['output_caps']+=row['finish_reason']=='length'
                count['empty_reasoning']+=not bool(row.get('reasoning_message'));count['empty_final']+=not bool(row['assistant_message'])
                count['empty_final_without_cap']+=not bool(row['assistant_message']) and row['finish_reason']!='length'
                count['max_prompt_tokens']=max(count['max_prompt_tokens'],usage['prompt_tokens'])
                count['max_total_tokens']=max(count['max_total_tokens'],usage['total_tokens'])
                if row['status'] not in samples:samples[row['status']]={'track':track.track_id,'turn':n,'differences':row['differences'][:4],'schema_errors':row['schema_errors'][:4],'final_prefix':row['assistant_message'][:500]}
                previous_correct=row['score']==1
            check(read(d/'conversation.json')==history,'Final saved conversation differs from raw chronological history',where)
        for plan_path in (run/'hosting/infrastructure-recovery').glob('*/recovery-plan.json'):
            plan=read(plan_path)
            preserved=plan.get('preserved_completed_turns',[])
            for item in preserved:
                records=run/'tracks'/item['track']/'turns.jsonl'
                matching=[line for line in records.read_text(encoding='utf-8').splitlines() if json.loads(line).get('request_id')==item['request_id']]
                check(len(matching)==1 and hashlib.sha256(matching[0].encode()).hexdigest()==item['sha256'],'A completed pre-recovery answer changed',item['track']+'/'+str(item['turn']))
                chosen=latest_turns(records.parent).get(item['turn'],{})
                check(chosen.get('request_id')==item['request_id'],'A completed pre-recovery answer was resampled',item['track']+'/'+str(item['turn']))
            count['verified_preserved_recovery_turns']+=len(preserved)
    check(len(track_ids)==len(set(track_ids))==36,'Missing/duplicated cross-shard track')
    check(count['turns']+count['not_run_after_context_failure']==964,'Wrong condition denominator')
    result={'label':condition['label'],'counts':dict(count),'hosting':hosting,'samples':samples}
    report['conditions'].append(result)
    print(json.dumps({'label':condition['label'],'counts':dict(count)}),flush=True)

for (track,n,state),group in answers.items():
    models={g['model'] for g in group}
    if len(models)>=2:
        report['consensus_candidates'].append({'track':track,'turn':n,'agreement_count':len(models),'models':sorted(models),'action':group[0]['action'],'differences':group[0]['differences']})
report['consensus_candidates'].sort(key=lambda x:-x['agreement_count'])
(ROOT/(stage+('-partial' if len(sys.argv)>2 else '')+'-audit.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print('Integrity issues',len(issues),json.dumps(issues[:15]))
print('Saved',stage+'-audit.json')
if issues:sys.exit(1)
