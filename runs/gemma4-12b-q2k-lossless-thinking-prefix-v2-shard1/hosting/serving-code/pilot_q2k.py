"""Real frozen-input integration checks for the GGUF serving condition."""
import concurrent.futures,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,'/workspace/benchmark/repo')
import httpx
from transformers import AutoTokenizer
from jsonschema import Draft202012Validator
from gmbench.data import load_dataset
from gmbench.scoring import grade

root=Path('/workspace/benchmark');m=json.loads((root/'queue-q2k.json').read_text())[0]
d=root/'deployments'/m['label']/'pilot';d.mkdir(exist_ok=True)
extra=json.loads((d.parent/'extra-body.json').read_text());dataset=load_dataset(root/'repo/manifest.json')
tok=AutoTokenizer.from_pretrained(m['tokenizer_path'],local_files_only=True)
gguf=json.loads((d.parent/'gguf-metadata.json').read_text())
active_template=(d.parent/'chat-template.txt').read_text()

def parity(messages,label):
    expected=tok.apply_chat_template(messages,chat_template=active_template,tokenize=False,add_generation_prompt=True,enable_thinking=True)
    r=httpx.post('http://127.0.0.1:8000/apply-template',json={'messages':messages,'chat_template_kwargs':{'enable_thinking':True}},timeout=90);r.raise_for_status()
    actual=r.json()['prompt']
    (d/(label+'-expected-prompt.txt')).write_text(expected)
    (d/(label+'-server-prompt.txt')).write_text(actual)
    automatic_bos=bool(tok.bos_token and expected.startswith(tok.bos_token) and not actual.startswith(tok.bos_token) and gguf['metadata'].get('tokenizer.ggml.add_bos_token') is True)
    compared=(tok.bos_token+actual) if automatic_bos else actual
    assert compared==expected,'Rendered prompt differs beyond native automatic BOS handling: '+label
    want=tok.encode(expected,add_special_tokens=False)
    r=httpx.post('http://127.0.0.1:8000/tokenize',json={'content':actual,'add_special':automatic_bos,'parse_special':True},timeout=90);r.raise_for_status();have=r.json()['tokens']
    assert have==want,'GGUF input token IDs differ from frozen tokenizer: '+label
    result={'rendered_prompt_equal_after_native_bos':True,'native_automatic_bos':automatic_bos,'exact_token_ids':True,'tokens':len(want),'prompt_sha256':hashlib.sha256(expected.encode()).hexdigest(),'server_prompt_sha256':hashlib.sha256(actual.encode()).hexdigest()}
    (d/(label+'-parity.json')).write_text(json.dumps(result,indent=2));return result

def track_probe(name):
    track=next(t for t in dataset.tracks if t.track_id==name)
    messages=[{'role':'system','content':dataset.system}];rows=[]
    for i,turn in enumerate(track.turns[:2]):
        user={'player_action':turn['player_action']}
        if i==0:user={'story_setup':track.setup,**user}
        messages.append({'role':'user','content':json.dumps(user,ensure_ascii=False,separators=(',',':'))})
        matched=parity(messages,f'{name}-turn{i+1}')
        request=dict(model=m['served_model'],temperature=1.0,max_tokens=16384,messages=list(messages),**extra)
        output=d/f'{name}-turn{i+1}.json'
        if output.exists():
            record=json.loads(output.read_text());assert record['request']==request,'Cannot reuse a probe with different input/settings'
            record['validator_resumed_from_saved_response']=True
        else:
            started=time.monotonic();r=httpx.post('http://127.0.0.1:8000/v1/chat/completions',json=request,timeout=1800)
            record={'track':name,'turn':i+1,'elapsed_s':time.monotonic()-started,'request':request,'http_status':r.status_code,'response':r.json()}
            output.write_text(json.dumps(record,indent=2,ensure_ascii=False))
        assert record['http_status']==200,'API failure in integration pilot'
        record['input_parity']=matched
        body=record['response'];msg=body['choices'][0]['message'];final=msg.get('content') or ''
        assert body['usage']['prompt_tokens']==matched['tokens'],'API prompt count differs from actual input'
        assert hashlib.sha256(body.get('__verbose',{}).get('prompt','').encode()).hexdigest()==matched['prompt_sha256'],'Actual decoded input differs from the frozen Hugging Face prompt'
        assert body['__verbose']['tokens'],'Raw output token IDs missing'
        assert not body['__verbose']['truncated'],'Silent context shifting in pilot'
        record['evaluation']=grade(final,track.references[i]['state'],Draft202012Validator(track.schema))
        (d/f'{name}-turn{i+1}.json').write_text(json.dumps(record,indent=2,ensure_ascii=False))
        report={'track':name,'turn':i+1,'status':record['evaluation']['status'],'finish':body['choices'][0]['finish_reason'],'usage':body['usage'],'has_reasoning':bool(msg.get('reasoning_content') or msg.get('reasoning')),'seconds':record['elapsed_s']}
        rows.append(report);print(json.dumps(report),flush=True);messages.append({'role':'assistant','content':final})
    return rows

with concurrent.futures.ThreadPoolExecutor(3) as pool:results=list(pool.map(track_probe,['S1T1','S2T1','S3T1']))
assert any(row['usage']['prompt_tokens_details']['cached_tokens']>0 for track in results for row in track),'No prefix-cache hits in integration pilot'
(d/'summary.json').write_text(json.dumps({'purpose':'GGUF integration pilot, excluded from formal scores','results':results},indent=2))
