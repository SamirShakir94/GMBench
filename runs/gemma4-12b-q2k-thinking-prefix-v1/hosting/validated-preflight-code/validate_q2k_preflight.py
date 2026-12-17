"""Final read-only preflight: exact frozen inputs and decoded raw token records."""
import hashlib,json,sys,httpx
from pathlib import Path
sys.path.insert(0,'/workspace/benchmark/repo')
from transformers import AutoTokenizer
from gmbench.data import load_dataset
from gmbench.scoring import grade
from jsonschema import Draft202012Validator

r=Path('/workspace/benchmark');m=json.loads((r/'queue-q2k.json').read_text())[0];d=r/'deployments'/m['label']
read=lambda p:json.loads(p.read_text())
status=read(d/'preflight-status.json');assert status['all_complete'] and all(x['returncode']==0 for x in status['checks'])
tok=AutoTokenizer.from_pretrained(m['tokenizer_path'],local_files_only=True);dataset=load_dataset(r/'repo/manifest.json');gguf=read(d/'gguf-metadata.json')
active_template=(d/'chat-template.txt').read_text()
stops=set(tok.all_special_ids)&{gguf['special_token_ids'][k] for k in ['<|im_end|>','<|endoftext|>','<turn|>','<eos>'] if k in gguf['special_token_ids']}
if m['base_model'].startswith('google/gemma-4'):stops.add(50) # Pinned HF generation_config: [1, 106, 50].
eos=gguf['metadata'].get('tokenizer.ggml.eos_token_id')
if type(eos) is int:stops.add(eos)
checks=[]
for name in ['S1T1','S2T1','S3T1']:
 track=next(t for t in dataset.tracks if t.track_id==name);history=[{'role':'system','content':dataset.system}]
 for n in [1,2]:
  row=read(d/f'pilot/{name}-turn{n}.json');q=row['request'];b=row['response'];v=b['__verbose'];choice=b['choices'][0];message=choice['message'];final=message.get('content') or ''
  user={'player_action':track.turns[n-1]['player_action']}
  if n==1:user={'story_setup':track.setup,**user}
  history.append({'role':'user','content':json.dumps(user,ensure_ascii=False,separators=(',',':'))})
  assert q['messages']==history,'Saved pilot input/history changed'
  assert row['http_status']==200 and q['max_tokens']==16384 and q['seed']==123 and q['cache_prompt'] is True and q['chat_template_kwargs']['enable_thinking'] is True
  prompt=tok.apply_chat_template(history,chat_template=active_template,tokenize=False,add_generation_prompt=True,enable_thinking=True)
  assert v['prompt']==prompt,'Actual model input differs from frozen template'
  assert b['usage']['prompt_tokens']==len(tok.encode(prompt,add_special_tokens=False)),'Incorrect absolute input token count'
  assert len(v['tokens'])==b['usage']['completion_tokens'],'Output token ID/usage count mismatch'
  assert not v['truncated'],'Silent context truncation'
  ids=v['tokens'];clean=ids[:-1] if ids and ids[-1] in stops else ids
  decoded=tok.decode(clean,skip_special_tokens=False,clean_up_tokenization_spaces=False)
  assert decoded==v['content'],'Generated token IDs do not decode to saved raw text'
  scored=grade(final,track.references[n-1]['state'],Draft202012Validator(track.schema));assert scored==row['evaluation'],'Pilot score disagrees with frozen evaluator'
  checks.append({'track':name,'turn':n,'correct':scored['score'],'finish':choice['finish_reason'],'prompt_tokens':b['usage']['prompt_tokens'],'cached_tokens':b['usage']['prompt_tokens_details']['cached_tokens'],'output_tokens':len(ids),'reasoning_exposed':bool(message.get('reasoning_content') or message.get('reasoning')),'decoded_output_exact':True,'input_exact':True})
  history.append({'role':'assistant','content':final})
assert any(x['cached_tokens']>0 for x in checks),'No measured cache hits'
old=r/'deployments'/m['int8_label'];reference_parity=[]
for p in [old/'context-probe.json',*sorted((old/'pilot').glob('S*-turn?.json'))]:
 prior=read(p);body=prior['response'];prompt=tok.apply_chat_template(prior['request']['messages'],chat_template=active_template,tokenize=False,add_generation_prompt=True,enable_thinking=True)
 assert prompt==body['prompt_text'],'Rendered input differs from saved vLLM condition: '+str(p)
 assert tok.encode(prompt,add_special_tokens=False)==body['prompt_token_ids'],'Input IDs differ from saved vLLM condition: '+str(p)
 reference_parity.append(str(p.relative_to(old)))
load=read(d/'load-test/summary.json');assert load['http_errors']==0 and load['requests']==m['concurrency']==load['target_concurrency']
observed=max((float(line.split()[-1]) for s in load['engine_samples'] for line in s['lines'] if line.startswith('llamacpp:requests_processing ')),default=0)
props=httpx.get('http://127.0.0.1:8000/props',timeout=30);props.raise_for_status()
assert props.json()['total_slots']==m['concurrency'] and observed>0,'Configured concurrency not available'
context=read(d/'context-probe.json');assert context['http_status']==200 and context['response']['usage']['prompt_tokens']==context['source']['prompt_tokens']
penalty=read(d/'penalty-probe.json');assert penalty['first_generated_distribution_identical'] and penalty['all_requests_http_200']
for name,sha in read(r/'source.json')['hashes'].items():assert hashlib.sha256((r/'repo'/name).read_bytes()).hexdigest()==sha,'Frozen benchmark changed'
code=d/'validated-preflight-code';code.mkdir(exist_ok=True)
import shutil
for name in ['pilot_q2k.py','q2k_load_probe.py','q2k_context_probe.py','q2k_penalty_probe.py','wait_q2k_preflight.py','validate_q2k_preflight.py']:shutil.copy2(r/name,code/name)
result={'model':m['label'],'passed':True,'pilot_turns':checks,'target_concurrency':m['concurrency'],'observed_processing_peak':observed,'configured_server_slots':props.json()['total_slots'],'long_context_tokens':context['source']['prompt_tokens'],'prior_vllm_rendered_text_and_token_ids_exact':reference_parity,'penalty_compatibility':penalty,'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code.iterdir()},'notes':['Gemma /apply-template omits automatic BOS; actual input includes the same BOS as vLLM. Its adapted template reproduces the space that vLLM inserts after system text.','Cache enabled with measured hits; a fresh-slot request can legitimately have zero reused tokens.','Completed unchanged raw pilot responses were reused when correcting validator assumptions, without resampling; earlier different-rendering Gemma probes are archived separately.','Processing peak is sampled every 0.5 seconds and can miss a brief maximum.']}
(d/'preflight-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
