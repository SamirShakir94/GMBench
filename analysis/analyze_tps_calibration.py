"""Validate matched replay work and aggregate three-card quant rotations."""
import csv,hashlib,json,math,statistics,shutil
from datetime import datetime,timezone
from pathlib import Path
r=Path(__file__).parent;repo=r.parent if (r.parent/'manifest.json').exists() else r.parent/'GMBench';base='qwen35-9b-tps-3090-v1';names=[base,base+'-r2',base+'-r3'];quants=['Q2_K','Q4_K_M','Q8_0'];all_runs=[];all_rows=[];baseline_requests={};baseline_prompts={};vocab=set();binaries=set();tensor_shapes=None;inventory=[];cards={}
for rotation,name in enumerate(names,1):
 plan=json.loads((repo/'experiments'/(name+'.json')).read_text(encoding='utf-8'));fixture=json.loads((repo/'calibrations'/name/plan['jobs'][0]['quantization']/'replay-inputs.json').read_text(encoding='utf-8'));assert len(fixture)==15
 for job in plan['jobs']:
  directory=repo/'calibrations'/name/job['quantization'];summary=json.loads((directory/'summary.json').read_text(encoding='utf-8'));info=json.loads((directory/'server-info.json').read_text(encoding='utf-8'));gguf=json.loads((directory/'gguf-metadata.json').read_text(encoding='utf-8'));proof=json.loads((directory/'backup-verification.json').read_text(encoding='utf-8'));assert proof['locally_verified']
  assert summary['status']=='complete' and summary['requests']==15 and summary['generated_tokens']==7680
  assert info['weight_sha256']==job['gguf']['sha256'] and info['concurrency']==1 and info['prefix_caching'] and 'RTX 3090' in info['gpu']
  uuid=info['gpu'].split(',')[1].strip();assert cards.setdefault(job['pod_id'],uuid)==uuid,'Physical GPU changed during rotation'
  vocab.add(gguf['vocabulary_sha256']);binaries.add(info['binary_sha256']);shapes=sorted((x['name'],tuple(x['dimensions'])) for x in gguf['tensors'])
  if tensor_shapes is None:tensor_shapes=shapes
  else:assert shapes==tensor_shapes,'Model parameter shapes differ'
  metrics=[]
  for n in range(1,16):
   item=json.loads((directory/f'turn-{n:02d}.json').read_text(encoding='utf-8'));body=item['response'];payload=item['request'];raw=body['__verbose'];timing=raw['timings'];usage=body['usage']
   assert item['http_status']==200 and item['turn']==n and payload['messages']==fixture[n-1]['messages'],f"Input mismatch at rotation{rotation}/{job['quantization']}/turn{n}: HTTP{item['http_status']}, savedturn{item['turn']}, messages_equal={payload['messages']==fixture[n-1]['messages']}"
   assert payload['max_tokens']==512 and payload['ignore_eos'] is True and payload['cache_prompt'] is True
   assert usage['completion_tokens']==len(raw['tokens'])==512 and not raw['truncated']
   prompt=(hashlib.sha256(raw['prompt'].encode()).hexdigest(),usage['prompt_tokens'])
   if n not in baseline_requests:baseline_requests[n]=payload;baseline_prompts[n]=prompt
   else:assert payload==baseline_requests[n] and prompt==baseline_prompts[n],'Replay input/settings mismatch'
   metrics.append({'rotation':rotation,'quantization':job['quantization'],'pod_id':job['pod_id'],'turn':n,'prompt_tokens':usage['prompt_tokens'],'cached_prompt_tokens':usage['prompt_tokens_details']['cached_tokens'],'output_tokens':usage['completion_tokens'],'engine_decode_tokens':timing['predicted_n'],'decode_seconds':timing['predicted_ms']/1000,'decode_tps':timing['predicted_per_second'],'end_to_end_seconds':item['elapsed_s']})
  decode=sum(x['engine_decode_tokens'] for x in metrics)/sum(x['decode_seconds'] for x in metrics)
  assert abs(decode-summary['aggregate_decode_tps'])<1e-8
  all_rows.extend(metrics);all_runs.append({'rotation':rotation,'quantization':job['quantization'],'pod_id':job['pod_id'],'gpu':info['gpu'],'decode_tps':decode,'end_to_end_tps':7680/sum(x['end_to_end_seconds'] for x in metrics),'weight_bytes':job['gguf']['bytes'],'effective_stored_bits_per_parameter':gguf['file_effective_bits_per_stored_element'],'run':str(directory.relative_to(repo)).replace('\\','/')})
  for p in sorted(directory.rglob('*')):
   if p.is_file():inventory.append((str(p.relative_to(repo)).replace('\\','/'),hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_size))
assert len(vocab)==len(binaries)==1
assert len(set(cards.values()))==3,'Expected three distinct physical GPUs'
results=[]
for quant in quants:
 runs=[x for x in all_runs if x['quantization']==quant];assert len(runs)==len({x['pod_id'] for x in runs})==3
 rows=[x for x in all_rows if x['quantization']==quant];ratios=[]
 for item in runs:
  reference=next(x for x in all_runs if x['pod_id']==item['pod_id'] and x['quantization']=='Q8_0');ratios.append(reference['decode_tps']/item['decode_tps'])
 result={'quantization':quant,'requests':45,'generated_tokens':23040,'decode_tps_per_gpu':sum(x['engine_decode_tokens'] for x in rows)/sum(x['decode_seconds'] for x in rows),'end_to_end_tps_per_gpu':23040/sum(x['end_to_end_seconds'] for x in rows),'min_card_decode_tps':min(x['decode_tps'] for x in runs),'max_card_decode_tps':max(x['decode_tps'] for x in runs),'relative_decode_time_per_token_q8_reference':math.exp(statistics.mean(math.log(x) for x in ratios)),'per_card_relative_time':ratios,'weight_bytes':runs[0]['weight_bytes'],'effective_stored_bits_per_parameter':runs[0]['effective_stored_bits_per_parameter']}
 results.append(result)
report={'status':'complete','completed_at':datetime.now(timezone.utc).isoformat(),'model':'Qwen3.5-9B','design':'ThreeRTX3090 cards, three quant-to-card rotations; each quant tested once per card.15fixed actual-history replay inputs from S1T10,512generatedtokens/request, thinking/prefix cache on, BF16KV, concurrency1. New outputs never enter later replay inputs; this is not a scored full-track run.','integrity_issues':0,'matched_inputs_verified':135,'output_tokens_verified':69120,'prompt_token_range':[min(x['prompt_tokens'] for x in all_rows),max(x['prompt_tokens'] for x in all_rows)],'results':results,'runs':all_runs,'caveats':['Q2_K/Q4_K_M/Q8_0 are mixed-precision GGUF formats with the same model revision and backend.4/8bit here differ from the AWQ checkpoints of the main study.','Relative time factors describe this model/backend/context/concurrency/referenceGPU setup only; they are not universal bit-width or energy multipliers.','Decode TPS excludes prefill and HTTP overhead. End-to-end TPS includes both; actual prefix-cache hit counts remain in per-turn data.','Three rotations remove fixed card assignment confounding, but this remains a small timing calibration rather than an accuracy or full-benchmark throughput result.']}
analysis=repo/'analysis';(analysis/(base+'-results.json')).write_text(json.dumps(report,indent=2)+'\n')
with (analysis/(base+'-per-turn.csv')).open('w',newline='',encoding='utf-8') as f:
 writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
(analysis/(base+'-files.sha256')).write_text(''.join(f'{sha}  {path}\n' for path,sha,size in inventory),encoding='utf-8')
for name in names:
 path=repo/'experiments'/(name+'.json');plan=json.loads(path.read_text(encoding='utf-8'));plan.update(status='complete',results_file='analysis/'+base+'-results.json',file_inventory='analysis/'+base+'-files.sha256',local_sha_verified=True,completion_time=report['completed_at']);path.write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'results':results,'verified_replays':135,'files':len(inventory),'bytes':sum(x[2] for x in inventory)},indent=2))
