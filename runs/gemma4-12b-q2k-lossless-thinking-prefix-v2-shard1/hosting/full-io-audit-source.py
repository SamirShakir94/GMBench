"""Verify actual full inputs/raw outputs independently of adapter telemetry."""
import hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
from transformers import AutoTokenizer
from vllm.parser.gemma4 import Gemma4Parser
r=Path('/workspace/benchmark');m=json.loads((r/'queue-q2k.json').read_text())[0];run=r/'repo/runs'/m['label'];d=r/'deployments'/m['label'];t=AutoTokenizer.from_pretrained(d/'tokenizer',local_files_only=True);t.chat_template=(d/'chat-template.txt').read_text();parser=Gemma4Parser(t,chat_template_kwargs={'enable_thinking':True});parser.skip_tool_parsing=True
issues=[];n=capacity=bad_telemetry=context_stops=0;maximum=0;started=time.monotonic()
for p in run.glob('tracks/*/responses.jsonl'):
 requests={x['request_id']:x['body'] for x in map(json.loads,p.with_name('requests.jsonl').read_text().splitlines())}
 for line in p.read_text().splitlines():
  row=json.loads(line);payload=requests[row['request_id']];where=f'{p.parent.name}/{row["turn"]}'
  body=json.loads(row['raw_body'])
  expected=t.apply_chat_template(payload['messages'],tokenize=False,add_generation_prompt=True,**payload['chat_template_kwargs']);count=len(t.encode(expected,add_special_tokens=False))
  if row['http_status']==400:
   assert body['error']['type']=='context_length_exceeded'
   native=body['error']['native_error']['error'];assert native['n_prompt_tokens']==count and count>65536
   capacity+=1;continue
  if row['http_status']!=200:issues.append({'where':where,'issue':'Unexpected HTTP failure'});continue
  n+=1;raw=body['__verbose'];choice=body['choices'][0];original=choice['native_unparsed_message']['content'];reason,final=parser.extract_reasoning(original,SimpleNamespace())
  context_stops+=raw['truncated']
  checks={'actual_prompt_matches_frozen_HF_render':raw['prompt']==expected,'prompt_token_usage_matches_independent_HF_count':body['usage']['prompt_tokens']==count,'raw_generated_ids_decode_exactly':t.decode([x for x in raw['tokens'] if x not in [1,50,106]],skip_special_tokens=False)==raw['content'],'native_pure_content_is_raw_generated_text':original==raw['content'],'vllm_reasoning_extraction_exact':choice['message']=={'role':'assistant','content':final or '', 'reasoning_content':reason},'no_silent_input_truncation':not raw['truncated'] or (choice['finish_reason']=='length' and 65535<=body['usage']['total_tokens']<=65536),'within_fixed64K':body['usage']['total_tokens']<=65536,'prefix_requested':payload['cache_prompt'] is True}
  for key,ok in checks.items():
   if not ok:issues.append({'where':where,'issue':key})
  bad_telemetry+=body['serving_adapter']['rendered_prompt_tokens']!=count;maximum=max(maximum,count)
report={'model':m['label'],'audit_version':2,'http200_responses_verified':n,'terminal_context_requests_verified':capacity,'output_stops_at_context_capacity':context_stops,'max_actual_input_tokens':maximum,'integrity_issues':issues,'context_flag_definition':'Pinned server-context.cpp lines2187-2194 sets truncated=true when generation reaches capacity with context shifting disabled. Full actual prompt and independent token-count equality above verify input preservation; the flag here signals stopped output, not shortened history.','adapter_auxiliary_prompt_count_mismatches':bad_telemetry,'telemetry_note':'Transformers apply_chat_template(tokenize=True) returned a mapping; len(mapping) was2 in the auxiliary adapter field. This did not modify inputs or native usage. The65536 per-slot ceiling and9-slot shared KV allocation enforce capacity independently. Use raw native usage.prompt_tokens (independently verified here), not serving_adapter.rendered_prompt_tokens, for context analysis. No original record is edited.','seconds':time.monotonic()-started}
(d/'lossless-full-io-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);assert not issues
