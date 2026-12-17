"""Derive marker-delimited thinking counts; preserve raw API usage and scores."""
import csv,json
from pathlib import Path

def thinking_count(ids,markers,labels,prompt,stop_ids=()):
    if '<think>' in markers:
        start,end=markers['<think>'],markers['</think>']
        inside=prompt.rstrip().endswith('<think>');count=0
        for token in ids:
            if token in stop_ids:continue
            if token==start:inside=True
            elif token==end:inside=False
            elif inside:count+=1
        return count
    start,end=markers.get('<|channel>'),markers.get('<channel|>')
    assert start is not None and end is not None,'Unknown reasoning markers'
    inside=False;count=0;i=0
    names={labels[k] for k in ['thought','analysis'] if k in labels}
    while i<len(ids):
        token=ids[i]
        if token in stop_ids:i+=1;continue
        if token==start:
            inside=i+1<len(ids) and ids[i+1] in names
            i+=2
            if i<len(ids) and ids[i]==labels.get('\n'):i+=1
            continue
        if token==end:inside=False
        elif inside:count+=1
        i+=1
    return count

def audit(run):
    run=Path(run);metadata=run/'hosting/gguf-metadata.json'
    if not metadata.exists():return None
    gguf=json.loads(metadata.read_text(encoding='utf-8'));rows=[]
    for path in sorted(run.glob('tracks/*/responses.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            record=json.loads(line)
            if record.get('http_status')!=200:continue
            body=json.loads(record['raw_body']);raw=body['__verbose'];ids=raw['tokens'];usage=body['usage'];completion=usage['completion_tokens']
            stops={gguf['special_token_ids'][k] for k in ['<|im_end|>','<|endoftext|>','<turn|>','<eos>','<|tool_response>'] if k in gguf['special_token_ids']}
            if '<|channel>' in gguf['special_token_ids']:stops.add(50) # Gemma4 HF/GGUF EOG tool-response handoff.
            eos=gguf['metadata'].get('tokenizer.ggml.eos_token_id')
            if type(eos) is int:stops.add(eos)
            counted=thinking_count(ids,gguf['special_token_ids'],gguf['channel_label_token_ids'],raw['prompt'],stops)
            assert 0<=counted<=completion,'Invalid marker-delimited thinking count'
            rows.append(dict(track_id=path.parent.name,turn=record['turn'],request_id=record['request_id'],attempt=record['attempt'],model_response_id=body.get('id'),api_reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),audited_reasoning_tokens=counted,completion_tokens=completion,audited_non_reasoning_tokens=completion-counted,returned_output_token_ids=len(ids),context_prompt_tokens=usage['prompt_tokens'],cached_prompt_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),source='gguf-generated-token-ids-marker-spans-v1'))
    if not rows:return None
    temporary=run/'reasoning_token_audit.tmp'
    with temporary.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(run/'reasoning_token_audit.csv')
    (run/'reasoning_token_audit.README.txt').write_text('Native llama.cpp API does not expose a reasoning-token usage breakdown. These counts use original generated token IDs and explicit thought delimiters. Qwen <think>/</think> tags are excluded. Gemma channel markers, thought/analysis label and its delimiter newline are excluded. All other tokens in the thought span are counted, including an unfinished span at output cap. Non-reasoning includes control and stop tokens counted by the API. This is a reproducible span definition, not an assumption that unavailable usage means zero. Raw API usage, output and scores remain unchanged. Join by request_id and attempt. Native raw IDs/rendered inputs are in response.__verbose.\n',encoding='utf-8')
    return len(rows)

if __name__=='__main__':
    import sys
    print('Audited native responses:',audit(sys.argv[1]))
