"""Lossless native-to-vLLM reasoning compatibility; no state/JSON repair."""
import faulthandler
faulthandler.dump_traceback_later(45,repeat=True)
import asyncio, hashlib, json, os, time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse
from transformers import AutoTokenizer
from vllm.parser.gemma4 import Gemma4Parser

DIRECTORY=Path(os.environ['GEMMA_ADAPTER_DIRECTORY'])
CAPACITY=65536
POOL=589824
tokenizer=AutoTokenizer.from_pretrained(DIRECTORY/'tokenizer',local_files_only=True)
tokenizer.chat_template=(DIRECTORY/'chat-template.txt').read_text()
parser=Gemma4Parser(tokenizer,chat_template_kwargs={'enable_thinking':True})
parser.skip_tool_parsing=True
import vllm
parser_root=Path(vllm.__file__).parent/'parser'
source_dir=DIRECTORY/'reasoning-parser-source';source_dir.mkdir(exist_ok=True)
source_hashes={}
for source in [parser_root/'gemma4.py',*(parser_root/'engine').glob('*.py')]:
    name=str(source.relative_to(parser_root)).replace('/','__')
    data=source.read_bytes();(source_dir/name).write_bytes(data)
    source_hashes[str(source.relative_to(parser_root))]=hashlib.sha256(data).hexdigest()
(DIRECTORY/'adapter-info.json').write_text(json.dumps({'vllm_version':vllm.__version__,'source_hashes':source_hashes,'context_capacity':CAPACITY,'shared_kv_pool_tokens':POOL,'raw_message_preserved':True,'json_or_state_repair':False},indent=2))
condition=asyncio.Condition()
reserved=0
client=httpx.AsyncClient(base_url='http://127.0.0.1:8002',timeout=3700,limits=httpx.Limits(max_connections=40))

@asynccontextmanager
async def admission(tokens):
    global reserved
    async with condition:
        await condition.wait_for(lambda:reserved+tokens<=POOL-8192)
        reserved+=tokens
    try:yield
    finally:
        async with condition:
            reserved-=tokens
            condition.notify_all()

app=FastAPI()
faulthandler.cancel_dump_traceback_later()

@app.api_route('/{path:path}',methods=['GET','POST','OPTIONS'])
async def forward(path:str,request:Request):
    body=await request.body()
    if path!='v1/chat/completions' or request.method!='POST':
        upstream=await client.request(request.method,'/'+path,content=body,params=request.query_params)
        return Response(upstream.content,status_code=upstream.status_code,media_type=upstream.headers.get('content-type'))
    payload=json.loads(body)
    assert not payload.get('stream'), 'This recorded study uses non-streaming requests'
    ids=tokenizer.apply_chat_template(payload['messages'],tokenize=True,add_generation_prompt=True,**payload.get('chat_template_kwargs',{}))
    needed=min(CAPACITY,len(ids)+payload.get('max_tokens',16384))
    queued=time.monotonic()
    async with admission(needed):
        waiting=time.monotonic()-queued
        upstream=await client.post('/v1/chat/completions',content=body,headers={'content-type':'application/json'})
    if upstream.status_code!=200:
        error=upstream.json()
        if upstream.status_code==400 and 'exceeds' in upstream.text and 'available context size' in upstream.text:
            error={'error':{'message':'context_length_exceeded: native request exceeds the fixed65536-token context','type':'context_length_exceeded','native_error':error},'serving_adapter':{'rendered_prompt_tokens':len(ids),'native_context_capacity':CAPACITY}}
            return JSONResponse(error,status_code=400)
        return Response(upstream.content,status_code=upstream.status_code,media_type='application/json')
    data=upstream.json()
    for choice in data['choices']:
        original=dict(choice['message'])
        raw=original.get('content') or ''
        reasoning,final=parser.extract_reasoning(raw,SimpleNamespace())
        choice['message']={'role':'assistant','content':final or '', 'reasoning_content':reasoning}
        choice['native_unparsed_message']=original
    data['serving_adapter']={'version':'gemma-native-lossless-v1','reasoning_parser':'vllm.parser.gemma4.Gemma4Parser (installed vLLM0.32.0), skip_tool_parsing=True','json_or_state_repair':False,'admission_wait_seconds':waiting,'reserved_tokens':needed,'rendered_prompt_tokens':len(ids),'native_context_capacity':CAPACITY}
    return JSONResponse(data)

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000,log_level='warning')


