"""Read a GGUF header and tensor directory without loading tensor weights."""
import collections,hashlib,json,math,struct,sys
from pathlib import Path

def inspect(path):
    path=Path(path)
    with path.open('rb') as f:
        def u(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():return f.read(u('Q')).decode('utf-8',errors='strict')
        formats={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        def value(kind,keep=True):
            if kind==8:
                n=u('Q')
                if keep:return f.read(n).decode('utf-8',errors='strict')
                f.seek(n,1);return None
            if kind==9:
                item,n=u('I'),u('Q')
                if not keep and item in formats:f.seek(n*struct.calcsize('<'+formats[item]),1);return None
                rows=[value(item,keep) for _ in range(n)]
                return rows if keep else None
            result=u(formats[kind]);return result if keep else None
        assert f.read(4)==b'GGUF','Not GGUF'
        version,n_tensors,n_meta=u('I'),u('Q'),u('Q');assert version in [2,3]
        metadata={};vocab=None
        for _ in range(n_meta):
            key=string();kind=u('I')
            keep=not key.startswith('tokenizer.') or key in ['tokenizer.chat_template','tokenizer.ggml.tokens','tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id','tokenizer.ggml.add_bos_token','tokenizer.ggml.add_eos_token','tokenizer.ggml.model','tokenizer.ggml.pre']
            item=value(kind,keep)
            if key=='tokenizer.ggml.tokens':vocab=item
            elif keep:metadata[key]=item
        tensors=[];types=collections.Counter();parameters=collections.Counter()
        names={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',22:'IQ2_S',30:'BF16'}
        for _ in range(n_tensors):
            name=string();dims=[u('Q') for _ in range(u('I'))];kind=u('I');offset=u('Q');count=math.prod(dims)
            typ=names.get(kind,'ggml_type_'+str(kind));types[typ]+=1;parameters[typ]+=count
            tensors.append(dict(name=name,dimensions=dims,type_id=kind,type=typ,elements=count,offset=offset))
        header_bytes=f.tell();total=sum(parameters.values())
    special={token:i for i,token in enumerate(vocab or []) if token in ['<think>','</think>','<|think|>','<|channel>','<channel|>','<|im_end|>','<|im_start|>','<|endoftext|>','<|message|>','<turn|>','<|turn>','<end_of_turn>','<bos>','<eos>','[THINK]','[/THINK]']}
    labels={token:i for i,token in enumerate(vocab or []) if token in ['thought','analysis','final','\n']}
    return dict(gguf_version=version,file_bytes=path.stat().st_size,header_bytes=header_bytes,metadata=metadata,tensor_count=n_tensors,stored_parameter_elements=total,file_effective_bits_per_stored_element=8*path.stat().st_size/total,tensor_counts_by_type=dict(types),parameter_elements_by_type=dict(parameters),special_token_ids=special,channel_label_token_ids=labels,tensors=tensors,vocabulary_size=len(vocab or []),vocabulary_sha256=hashlib.sha256(json.dumps(vocab,ensure_ascii=False,separators=(',',':')).encode()).hexdigest())

if __name__=='__main__':
 result=inspect(sys.argv[1]);Path(sys.argv[2]).write_text(json.dumps(result,indent=2,ensure_ascii=False))
 print(json.dumps({k:result[k] for k in ['tensor_count','stored_parameter_elements','file_effective_bits_per_stored_element','tensor_counts_by_type','special_token_ids']}))
