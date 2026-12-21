"""Text-only Qwen4 compatibility tokenizer and OpenAI chat translation."""
import json
import re
import secrets
import unicodedata
from functools import lru_cache

def byte_alphabet():
    raw = [*range(33,127),*range(161,173),*range(174,256)]
    other = [i for i in range(256) if i not in raw]
    return {i:chr(i) for i in raw} | {i:chr(256+k) for k,i in enumerate(other)}

class Tokenizer:
    def __init__(self,path):
        import regex
        cfg=json.loads(path.read_text())
        model=cfg['model']
        if model['type']!='BPE':
            raise ValueError('expected Qwen tokenizer-compat BPE')
        self.vocab=model['vocab']
        self.ranks={tuple(m.split(' ') if isinstance(m,str) else m):i for i,m in enumerate(model['merges'])}
        self.alphabet=byte_alphabet()
        reverse={v:k for k,v in self.alphabet.items()}
        self.raw={i:bytes(reverse[ch] for ch in token) for token,i in self.vocab.items()}
        self.extra={x['content']:x['id'] for x in cfg['added_tokens']}
        self.raw.update({v:k.encode() for k,v in self.extra.items()})
        self.stop={self.extra[t] for t in ('<|im_end|>','<|endoftext|>') if t in self.extra}
        if '<|im_end|>' not in self.extra:
            raise ValueError('missing Qwen tokens')
        self.special=re.compile('('+'|'.join(map(re.escape,sorted(self.extra,key=len,reverse=True)))+')')
        split=next(t for t in cfg['pre_tokenizer']['pretokenizers'] if t['type']=='Split')
        self.split=regex.compile(split['pattern']['Regex'])

    @lru_cache(maxsize=16384)
    def bpe(self,piece):
        parts=[self.alphabet[b] for b in piece.encode()]
        while len(parts)>1:
            rank,index=min((self.ranks.get((a,b),10**9),j)
                           for j,(a,b) in enumerate(zip(parts,parts[1:])))
            if rank==10**9:
                break
            parts[index:index+2]=[parts[index]+parts[index+1]]
        return tuple(self.vocab[p] for p in parts)

    def encode(self,text):
        result=[]
        for part in self.special.split(unicodedata.normalize('NFC',text)):
            if part in self.extra:
                result.append(self.extra[part])
            else:
                last=0
                for m in self.split.finditer(part):
                    if m.start()>last:
                        result.extend(self.bpe(part[last:m.start()]))
                    result.extend(self.bpe(m.group()))
                    last=m.end()
                if last<len(part):
                    result.extend(self.bpe(part[last:]))
        return result

def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'))

def prompt(messages,tools):
    if not isinstance(messages,list) or not messages:
        raise ValueError('messages required')
    pre='Reasoning effort is set to off.'
    if tools:
        pre+='\n\n# Tools\n\nAvailable function signatures:\n<tools>\n'
        pre+='\n'.join(map(compact,tools))+'\n</tools>\n\nCall functions using this exact format:\n'
        pre+='<tool_call>\n<function={name}>\n<parameter={name}>\n{value}\n</parameter>\n</function>\n</tool_call>'
    out=[f'<|im_start|>system\n{pre}<|im_end|>\n']
    for message in messages:
        if not isinstance(message,dict):
            raise ValueError('message must be an object')
        role=message.get('role')
        if not isinstance(role,str):
            raise ValueError('role required')
        if role=='developer':
            role='system'
        if role not in ('user','system','assistant','tool'):
            raise ValueError('unsupported role')
        body=message.get('content') or ''
        if isinstance(body,list):
            if any(not isinstance(part,dict) or part.get('type')!='text' or not isinstance(part.get('text'),str) for part in body):
                raise ValueError('text only')
            body=''.join(part['text'] for part in body)
        if not isinstance(body,str):
            raise ValueError('text required')
        body=body.replace('<|im_start|>','<|im_start |>').replace('<|im_end|>','<|im_end |>')
        if role=='assistant':
            body='<think></think>'+body
            for call in message.get('tool_calls') or []:
                fn=call['function']
                args=fn.get('arguments',{})
                if isinstance(args,str):
                    args=json.loads(args)
                body+='<tool_call>\n<function='+fn['name']+'>\n'
                for k,v in args.items():
                    body+=f'<parameter={k}>\n'+(v if isinstance(v,str) else compact(v))+'\n</parameter>\n'
                body+='</function>\n</tool_call>'
        if role=='tool':
            body+='\n'
        out.append(f'<|im_start|>{role}\n{body}<|im_end|>\n')
    return ''.join(out)+'<|im_start|>assistant\n<think></think>'

def parse_calls(text,tools):
    allowed={t['function']['name']:t['function'] for t in tools}
    calls=[]
    def convert(m):
        name,body=m.groups()
        if name not in allowed:
            return m[0]
        schema=allowed[name].get('parameters',{}).get('properties',{})
        args={}
        for key,value in re.findall(r'<parameter=([^>]+)>\n?(.*?)\n?</parameter>',body,re.S):
            kind=schema.get(key,{}).get('type')
            if kind in ('integer','boolean','number','array','object','null'):
                try:
                    value=json.loads(value)
                except ValueError:
                    return m[0]
            args[key]=value
        if re.sub(r'<parameter=[^>]+>.*?</parameter>','',body,flags=re.S).strip():
            return m[0]
        calls.append({'id':'call_'+secrets.token_hex(8),'type':'function',
                      'function':{'name':name,'arguments':compact(args)}})
        return ''
    rest=re.sub(r'<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>',convert,text,flags=re.S)
    return rest,calls
