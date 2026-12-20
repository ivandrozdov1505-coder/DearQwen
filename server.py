import argparse
import codecs
import hmac
import ipaddress
import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from chat import Tokenizer,compact,parse_calls,prompt
from engine import Engine

MODEL='dearqwen-qwen4'
HOME=Path.home()/'.dearqwen'
LOCK=threading.Lock()

def api_key():
    HOME.mkdir(mode=0o700,exist_ok=True)
    file=HOME/'key'
    if not file.exists():
        with file.open('x') as out:
            os.fchmod(out.fileno(),0o600)
            out.write(secrets.token_hex(32)+'\n')
    key=file.read_text().strip()
    if len(key)<32 or not key.isascii():
        raise ValueError('invalid ~/.dearqwen/key')
    return key

def address(host):
    ip=ipaddress.IPv4Address(host)
    if ip.is_loopback or any(ip in ipaddress.ip_network(n) for n in ('10.0.0.0/8','192.168.0.0/16','172.16.0.0/12')):
        return str(ip)
    raise ValueError('use loopback or a specific private LAN IPv4')

def provider(host,port,ctx):
    return {'$schema':'https://opencode.ai/config.json','model':'dearqwen/'+MODEL,
            'providers':{'dearqwen':{'name':'DearQwen','env':['DEARQWEN_KEY'],
            'package':'@opencode/ai/providers/openai-compatible',
            'settings':{'baseURL':f'http://{address(host)}:{port}/v1','headerTimeout':900000},
            'models':{MODEL:{'name':'Qwen4 35B A3B','limit':{'context':ctx,'output':min(ctx//4,2048)},
                        'capabilities':{'tools':True,'input':['text'],'output':['text']}}}}}}

class Session:
    """One exact-prefix cache. Never expose or persist prompts."""
    def __init__(self,engine):
        self.engine=engine
        self.ids=[]
        self.prediction=None

    def begin(self,ids):
        n=len(self.ids)
        if n>len(ids) or ids[:n]!=self.ids or self.prediction is None:
            self.ids.clear()
            self.engine.reset()
            return 0
        return n

    def push(self,token,predict=True):
        self.prediction=None
        value=self.engine.step(token,predict)
        self.ids.append(token)
        if predict:
            self.prediction=value
        return value

class LocalServer(ThreadingHTTPServer):
    daemon_threads=False  # Join request threads before unmapping weights.

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def response(self,status,obj):
        body=compact(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self,code,why):
        self.response(code,{'error':{'message':why,'type':'dearqwen_error','code':code}})

    def authorized(self):
        provided=self.headers.get('Authorization','').encode()
        if not hmac.compare_digest(provided,b'Bearer '+self.server.key.encode()):
            self.error(401,'API key required')
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if self.path=='/v1/models':
            self.response(200,{'object':'list','data':[{'id':MODEL,'object':'model','owned_by':'local'}]})
        elif self.path=='/health':
            self.response(200,{'status':'busy' if LOCK.locked() else 'ok'})
        else:
            self.error(404,'unknown endpoint')

    def do_POST(self):
        if not self.authorized():
            return
        if self.path!='/v1/chat/completions':
            return self.error(404,'unknown endpoint')
        if not LOCK.acquire(blocking=False):
            return self.error(429,'one generation at a time')
        self.streaming=False
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=1048576:
                return self.error(413,'expected a JSON body up to 1 MiB')
            data=json.loads(self.rfile.read(n))
            if data.get('model')!=MODEL:
                return self.error(404,'unknown model')
            self.chat(data)
        except (BrokenPipeError,ConnectionResetError,TimeoutError):
            return
        except (ValueError,TypeError,KeyError,AttributeError,RuntimeError) as e:
            if self.streaming:
                self.event({'error':{'message':str(e)}})
                self.event(None)
            else:
                self.error(500 if isinstance(e,RuntimeError) else 400,str(e))
        finally:
            LOCK.release()

    def event(self,data):
        self.wfile.write(('data: '+('[DONE]' if data is None else compact(data))+'\n\n').encode())
        self.wfile.flush()

    def chat(self,data):
        tok,engine=self.server.tokenizer,self.server.engine
        tools=data.get('tools') or []
        if data.get('tool_choice')=='none':
            tools=[]
        ids=tok.encode(prompt(data['messages'],tools))
        if not ids or len(ids)>=engine.ctx:
            raise ValueError(f'prompt {len(ids)} tokens, context {engine.ctx}')
        budget=min(int(data.get('max_completion_tokens') or data.get('max_tokens',512)),engine.ctx-len(ids))
        if budget<1:
            raise ValueError('invalid max_tokens')
        meta={'id':'chatcmpl-'+secrets.token_hex(10),'model':MODEL,'created':int(time.time())}
        def chunk(delta,finish=None):
            self.event(dict(meta,object='chat.completion.chunk',choices=[{'index':0,'delta':delta,'finish_reason':finish}]))
        session=self.server.session
        start=session.begin(ids)
        if data.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.streaming=True
            chunk({'role':'assistant'})
        last=time.monotonic()
        nxt=session.prediction
        for i in range(start,len(ids)):
            nxt=session.push(ids[i],i==len(ids)-1)
            if self.streaming and time.monotonic()-last>10:
                self.wfile.write(b': prefill\n\n')
                last=time.monotonic()
        decoder=codecs.getincrementaldecoder('utf8')('replace')
        text,reason='', 'length'
        for i in range(budget):
            if nxt in tok.stop:
                reason='stop'
                break
            piece=decoder.decode(tok.raw[nxt])
            text+=piece
            if self.streaming and piece and not tools:
                chunk({'content':piece})
            if i+1<budget:
                nxt=session.push(nxt)
        tail=decoder.decode(b'',final=True)
        text+=tail
        calls=[]
        if tools:
            text,calls=parse_calls(text,tools)
            if calls:
                reason='tool_calls'
        msg={'role':'assistant','content':text}
        if calls:
            msg['tool_calls']=calls
        if self.streaming:
            if text and tools:
                chunk({'content':text})
            elif tail and not tools:
                chunk({'content':tail})
            for j,call in enumerate(calls):
                chunk({'tool_calls':[dict(call,index=j)]})
            chunk({},reason)
            self.event(None)
        else:
            usage={'prompt_tokens':len(ids),'completion_tokens':i+1,'total_tokens':len(ids)+i+1}
            self.response(200,dict(meta,object='chat.completion',usage=usage,
                          choices=[{'index':0,'message':msg,'finish_reason':reason}]))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['serve','config','check','key','bench'])
    parser.add_argument('--dir',type=Path,default=HOME/'model')
    parser.add_argument('--host',type=address,default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8080)
    parser.add_argument('--ctx',type=int,default=4096)
    parser.add_argument('--backend',choices=['auto','cpu','gpu','npu','hybrid'],default='auto')
    parser.add_argument('--threads',type=int,default=0)
    args=parser.parse_args()
    if args.command=='config':
        print(json.dumps(provider(args.host,args.port,args.ctx),indent=2))
        return
    if args.command=='key':
        print(api_key())
        return
    tokenizer=Tokenizer(args.dir/'tokenizer.json')
    engine=Engine(args.dir,args.ctx,args.backend,args.threads)
    try:
        # Force every layer and lm_head to run before advertising readiness.
        t=time.monotonic()
        token=engine.step(tokenizer.extra['<|im_start|>'])
        print(f'First step: {time.monotonic()-t:.2f}s, predicted token {token}',file=sys.stderr)
        engine.reset()
        if args.command=='bench':
            ids=tokenizer.encode(prompt([{'role':'user','content':'2 + 2 = ?'}],[]))
            start=time.monotonic()
            for i,idx in enumerate(ids):
                token=engine.step(idx,i==len(ids)-1)
            elapsed=time.monotonic()-start
            print(f'Prefill {len(ids)} tokens in {elapsed:.2f}s ({len(ids)/elapsed:.2f} tok/s)')
            start=time.monotonic()
            answer=[]
            for _ in range(16):
                if token in tokenizer.stop:
                    break
                answer.append(tokenizer.raw[token])
                token=engine.step(token)
            elapsed=time.monotonic()-start
            print(f'Decode {len(answer)} tokens in {elapsed:.2f}s ({len(answer)/elapsed:.2f} tok/s)')
            print('Answer:',repr(b''.join(answer).decode('utf8','replace')))
        if args.command=='serve':
            with LocalServer((args.host,args.port),Handler) as http:
                http.key,http.engine,http.tokenizer=api_key(),engine,tokenizer
                http.session=Session(engine)
                print(f'http://{args.host}:{args.port}/v1',flush=True)
                http.serve_forever()
    finally:
        engine.close()

if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
