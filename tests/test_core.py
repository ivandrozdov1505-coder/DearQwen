import http.client
import json
import random
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import re
from engine import Engine, primes, Weights, canonical, parse_model_spec
from server import Session,Handler,ThreadingHTTPServer,MODEL,provider,address
from chat import Tokenizer,parse_calls,prompt,byte_alphabet
from download import verified

def fixture(dir):
    # Four layers exercise PLE, Gated DeltaNet, GQA, QSA and routed experts.
    cfg=dict(hidden_size=64,hc_count=4,hc_lowrank=16,num_hidden_layers=4,
             num_experts_per_tok=2,linear_num_key_heads=4,linear_key_head_dim=16,
             num_attention_heads=2,num_key_value_heads=1,head_dim=32,
             eos_token_id=0,vocab_size=128,ngram_vocab_size_base=11)
    (dir/'config.json').write_text(json.dumps(cfg))
    rng=random.Random(137)
    header={}
    raw=bytearray()
    def put(k,dims,dtype,data):
        header['language_model.model.'+k]=dict(dtype=dtype,shape=dims,data_offsets=[len(raw),len(raw)+len(data)])
        raw.extend(data)
    def vec(k,n,d=0.01):
        put(k,[n],'F32',struct.pack('<f',d)*n)
    def mat(k,m,n,banks=1,bits=0):
        shape=[banks,m] if banks>1 else [m]
        if bits:
            put(k+'.weight',shape+[n*bits//32],'U32',rng.randbytes(banks*m*n*bits//8))
            for tag,v in [('scales',.05 if bits==2 else .001),('biases',-.075 if bits==2 else -.127)]:
                put(k+'.'+tag,shape+[n//64],'BF16',struct.pack('<f',v)[2:]*(banks*m*n//64))
        else:
            put(k+'.weight',shape+[n],'F32',b''.join(struct.pack('<f',rng.uniform(-.1,.1)) for _ in range(m*n*banks)))
    def hc(p,last=False):
        vec(p+'hc_norm.weight',256)
        mat(p+'input_mix_weight_down',16,256,bits=8)
        mat(p+'input_mix_weight_up',256,16)
        if not last:
            mat(p+'block_inject_weight',4,256)
    mat('embed_tokens',128,64,bits=8)
    mat('lm_head',128,64,bits=8)
    hc('hyper_connection_mixer.',True)
    p='layers.1.ple.'
    mat(p+'ple_embedding.ngram_embedding.0',sum(primes(11)),4)
    for name in ['norm_key','norm_query','norm_conv']:
        vec(p+name+'.weight',256)
    mat(p+'key_proj',256,64)
    mat(p+'value_proj',64,64)
    vec(p+'conv1d.weight',1024)
    for i in range(4):
        base=f'layers.{i}.'
        hc(base+'attn_hyper_connection.')
        hc(base+'mlp_hyper_connection.')
        if i==3:
            p=base+'self_attn.'
            for k,v in [('q',128),('k',32),('v',32),('o',64)]:
                mat(p+k+'_proj',v,64)
            for k in ('q','k'):
                vec(p+k+'_norm.weight',32)
                vec(p+'indexer.'+k+'_layernorm.weight',128)
            mat(p+'indexer.index_qk_proj',640,64)
        else:
            p=base+'linear_attn.'
            for k,v in [('qkv',256),('z',128),('a',8),('b',8)]:
                mat(p+'in_proj_'+k,v,64)
            mat(p+'out_proj',64,128)
            vec(p+'A_log',8)
            vec(p+'dt_bias',8)
            vec(p+'conv1d.weight',1024)
            vec(p+'norm.weight',16,1)
        p=base+'mlp.'
        mat(p+'gate',4,64)
        mat(p+'shared_expert_gate',1,64)
        for k in ('gate_proj','up_proj','down_proj'):
            mat(p+'shared_expert.'+k,64,64,bits=8)
            mat(p+'switch_mlp.'+k,64,64,banks=4,bits=2)
    h=json.dumps(header).encode()
    (dir/'tiny.safetensors').write_bytes(struct.pack('<Q',len(h))+h+raw)

class Core(unittest.TestCase):
    def test_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            fixture(d)
            e=Engine(d,4096,'auto',2,tiny=True)
            out=[e.step(i) for i in range(12)]
            self.assertGreater(len(set(out)),2)
            e.reset()
            self.assertEqual(out,[e.step(i) for i in range(12)])
            e.reset()
            for i in range(11):
                e.step(i,False)
            self.assertEqual(out[-1],e.step(11))
            self.assertRaises(RuntimeError,e.step,128)
            e.reset()
            for i in range(2051):
                e.step(i%128,False)
            self.assertIn(e.step(3),range(128))  # 513 complete groups, 512 selected.
            e.close()
            other=Engine(d,16,'cpu',1,tiny=True)
            self.assertEqual(out,[other.step(i) for i in range(12)])
            other.close()
            # Test batched prefill parity vs sequential step across all 4 layers (PLE, DeltaNet, GQA, MoE)
            pf=Engine(d,4096,'cpu',2,tiny=True)
            for seq_len in (1,3,4,7,12):
                pf.reset()
                pred=pf.prefill(list(range(seq_len)),True)
                self.assertEqual(pred,out[seq_len-1],f'prefill mismatch at len={seq_len}')
            # Test QSA boundary with batched prefill (>2048 tokens)
            pf.reset()
            pf.prefill([i%128 for i in range(2051)],False)
            self.assertIn(pf.step(3),range(128))
            # Test sampling determinism & stats JSON
            pf.reset()
            a1=pf.prefill([1,2,3],True,temperature=0.8,top_k=16,top_p=0.9,seed=42)
            pf.reset()
            a2=pf.prefill([1,2,3],True,temperature=0.8,top_k=16,top_p=0.9,seed=42)
            self.assertEqual(a1,a2)
            st=pf.stats()
            self.assertIn('backend',st)
            self.assertIn('cpu_isa',st)
            self.assertIn('ple_cache_hits',st)
            self.assertIn('kv_cache_mb',st)
            self.assertIn('snapshot_pos',st)
            self.assertIn('mem_pressure_events',st)
            # Test Engine NaN/Inf guards do not mutate pos
            pf.reset()
            self.assertEqual(pf.pos,0)
            self.assertRaises(ValueError,pf.step,1,temperature=float('nan'))
            self.assertRaises(ValueError,pf.prefill,[1,2],top_p=float('inf'))
            self.assertRaises(ValueError,pf.step,1,top_p=0.0)
            self.assertEqual(pf.pos,0)
            # Test prefix checkpoint save/restore parity (branch A vs branch B vs fresh engine)
            pf.reset()
            pf.prefill([1,2,3,4,5],True)
            self.assertEqual(pf.pos,5)
            snap_pos=pf.snapshot()
            self.assertEqual(snap_pos,5)
            self.assertEqual(pf.stats()['snapshot_pos'],5)
            branch_a=[pf.step(t) for t in (6,7,8)]
            self.assertEqual(pf.pos,8)
            self.assertEqual(pf.restore(),5)
            self.assertEqual(pf.pos,5)
            branch_b=[pf.step(t) for t in (9,10,11)]
            # Restore a second time to verify snapshot survives restore
            self.assertEqual(pf.restore(),5)
            self.assertEqual(branch_a,[pf.step(t) for t in (6,7,8)])
            # Fresh engine parity for branch B
            pf.reset()
            pf.prefill([1,2,3,4,5],True)
            fresh_b=[pf.step(t) for t in (9,10,11)]
            self.assertEqual(branch_b,fresh_b)
            # Test relieve_memory() and mem_pressure_events counter
            before_ev=pf.stats()['mem_pressure_events']
            self.assertGreaterEqual(pf.relieve_memory(),0)
            self.assertGreater(pf.stats()['mem_pressure_events'],before_ev)
            pf.close()
            with (d/'tiny.safetensors').open('r+b') as f:
                f.truncate(f.seek(0,2)-7)
            self.assertRaises(ValueError,Weights,d)

    def test_extensible_spec(self):
        ink={'model_type':'inkling2_mini','hidden_size':1024,'num_hidden_layers':24,
             'num_attention_heads':16,'num_key_value_heads':4,'head_dim':64,
             'vocab_size':64000,'rope_theta':1000000}
        spec=parse_model_spec(ink)
        self.assertEqual(spec['dims'][1],1) # hc_count=1 default
        self.assertEqual(spec['ple_layer_ids'],[])
        self.assertEqual(spec['rot'],64)

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'junk.safetensors'
            f.write_bytes(b'bad data')
            self.assertRaises(ValueError,Weights,Path(tmp))
            self.assertRaises(ValueError,verified,f,8,'0'*64)

    def test_names(self):
        self.assertEqual(canonical('language_model.model.layers.1.ple.ple_embedding.ngram_embedding.0.weight'),
                         'layers.1.ple.ngram_embedding.0.weight')

    def test_tokens(self):
        cfg={'model':{'type':'BPE','vocab':{ch:i for i,ch in byte_alphabet().items()}|{'hi':256},'merges':[['h','i']]},
             'added_tokens':[{'id':257,'content':'<|im_end|>'}],
             'pre_tokenizer':{'pretokenizers':[{'type':'Split','pattern':{'Regex':r'\S+|\s+'}}]}}
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',regex=re):
            f=Path(tmp)/'tokenizer.json'
            f.write_text(json.dumps(cfg))
            tok=Tokenizer(f)
            s='hi привет<|im_end|>'
            ids=tok.encode(s)
            self.assertEqual((ids[0],ids[-1]),(256,257))
            self.assertEqual(b''.join(tok.raw[i] for i in ids).decode(),s)

    def test_tools(self):
        tools=[{'type':'function','function':{'name':'check','parameters':{'properties':{'n':{'type':'integer'}}}}}]
        xml='<tool_call>\n<function=check>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>'
        text,calls=parse_calls(xml,tools)
        self.assertEqual(text,'')
        self.assertEqual(json.loads(calls[0]['function']['arguments']),{'n':2})
        self.assertIn(xml,prompt([{'role':'assistant','tool_calls':calls}],tools))
        self.assertEqual(parse_calls(xml,[]),(xml,[]))

class Mock:
    ctx=20
    stop={0}
    raw={2:b'ok'}
    def reset(self):
        pass
    def encode(self,text):
        return [1]
    def step(self,token,predict=True):
        return 2 if token==1 else 0

class SnapshotMock:
    ctx=20
    stop={0}
    raw={2:b'ok',3:b'hi'}
    def __init__(self):
        self.pos=0
        self._snap=None
        self.resets=0
        self.restores=0
        self.fail_on_step=None
    def reset(self):
        self.pos=0
        self._snap=None
        self.resets+=1
    def encode(self,text):
        return [1,2,3]
    def step(self,token,predict=True,**kw):
        if self.fail_on_step is not None and self.pos==self.fail_on_step:
            self.fail_on_step=None
            raise RuntimeError('simulated engine error')
        self.pos+=1
        return 2 if token==3 else 0
    def snapshot(self):
        self._snap=self.pos
        return self.pos
    def restore(self):
        if self._snap is None:
            return -1
        self.pos=self._snap
        self.restores+=1
        return self.pos

class API(unittest.TestCase):
    def test_exact_prefix(self):
        cache=Session(Mock())
        self.assertEqual(cache.begin([1]),0)
        cache.push(1)
        self.assertEqual(cache.begin([1,2]),1)
        self.assertEqual(cache.prediction,2)
        cache.push(2,False)
        self.assertEqual(cache.begin([1,2,3]),0)
        cache.push(1)
        self.assertEqual(cache.begin([3]),0)
        # Batched push_many
        cache.begin([])
        val=cache.push_many([1,2],True)
        self.assertEqual(cache.ids,[1,2])
        self.assertEqual(cache.prediction,val)
        # Prefix checkpointing: restore snapshot instead of full reset
        sm=SnapshotMock()
        sc=Session(sm)
        self.assertEqual(sc.begin([1,2,3]),0)
        sc.push_many([1,2],True)
        self.assertTrue(sc.snapshot())
        self.assertEqual(sc.snapshot_ids,[1,2])
        sc.push_many([3,4],True)
        resets_before=sm.resets
        # Diverged request still matches snapshot [1,2] -> restores instead of reset!
        self.assertEqual(sc.begin([1,2,5]),2)
        self.assertEqual(sm.resets,resets_before)
        self.assertEqual(sm.restores,1)
        self.assertEqual(sc.ids,[1,2])
        self.assertEqual(sm.pos,2)

    def test_config(self):
        self.assertRaises(ValueError,address,'0.0.0.0')
        self.assertRaises(ValueError,address,'8.8.8.8')
        cfg=provider('192.168.10.11',8080,4096)['providers']['dearqwen']
        self.assertEqual(cfg['settings']['baseURL'],'http://192.168.10.11:8080/v1')
        self.assertEqual(cfg['env'],['DEARQWEN_KEY'])

    def test_http(self):
        with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            server.key='test'
            server.engine=server.tokenizer=Mock()
            server.session=Session(server.engine)
            t=threading.Thread(target=server.serve_forever,daemon=True)
            t.start()
            try:
                def raw_post(body,key='test'):
                    c=http.client.HTTPConnection(*server.server_address,timeout=4)
                    c.request('POST','/v1/chat/completions',body,{'Authorization':'Bearer '+key})
                    r=c.getresponse()
                    return r.status,r.read().decode()
                def request(stream=False,key='test',model=MODEL,extra=None):
                    msg={'model':model,'messages':[{'role':'user','content':'Hi'}],'stream':stream}
                    if extra:
                        msg.update(extra)
                    return raw_post(json.dumps(msg),key)
                self.assertEqual(request(key='wrong')[0],401)
                self.assertEqual(json.loads(request()[1])['choices'][0]['message']['content'],'ok')
                # Model alias accepted for OpenCode
                self.assertEqual(request(model='dearqwen/'+MODEL)[0],200)
                s=request(True,extra={'stream_options':{'include_usage':True}})[1]
                self.assertIn('"content":"ok"',s)
                self.assertIn('"usage":',s)
                self.assertTrue(s.endswith('data: [DONE]\n\n'))
                # Strict request validation (HTTP 400)
                for bad_json in (
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"temperature":NaN}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"temperature":Infinity}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"temperature":-0.5}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"top_p":Infinity}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"top_p":NaN}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"top_p":0}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"max_tokens":-5}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"max_tokens":0}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"max_completion_tokens":0}',
                    '{"model":"'+MODEL+'","messages":"not-a-list"}',
                    '{"model":"'+MODEL+'","messages":[123]}',
                    '{"model":"'+MODEL+'","messages":[{"content":"missing-role"}]}',
                    '{"model":"'+MODEL+'","messages":[{"role":"user","content":"Hi"}],"tools":"bad"}',
                ):
                    st,body=raw_post(bad_json)
                    self.assertEqual(st,400,f'expected 400 for {bad_json}, got {st}: {body}')
                # Context overflow includes exact prompt/ctx counts
                old_ctx=server.engine.ctx
                server.engine.ctx=1
                try:
                    st,body=request()
                    self.assertEqual(st,400)
                    self.assertIn('1',body)
                    self.assertIn('context',body.lower())
                finally:
                    server.engine.ctx=old_ctx
                # /health endpoint
                c=http.client.HTTPConnection(*server.server_address,timeout=4)
                c.request('GET','/health',headers={'Authorization':'Bearer test'})
                r=c.getresponse()
                self.assertEqual(r.status,200)
                self.assertEqual(json.loads(r.read())['status'],'ok')
            finally:
                server.shutdown()
                t.join()

    def test_disconnect_and_error_recovery(self):
        sm=SnapshotMock()
        with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            server.key='test'
            server.engine=server.tokenizer=sm
            server.session=Session(sm)
            t=threading.Thread(target=server.serve_forever,daemon=True)
            t.start()
            try:
                def post(extra=None):
                    msg={'model':MODEL,'messages':[{'role':'user','content':'Hi'}]}
                    if extra:
                        msg.update(extra)
                    c=http.client.HTTPConnection(*server.server_address,timeout=4)
                    c.request('POST','/v1/chat/completions',json.dumps(msg),{'Authorization':'Bearer test'})
                    r=c.getresponse()
                    return r.status,r.read().decode()
                # Simulate mid-stream client disconnect via BrokenPipeError in Handler.event
                orig_event=Handler.event
                calls={'n':0}
                def flaky_event(self,data):
                    calls['n']+=1
                    if calls['n']==2:
                        raise BrokenPipeError('client closed')
                    return orig_event(self,data)
                with patch.object(Handler,'event',flaky_event):
                    try:
                        post({'stream':True})
                    except (http.client.HTTPException,OSError):
                        pass
                # Session.ids must stay synced with engine.pos after disconnect
                self.assertEqual(len(server.session.ids),sm.pos)
                # Next normal request returns exact valid response
                st,body=post()
                self.assertEqual(st,200)
                self.assertEqual(json.loads(body)['choices'][0]['message']['content'],'ok')
                self.assertEqual(len(server.session.ids),sm.pos)
                # Simulate mid-request RuntimeError during generation
                server.session._clear_all()
                sm.reset()
                sm.fail_on_step=1
                st,_=post()
                self.assertEqual(st,500)
                self.assertEqual(len(server.session.ids),sm.pos)
                # Recovery on subsequent request
                st,body=post()
                self.assertEqual(st,200)
                self.assertEqual(json.loads(body)['choices'][0]['message']['content'],'ok')
            finally:
                server.shutdown()
                t.join()
