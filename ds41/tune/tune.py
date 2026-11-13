#!/usr/bin/env python3
"""One tuning run for DS4.1: restart ds41/serve-ds41.sh with extra flags, run a fixed workload, append a line to results/ledger.jsonl.
   tune.py NAME [--tree T] [--env K=V ...] [--no-work] [--prep-cache GIB] [-- radiance flags]"""
import json,os,re,statistics as st,subprocess as sp,sys,time,urllib.request
HERE=os.path.dirname(os.path.abspath(__file__)); RES=HERE+'/results'; ROOT=os.path.dirname(os.path.dirname(HERE))
B='http://127.0.0.1:8010'; M='deepseek-v4.1-flash-uncensored'; UNIT='radiance-ds41'
args=sys.argv[1:]; extra=[]
if '--' in args: i=args.index('--'); extra=args[i+1:]; args=args[:i]
name=args.pop(0); envs=[]; tree=None; cpus=None; work=True; prep=0; attach=False; evict=False; pressure=False
while args:
    a=args.pop(0)
    if a=='--env': envs.append(args.pop(0))
    elif a=='--tree': tree=args.pop(0)
    elif a=='--cpus': cpus=args.pop(0)
    elif a=='--no-work': work=False
    elif a=='--attach': attach=True
    elif a=='--evict': evict=True
    elif a=='--pressure': pressure=True
    elif a=='--prep-cache': prep=float(args.pop(0))
    else: sys.exit('bad arg '+a)
MODEL=os.environ.get('MODEL','/run/media/adam-zhang/SERVE/models/hf/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad/deepseek-v4.1-flash-1017-uncensored.rad')
os.makedirs(RES,exist_ok=True)
def get(p,t=10): return urllib.request.urlopen(B+p,timeout=t).read().decode()
def flat(o,p=''):
    r={}
    for k,v in o.items():
        if isinstance(v,dict): r.update(flat(v,p+k+'.'))
        elif isinstance(v,(int,float)) and not isinstance(v,bool): r[p+k]=v
    return r
def stats(): return flat(json.loads(get('/stats')))
def meminfo():
    d={l.split(':')[0]:int(l.split()[1])/1048576 for l in open('/proc/meminfo')}
    return {k:round(d[k],1) for k in ('MemFree','Cached','MemAvailable')}
def vram(): return [int(open(f'/sys/class/drm/{c}/device/mem_info_vram_used').read())//1048576 for c in('card1','card2')]
def stop():
    sp.run(['systemctl','--user','stop',UNIT],capture_output=True); t=time.time()
    while max(vram())>600 and time.time()-t<90: time.sleep(1)
def start():
    log=f'{RES}/{name}.log'; open(log,'w').close()
    cmd=['systemd-run','--user',f'--unit={UNIT}','--collect',f'-pStandardOutput=append:{log}',f'-pStandardError=append:{log}']
    if cpus: cmd.append('-pCPUAffinity='+cpus.replace(',',' '))
    for e in envs: cmd.append('--setenv='+e)
    if tree: cmd.append('--setenv=TREE='+tree)
    cmd+=[ROOT+'/ds41/serve-ds41.sh']+extra
    sp.run(cmd,check=True,capture_output=True)
    return log
def ready(log,limit=900):
    t0=time.time()
    while time.time()-t0<limit:
        r=sp.run(['systemctl','--user','is-active',UNIT],capture_output=True,text=True).stdout.strip()
        if r not in('active','activating'): return None
        try:
            if 'ok' in get('/health',3).lower() or 'ready' in get('/health',3).lower(): return time.time()-t0
        except Exception: pass
        time.sleep(1)
    return None
def pio():
    pid=int(sp.check_output(['pgrep','-x','radiance']).split()[0]); z=open(f'/proc/{pid}/stat').read(); f=z[z.rindex(')')+2:].split(); io={l.split(':')[0]:int(l.split()[1]) for l in open(f'/proc/{pid}/io')}
    return int(f[7]),int(f[9]),io['read_bytes']
def q(nm,msgs,mt,temp=0.0,**x):
    body={"model":M,"messages":msgs,"max_tokens":mt,"temperature":temp,"stream":True,"stream_options":{"include_usage":True}}; body.update(x)
    p0=pio(); s0=stats(); r=urllib.request.Request(B+'/v1/chat/completions',json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.perf_counter(); first=last=None; u=None; nd=0; txt=''
    with urllib.request.urlopen(r,timeout=300) as f:
        for raw in f:
            l=raw.decode().strip()
            if not l.startswith('data:'): continue
            d=l[5:].strip()
            if d=='[DONE]': break
            o=json.loads(d)
            if o.get('usage'): u=o['usage']
            for c in o.get('choices',[]):
                y=c.get('delta',{}).get('content')
                if y:
                    last=time.perf_counter(); nd+=1; txt+=y
                    if first is None: first=last
    t1=time.perf_counter(); s1=stats(); p1=pio(); d={k:s1[k]-s0.get(k,0) for k in s1}
    sd=d.get('steps_decode',0); g=u['completion_tokens']; per=lambda k,sc=1:round(d.get(k,0)/sd/sc,3) if sd else None
    return dict(name=nm,prompt=u['prompt_tokens'],gen=g,ttft_ms=round(((first or t1)-t0)*1e3,1),tok_s=round((g-1)/(last-first),2) if nd>1 and last>first else None,
      wall_s=round(t1-t0,2),step_ms=per('step_ns_decode',1e6),steps=sd,prefill_ms=round((d.get('step_ns',0)-d.get('step_ns_decode',0))/1e6,1),
      stream_mb=per('link.stream_bytes',1e6),h2d_mb=per('link.h2d_bytes',1e6),d2h_mb=per('link.d2h_bytes',1e6),minflt=round((p1[0]-p0[0])/max(sd,1),1),majflt=round((p1[1]-p0[1])/max(sd,1),2),rmb=round((p1[2]-p0[2])/1e6/max(sd,1),3),promo=per('experts.promotions'),demo=per('experts.demotions'),
      resident=round(d.get('experts.routed_res',0)/max(d.get('experts.routed',1),1),3),text_hash=hash(txt)&0xffffffff if False else __import__('zlib').crc32(txt.encode()))
TOPICS=["how bees build wax combs","the chemistry of sourdough","tidal power generation","the history of the printing press","how GPS satellites keep time","medieval castle sieges","how vaccines train immunity","Rust ownership and borrowing"]
CODE="Rewrite this Python file, unchanged except that the function price_3 is renamed to total_cost:\n\n"+"\n".join(f"def price_{i}(qty, unit=1.25):\n    # price for item {i}\n    return round(qty * unit + {i}, 2)\n" for i in range(12))
CONFIG="Repeat this YAML config exactly, changing only port to 9090:\n\n"+"\n".join(f"service_{i}:\n  host: node{i}.example.net\n  port: {8000+i}\n  retries: {i%5}\n  timeout_ms: {100*i}\n" for i in range(16))
import random
def filler(n,seed):
    random.seed(seed); w="amber river stone copper lantern meadow signal orbit harbor thimble cedar quartz falcon ribbon tundra walnut beacon canyon dynamo ember".split()
    return " ".join(random.choice(w)+str(random.randint(0,999)) for _ in range(n))
def workload(out):
    rows=[]
    def add(r): rows.append(r); out.write(json.dumps(r)+'\n'); out.flush()
    for t in TOPICS: add(q('fresh',[{"role":"user","content":f"Explain {t} in about 200 words."}],300))
    rp=[{"role":"user","content":f"Explain {TOPICS[-1]} in about 200 words."}]
    for i in range(2): add(q('repeat',rp,300))
    add(q('t0.7',[{"role":"user","content":"Describe the water cycle for a curious child in about 150 words."}],200,temp=0.7,seed=7))
    add(q('code',[{"role":"user","content":CODE}],400)); add(q('config',[{"role":"user","content":CONFIG}],400))
    for n in (16,64,128,256,512,1024,2048,4096,8192): add(q(f'prefill{n}',[{"role":"user","content":filler(int(n/2.6),n*31)}],2))
    return rows
def summ(rows):
    f=[r for r in rows if r['name']=='fresh']; pick=lambda nm:[r for r in rows if r['name']==nm]
    mean=lambda rs,k:round(st.mean(r[k] for r in rs if r[k] is not None),2) if rs else None
    tok=lambda rs:round(sum(r['gen']-1 for r in rs)/sum((r['gen']-1)/r['tok_s'] for r in rs if r['tok_s']),2) if rs else None
    s=dict(cold_tps=f[0]['tok_s'],cold_step=f[0]['step_ms'],fresh_tps=tok(f[2:]),fresh_step=mean(f[2:],'step_ms'),fresh_res=mean(f[2:],'resident'),fresh_promo=mean(f[2:],'promo'),fresh_stream=mean(f[2:],'stream_mb'),fresh_rmb=mean(f[2:],'rmb'),fresh_minflt=mean(f[2:],'minflt'),fresh_majflt=mean(f[2:],'majflt'),
      repeat_tps=pick('repeat')[-1]['tok_s'],repeat_step=pick('repeat')[-1]['step_ms'],repeat_res=pick('repeat')[-1]['resident'],sampled_tps=pick('t0.7')[0]['tok_s'],code_tps=pick('code')[0]['tok_s'],config_tps=pick('config')[0]['tok_s'],
      ttft={r['name'][7:]:r['ttft_ms'] for r in rows if r['name'].startswith('prefill')},short_ttft=f[0]['ttft_ms'],hash=__import__('zlib').crc32(json.dumps([r['text_hash'] for r in rows if r['name'] in('fresh','code','config')]).encode()))
    return s
def now(): return time.strftime('%-I:%M:%S %p')
if not attach: stop()
mem0=meminfo()
if prep:
    fd=os.open(MODEL,os.O_RDONLY); left=int(prep*2**30); off=2**36
    while left>0:
        c=os.pread(fd,1<<26,off%(2**37)+2**35) if False else os.pread(fd,1<<26,off)
        off+=len(c); left-=len(c)
    os.close(fd); print('after prep',meminfo(),flush=True); mem0=meminfo()
if evict:
    fd=os.open(MODEL,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd); time.sleep(1); mem0=meminfo(); print('after evict',mem0,flush=True)
if pressure:
    import mmap
    z=int(meminfo()['MemAvailable']-2)<<30; b=mmap.mmap(-1,z,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS|0x8000); b.close(); mem0=meminfo(); print('after pressure',mem0,flush=True)
t0=time.time(); log=(f'{RES}/{name}.log' if attach else start()); rs=ready(log); wall=None if rs is None else round(rs,1)
if rs is None:
    tail=open(log,errors='replace').read()[-1500:]; rec=dict(name=name,at=now(),ok=False,flags=extra,envs=envs,tree=tree,mem0=mem0,error=tail); print(json.dumps(rec)); open(RES+'/ledger.jsonl','a').write(json.dumps(rec)+'\n'); stop(); sys.exit(2)
st0=stats(); rec=dict(name=name,at=now(),ok=True,flags=extra,envs=envs,tree=tree,mem0=mem0,startup_s=st0.get('startup_s'),ready_wall=wall)
if work:
    with open(f'{RES}/{name}.jsonl','w') as o: rows=workload(o)
    rec.update(summ(rows))
    kerr=sp.run("journalctl -k --since '-6 min' --no-pager | grep -ciE 'gpu reset|ring .* timeout|gpu fault|amdgpu.*fault'",shell=True,capture_output=True,text=True).stdout.strip(); rec['gpu_faults']=int(kerr or 0)
    tail=[l for l in open(log,errors='replace') if re.match(r'^[EW]\[?\d*\]? ',l)][-3:]; rec['warn_tail']=[l[:140] for l in tail]
open(RES+'/ledger.jsonl','a').write(json.dumps(rec)+'\n'); print(json.dumps(rec))
