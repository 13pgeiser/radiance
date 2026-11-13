#!/usr/bin/env python3
import json,sys,os
p=os.path.dirname(os.path.abspath(__file__))+'/results/ledger.jsonl'; want=sys.argv[1:]
c='name startup cold fresh  step  res promo  strMB repeat rstep samp  code conf t16 t128 t512 t2k t8k faults'.split()
print(' '.join(f'{x:>7}' for x in c))
for l in open(p):
    d=json.loads(l)
    if want and d['name'] not in want: continue
    if not d.get('ok'): print(d['name'],'FAILED',d.get('error','')[-200:].replace('\n',' | ')); continue
    t=d.get('ttft') or {}
    v=[d['name'][:14],d.get('startup_s'),d.get('cold_tps'),d.get('fresh_tps'),d.get('fresh_step'),d.get('fresh_res'),d.get('fresh_promo'),d.get('fresh_stream'),d.get('repeat_tps'),d.get('repeat_step'),d.get('sampled_tps'),d.get('code_tps'),d.get('config_tps'),t.get('16'),t.get('128'),t.get('512'),t.get('2048'),t.get('8192'),d.get('gpu_faults')]
    print(' '.join(f'{str(x):>7}' for x in v))
