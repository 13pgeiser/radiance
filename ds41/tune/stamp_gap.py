import csv,sys,re,collections
sys.path.insert(0,'.')
def short(k):
    m=re.search(r'r4d_([a-z0-9_]+?)_kernel|N_\d+([a-z0-9_]+?)_kernel|_Z\d+([a-z0-9_]+)',k); s=next((g for g in (m.groups() if m else ()) if g),k[:40]); return s[:34]
def an(p):
    P=collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        try:
            if int(r['records'])==1472: P[int(r['pass'])].append((int(r['seq']),int(r['start_ns']),int(r['end_ns']),r['kernel'],r['ordered'],r['chained']))
        except: pass
    Gk=collections.Counter(); Gs=collections.Counter(); n=0; hist=collections.Counter(); bigk=collections.Counter()
    for v in P.values():
        if len(v)<1400: continue
        n+=1; v.sort(key=lambda x:x[1]); e=v[0][2]
        for q in v[1:]:
            g=q[1]-e
            if g>0:
                Gk[short(q[3])]+=g; Gs[q[0]]+=g; hist[min(int(g/1000/50),20)]+=1
                if g>200000: bigk[short(q[3])]+=1
            e=max(e,q[2])
    print(p.split('/')[-1],n,'passes; idle ms/pass before each kernel:')
    for k,t in Gk.most_common(10): print(f'   {k:34s} {t/n/1e6:7.3f}')
    print('   gaps by 50us bin (count/pass):',{k*50:round(c/n,2) for k,c in sorted(hist.items())})
    print('   top seq:',[(s,round(t/n/1e6,3)) for s,t in Gs.most_common(8)])
for p in sys.argv[1:]: an(p)
