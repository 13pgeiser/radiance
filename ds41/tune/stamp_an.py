#!/usr/bin/env python3
import csv,sys,re,collections,statistics as st
def short(k):
    m=re.search(r'r4d_([a-z0-9_]+?)_kernel|N_\d+([a-z0-9_]+?)_kernel|_Z\d+([a-z0-9_]+)',k); s=next((g for g in (m.groups() if m else ()) if g),k[:40]); return s[:44]
def load(p):
    P=collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        try: P[(int(r['pass']),int(r['records']))].append((int(r['start_ns']),int(r['end_ns']),r['kernel'],int(r['queue'])))
        except: pass
    return P
def an(p,topn=22):
    P=load(p); recs=collections.Counter(k[1] for k in P); print(p.split('/')[-1],'pass sizes',recs.most_common(4))
    R=recs.most_common(1)[0][0]; rows=[v for k,v in P.items() if k[1]==R and len(v)>=R*0.95]
    W=[];B=[];G=[];KT=collections.Counter();KN=collections.Counter(); Q=collections.Counter()
    for v in rows:
        v=sorted(v); w=v[-1][1]-v[0][0]; W.append(w/1e6)
        # union of busy, sum busy
        u=0;e=v[0][0]
        for s,t,k,q in v:
            if s>e: u+=s-e
            e=max(e,t); KT[short(k)]+=t-s; KN[short(k)]+=1; Q[q]+=1
        G.append(u/1e6); B.append(sum(t-s for s,t,_,_ in v)/1e6)
    n=len(rows); print(f' {n} passes of {R} dispatches: wall med {st.median(W):.2f} p90 {sorted(W)[int(n*.9)]:.2f} ms | sum of kernel time {st.median(B):.2f} ms | idle (no dispatch running) {st.median(G):.2f} ms | queues {dict(Q)}')
    tot=sum(KT.values())/n/1e6
    for k,t in KT.most_common(topn): print(f'  {k:44s} {KN[k]/n:7.1f}/pass {t/n/1e6:7.3f} ms {100*t/n/1e6/tot:5.1f}%  {t/KN[k]/1e3:8.2f} us/call')
    return rows
for p in sys.argv[1:]: an(p)
