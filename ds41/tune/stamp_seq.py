import csv,sys,re,collections,statistics as st
def short(k):
    m=re.search(r'r4d_([a-z0-9_]+?)_kernel|N_\d+([a-z0-9_]+?)_kernel|_Z\d+([a-z0-9_]+)',k); s=next((g for g in (m.groups() if m else ()) if g),k[:30]); return s[:30]
P=collections.defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    try:
        if int(r['records'])==1472: P[int(r['pass'])][int(r['seq'])]=(int(r['start_ns']),int(r['end_ns']),r['kernel'],r['ordered'],r['chained'])
    except: pass
P={k:v for k,v in P.items() if len(v)>=1400}
n=len(P); seqs=sorted(next(iter(P.values())))
# one layer's sequence (seq 1130..1180 in time order), median duration and start offset from previous end
a,b=int(sys.argv[2]),int(sys.argv[3])
print('seq  kernel  ordered chained  dur_us  start_after_prev_start_us  gap_after_prev_end_us')
prev=None
for s in range(a,b):
    D=[];G=[];O=[];k=None;ord_=None;ch=None
    for v in P.values():
        if s in v and s-1 in v:
            x=v[s];y=v[s-1];D.append((x[1]-x[0])/1e3);G.append((x[0]-y[1])/1e3);O.append((x[0]-y[0])/1e3);k=x[2];ord_=x[3];ch=x[4]
    if k: print(f'{s:5d} {short(k):30s} {ord_} {ch} {st.median(D):8.1f} {st.median(O):8.1f} {st.median(G):8.1f}')
# critical view: wall covered by each kernel not overlapped by any other
from collections import Counter
sole=Counter(); cnt=Counter(); wall=[]
for v in P.values():
    ev=sorted(v.values())
    wall.append((max(e[1] for e in ev)-ev[0][0])/1e6)
    cur_end=ev[0][0]
    for i,e in enumerate(ev):
        nxt=ev[i+1][0] if i+1<len(ev) else e[1]
        vis=max(0,min(e[1],nxt)-max(e[0],cur_end))
        sole[short(e[2])]+=vis; cnt[short(e[2])]+=1
        cur_end=max(cur_end,e[1])
print('wall',round(st.median(wall),2),'ms; time when this kernel was newest running (exclusive-ish), ms/pass:')
for k,t in sole.most_common(12): print(f'  {k:30s} {t/n/1e6:7.3f}  ({cnt[k]/n:.0f}/pass)')
