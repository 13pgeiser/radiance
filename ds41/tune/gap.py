#!/usr/bin/env python3
"""Where a long cold prefill's wall time goes: poll /stats while one prompt prefills, print each chunk's wall time
   against the step time the server counted.   gap.py TOKENS"""
import json, random, sys, threading, time, urllib.request
B = 'http://127.0.0.1:8010'; M = 'deepseek-v4.1-flash-uncensored'; N = int(sys.argv[1])
def flat(o, p=''):
    r = {}
    for k, v in o.items():
        if isinstance(v, dict): r.update(flat(v, p + k + '.'))
        elif isinstance(v, (int, float)) and not isinstance(v, bool): r[p + k] = v
    return r
def stats(): return flat(json.loads(urllib.request.urlopen(B + '/stats', timeout=10).read()))
random.seed(time.time()); w = "amber river stone copper lantern meadow signal orbit harbor thimble cedar quartz falcon ribbon tundra walnut beacon canyon dynamo ember".split()
txt = " ".join(random.choice(w) + str(random.randint(0, 999999)) for _ in range(int(N / 2.8)))
rows = []; go = True
def poll():
    while go:
        t = time.perf_counter(); s = stats(); rows.append((t, s.get('steps_prefill', 0), s.get('step_ns', 0), s.get('experts.promotions', 0), s.get('link.stream_bytes', 0), s.get('link.h2d_bytes', 0), s.get('link.ssd_reads', 0), s.get('link.ssd_bytes', 0))); time.sleep(0.05)
th = threading.Thread(target=poll); th.start()
body = {"model": M, "messages": [{"role": "user", "content": txt}], "max_tokens": 2, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
t0 = time.perf_counter(); first = None; u = None
with urllib.request.urlopen(urllib.request.Request(B + '/v1/chat/completions', json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=500) as f:
    for raw in f:
        l = raw.decode().strip()
        if l.startswith('data:') and l[5:].strip() != '[DONE]':
            o = json.loads(l[5:])
            if o.get('usage'): u = o['usage']
            if first is None and any(c.get('delta', {}).get('content') for c in o.get('choices', [])): first = time.perf_counter()
go = False; th.join()
print(f"prompt {u['prompt_tokens']} first token {(first - t0) * 1e3:.0f} ms; first poll {(rows[0][0]-t0)*1e3:.0f} ms")
base = rows[0]; prev = rows[0]
print("chunk  wall_ms  step_ms  promos  stream_mb  h2d_mb  ssd_reads ssd_mb")
for r in rows[1:]:
    if r[1] != prev[1]:
        print(f"{r[1]-base[1]:>5}  {(r[0]-prev[0])*1e3:>7.0f}  {(r[2]-prev[2])/1e6:>7.0f}  {r[3]-prev[3]:>6.0f}  {(r[4]-prev[4])/1e6:>9.0f}  {(r[5]-prev[5])/1e6:>6.0f}  {r[6]-prev[6]:>9.0f} {(r[7]-prev[7])/1e6:>6.0f}")
        prev = r
print(f"total step_ms {(rows[-1][2]-base[2])/1e6:.0f}; tail after last chunk {(rows[-1][0]-prev[0])*1e3:.0f} ms")
