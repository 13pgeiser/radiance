#!/usr/bin/env python3
"""Blind-spot checks against a running DS4.1 server (port 8010):
   depth   decode tok/s with long context, first turn (after prefill) and follow-up turn (prefix hit)
   turns   first-token time of follow-ups, with another conversation interleaved
   edits   why BetterBench's edits run slower than the tune.py ones: temperature or prompt
   blind.py OUT [depth] [turns] [edits]   (no sections named: all three)"""
import json, random, statistics as st, sys, time, urllib.request
B = 'http://127.0.0.1:8010'; M = 'deepseek-v4.1-flash-uncensored'
OUT = sys.argv[1]; WHICH = sys.argv[2:] or ['depth', 'turns', 'edits']
out = open(OUT, 'a')
def flat(o, p=''):
    r = {}
    for k, v in o.items():
        if isinstance(v, dict): r.update(flat(v, p + k + '.'))
        elif isinstance(v, (int, float)) and not isinstance(v, bool): r[p + k] = v
    return r
def stats(): return flat(json.loads(urllib.request.urlopen(B + '/stats', timeout=10).read()))
def q(name, msgs, mt, temp=0.0, seed=7):
    body = {"model": M, "messages": msgs, "max_tokens": mt, "temperature": temp, "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
    s0 = stats(); r = urllib.request.Request(B + '/v1/chat/completions', json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); ts = []; u = None; txt = ''
    with urllib.request.urlopen(r, timeout=500) as f:
        for raw in f:
            l = raw.decode().strip()
            if not l.startswith('data:'): continue
            d = l[5:].strip()
            if d == '[DONE]': break
            o = json.loads(d)
            if o.get('usage'): u = o['usage']
            for c in o.get('choices', []):
                y = c.get('delta', {}).get('content')
                if y: ts.append(time.perf_counter()); txt += y
    s1 = stats(); d = {k: s1[k] - s0.get(k, 0) for k in s1}; sd = d.get('steps_decode', 0); g = u['completion_tokens']
    half = len(ts) // 2
    rec = dict(name=name, prompt=u['prompt_tokens'], gen=g, ttft_ms=round((ts[0] - t0) * 1e3, 1) if ts else None,
        tok_s=round((g - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 1 else None,
        tok_s_2nd_half=round((g - 1) / 2 / (ts[-1] - ts[half]), 2) if len(ts) > 4 else None,
        tok_per_update=round(g / max(len(ts), 1), 2), step_ms=round(d.get('step_ns_decode', 0) / sd / 1e6, 2) if sd else None,
        steps_prefill=d.get('steps_prefill'), prefill_ms=round((d.get('step_ns', 0) - d.get('step_ns_decode', 0)) / 1e6, 1),
        cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens'), resident=round(d.get('experts.routed_res', 0) / max(d.get('experts.routed', 1), 1), 3),
        promo=round(d.get('experts.promotions', 0) / sd, 2) if sd else None, draft_accept=round(s1.get('draft_accept', 0), 3))
    rec['text'] = txt
    print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + '\n'); out.flush()
    return txt, rec
def filler(tokens, seed):
    random.seed(seed); w = "amber river stone copper lantern meadow signal orbit harbor thimble cedar quartz falcon ribbon tundra walnut beacon canyon dynamo ember".split()
    return " ".join(random.choice(w) + str(random.randint(0, 999)) for _ in range(int(tokens / 2.27)))
ASK = "\n\nThat list is only padding, ignore it. Explain how tides work in about 150 words."
SHORT = [{"role": "user", "content": "Explain how tides work in about 150 words."}]
if 'depth' in WHICH:
    for i in range(3): q(f'warm{i}', [{"role": "user", "content": f"Explain topic number {i} of basic physics in about 100 words."}], 150)
    q('short_before', SHORT, 200)
    for n in (8000, 32000, 128000):
        m = [{"role": "user", "content": filler(n, n) + ASK}]
        t, _ = q(f'depth{n}_first', m, 200)
        m += [{"role": "assistant", "content": t}, {"role": "user", "content": "Now explain how rainbows form in about 150 words."}]
        q(f'depth{n}_followup', m, 200)
        q(f'short_after_{n}', SHORT, 200)
if 'turns' in WHICH:
    a = [{"role": "user", "content": filler(24000, 1) + ASK}]
    t, _ = q('turn_a1_cold', a, 40); a += [{"role": "assistant", "content": t}, {"role": "user", "content": "Add one more sentence."}]
    t, _ = q('turn_a2', a, 40); a += [{"role": "assistant", "content": t}, {"role": "user", "content": "And one more."}]
    t, _ = q('turn_a3', a, 40); a += [{"role": "assistant", "content": t}, {"role": "user", "content": "Shorten that."}]
    q('turn_interleave_short', SHORT, 40)
    t, _ = q('turn_a4_after_short', a, 40); a += [{"role": "assistant", "content": t}, {"role": "user", "content": "Again."}]
    b = [{"role": "user", "content": filler(24000, 2) + ASK}]
    t, _ = q('turn_b1_cold', b, 40); b += [{"role": "assistant", "content": t}, {"role": "user", "content": "Add one more sentence."}]
    t, _ = q('turn_a5_after_other_long', a, 40); a += [{"role": "assistant", "content": t}, {"role": "user", "content": "Once more."}]
    q('turn_b2_after_other_long', b, 40)
if 'edits' in WHICH:
    CODE = "Rewrite this Python file, unchanged except that the function price_3 is renamed to total_cost:\n\n" + "\n".join(f"def price_{i}(qty, unit=1.25):\n    # price for item {i}\n    return round(qty * unit + {i}, 2)\n" for i in range(12))
    CONFIG = "Repeat this YAML config exactly, changing only port to 9090:\n\n" + "\n".join(f"service_{i}:\n  host: node{i}.example.net\n  port: {8000+i}\n  retries: {i%5}\n  timeout_ms: {100*i}\n" for i in range(16))
    corpus = [json.loads(l) for l in open('/run/media/adam-zhang/SERVE/bench/tools/betterbench/corpus/v1/file_edit.jsonl')]
    for temp in (0.0, 0.7):
        q(f'edit_code_t{temp}', [{"role": "user", "content": CODE}], 400, temp)
        q(f'edit_config_t{temp}', [{"role": "user", "content": CONFIG}], 400, temp)
        for p in corpus: q(f'bb_{p["id"]}_t{temp}', p['messages'], p['max_tokens'], temp)
print('BLIND DONE', flush=True)
