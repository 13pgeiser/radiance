#!/usr/bin/env python3
"""Which of radiance's threads take the page faults and CPU while it serves: waits for the server, then samples
/proc/PID/task over SECONDS of whatever the workload is doing.   thread_flt.py SECONDS [DELAY]"""
import os, subprocess as sp, sys, time, urllib.request
secs = float(sys.argv[1]); delay = float(sys.argv[2]) if len(sys.argv) > 2 else 0
while True:
    try:
        if 'ok' in urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=2).read().decode(): break
    except Exception: pass
    time.sleep(1)
time.sleep(delay)
pid = int(sp.check_output(['pgrep', '-x', 'radiance']).split()[0]); hz = os.sysconf('SC_CLK_TCK')
def snap():
    o = {}
    for t in os.listdir(f'/proc/{pid}/task'):
        try:
            s = open(f'/proc/{pid}/task/{t}/stat').read(); f = s[s.rindex(')') + 2:].split()
            o[t] = (s[s.index('(') + 1:s.rindex(')')], int(f[7]), int(f[9]), int(f[11]), int(f[12]), int(f[36]))
        except OSError: pass
    return o
a = snap(); time.sleep(secs); b = snap()
rows = []
for t, x in b.items():
    y = a.get(t, (x[0], 0, 0, 0, 0, 0))
    rows.append((x[1] - y[1], x[2] - y[2], (x[3] - y[3]) / hz, (x[4] - y[4]) / hz, x[0], t, x[5]))
print(f'over {secs:.0f} s: minflt majflt user_s sys_s name tid lastcpu')
for r in sorted(rows, key=lambda r: -(r[0] + r[2] * 1000 + r[3] * 1000))[:12]:
    print(f'{r[0]:>8} {r[1]:>6} {r[2]:>6.2f} {r[3]:>6.2f} {r[4]:<18} {r[5]} {r[6]}')
print('total minflt', sum(r[0] for r in rows), 'threads', len(rows))
