#!/usr/bin/env python3
# cpufreq.py <out.csv> [seconds]   sample every amd-pstate CPU frequency at 5 Hz (read-only, no root)
# cpufreq.py --summary <out.csv>   re-print the summary of an earlier sample
import glob, os, sys, time
pol = sorted(glob.glob("/sys/devices/system/cpu/cpufreq/policy*"),
             key=lambda p: int(p.rsplit("y", 1)[1]))
def rd(path, cast=int):
    try:
        with open(path) as f: return cast(f.read().split()[0])
    except OSError: return 0
def txt(path):
    try:
        with open(path) as f: return f.read().strip()
    except OSError: return "?"
def summary(path):
    rows, fmax = [], 0
    for line in open(path):
        if line.startswith("#"):
            if "max_khz" in line: fmax = int(line.split()[-1])
            continue
        if not line.startswith("MHz"): rows.append([float(v) for v in line.split()])
    flat = sorted(v for r in rows for v in r if v)
    if not flat: print("no samples"); return
    q = lambda x: flat[min(len(flat) - 1, int(x * len(flat)))] / 1000.0
    print("samples %d policies %d max %.2f p90 %.2f p50 %.2f min %.2f GHz  peak/max %d%%" %
          (len(rows), len(rows[0]), q(0.999), q(0.90), q(0.50), q(0.0),
           100.0 * q(0.999) / (fmax / 1e6) if fmax else 0))
if sys.argv[1] == "--summary":
    summary(sys.argv[2]); sys.exit(0)
out, secs = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
fmax = rd("/sys/devices/system/cpu/cpufreq/policy0/amd_pstate_max_freq") or 1
f = open(out, "w")
f.write("# governor %s epp %s max_khz %d\n" % (txt("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor"),
        txt("/sys/devices/system/cpu/cpufreq/policy0/energy_performance_preference"), fmax))
f.write("MHz " + " ".join(os.path.basename(p) for p in pol) + "\n"); f.flush()
t0 = time.time()
while time.time() - t0 < secs:
    f.write(" ".join("%.0f" % (rd(os.path.join(p, "cpuinfo_avg_freq")) / 1000.0) for p in pol) + "\n")
    f.flush(); time.sleep(0.2)
f.close(); summary(out)
