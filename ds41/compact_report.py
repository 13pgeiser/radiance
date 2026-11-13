#!/usr/bin/env python3
"""The standard header for a BetterBench results.html (2026-11-06): model file, engine and version,
host specs, BetterBench version, passes, temperature, power cap, TP. Every other chip moves to a
collapsed section, and every result card gets the same shape: what the number depends on, then what
it rests on. Reads results.json from beside the page.

    compact_report.py results.html    trim one report
    compact_report.py --host-specs    print this machine's specs, for a bench script's --note host_specs=

BetterBench itself stays unmodified, and results.json keeps every note. To get the original page
back: python3 -m betterbench.cli report results.json --html --out results.html
"""
import glob
import json
import os
import re
import statistics
import subprocess
import sys

KEEP = (  # (what a chip's text matches, what the header shows), in header order
    (r"model_file: (.+)", r"\1"),
    (r"server_engine: (\S+ \S+)(?: .*)?", r"\1"),
    (r"host_specs: (.+)", r"\1"),
    (r"\d+ passes/cat", None),
    (r"temp [\d.]+", None),
    (r"power_cap_w: (\d+)", r"\1 W cap"),
    (r"tp: (\d+)", r"TP\1"),
)
CHIP = re.compile(r'<span class="chip">(?:<span class="swatch"[^>]*></span>)?(.*?)</span>(?=<span class="chip">|$)')
BAR = re.compile(r'<div class="runbar">(.*?)</div>')
FULL = "  <details open>\n    <summary>Full numbers</summary>"
EYEBROW = re.compile(r'(<div class="eyebrow">)BetterBench [^·]*· ')
TILE = re.compile(r'<div class="tile">\s*<span class="label">(.*?)</span>\s*<span class="val">(.*?)</span>\s*<span class="sub">.*?</span>\s*</div>', re.S)


def host_specs():
    """CPU, usable RAM and the compute cards; an integrated GPU (under 8 GiB of VRAM) is left out."""
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    cpu = re.search(r"Model name:\s*(.+)", lscpu).group(1)
    cpu = re.sub(r"^AMD |\s+\d+-Core Processor$", "", cpu)
    kib = int(re.search(r"MemTotal:\s*(\d+)", open("/proc/meminfo").read()).group(1))
    cards = {}
    for dev in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            mib = int(open(f"{dev}/mem_info_vram_total").read()) // 1048576
        except OSError:
            continue
        if mib < 8192:
            continue
        out = subprocess.run(["lspci", "-mm", "-s", os.path.basename(os.path.realpath(dev))],
                             capture_output=True, text=True).stdout
        name = out.split('"')[5]
        name = re.search(r"\[(.+)\]", name).group(1) if "[" in name else name
        cards[(name, round(mib / 1024))] = cards.get((name, round(mib / 1024)), 0) + 1
    gpus = " + ".join(f"{n}x {name} {gib} GiB" for (name, gib), n in cards.items())
    return f"{cpu} · {round(kib / 1048576)} GiB RAM · {gpus}"


def cards(html, res):
    """Every result card gets the same shape: a one-line label, the value, and four labelled rows."""
    d = json.loads(re.search(r"^const D = (\{.*\});$", html, re.M).group(1))
    span = lambda a, fmt="{:,.1f}": f"{fmt.format(min(a))}–{fmt.format(max(a))}"
    cats, decode, ttft, p99 = d["cats"], d["decode"], d["ttft50"], d["updP99"]
    name_of = lambda a, pick: cats[a.index(pick(a))]
    # A category's prompt size comes from its runs.
    size = [statistics.median(p.get("prompt_tokens") or 0 for p in v) for v in res["single_stream"].values() if v]
    passes = ("Passes", f"{res['config']['runs_per_category']} each")
    conc, pre = d["conc"], d["pre"]

    def fill(m):
        label, val = m.group(1), m.group(2)
        if label == "Combined decode":
            rows = [("Range", f"{span(decode)} t/s"), ("Slowest", name_of(decode, min)), ("Fastest", name_of(decode, max)), passes]
        elif label == "Combined update p99":
            rows = [("Typical", f"{span(d['updP50'])} ms"), ("Worst", f"{max(p99):,.1f} ms"), ("Tok/update", span(d["tokPerUpd"], "{:.2f}")), passes]
        elif label == "Combined TTFT p50":
            rows = [("Range", f"{span(ttft, '{:,.0f}')} ms"), ("Slowest", name_of(ttft, max)), ("Prompts", f"{span(size, '{:,.0f}')} tok"), passes]
        elif label.startswith("Aggregate @"):
            label = f"Aggregate @ {conc['levels'][-1]} streams"
            one = conc["agg"][0] if conc["levels"][0] == 1 else None
            rows = [("A stream", f"{conc['per'][-1]:,.1f} t/s"), ("Vs one stream", f"{conc['agg'][-1] / one:.2f}x" if one else "—"),
                    ("First token", f"{conc['t50'][-1]:,.0f} ms"), ("Requests ok", f"{conc['ok'][-1]}/{conc['req'][-1]}")]
        elif label.startswith("Prefill @"):
            label = f"Prefill @ {pre['tok'][-1]:,.0f} tok"
            rows = [("Spread", f"{pre['low'][-1]:,.0f}–{pre['high'][-1]:,.0f}"),("First token", f"{pre['t50'][-1] / 1000:,.1f} s"),
                    ("Target", f"{pre['depths'][-1]:,} tok"), ("Passes", f"{res['config']['prefill_runs']} + warm-up" if res['config']['prefill_warmup'] else f"{res['config']['prefill_runs']}")]
        else:
            return m.group(0)
        cells = "".join(f"<span>{k}</span><b>{v}</b>" for k, v in rows)
        return (f'<div class="tile">\n        <span class="label">{label}</span>\n        <span class="val">{val}</span>\n'
                f'        <div class="rows">{cells}</div>\n      </div>')

    style = (".tile .label { white-space:nowrap; }\n"
             "  .tile .rows { display:grid; grid-template-columns:auto 1fr; gap:2px 10px; margin-top:6px;\n"
             "                font-family:var(--mono); font-size:11.5px; color:var(--muted); }\n"
             "  .tile .rows b { font-weight:400; color:var(--ink-2); text-align:right; white-space:nowrap; }\n</style>")
    return TILE.sub(fill, html).replace("</style>", style, 1)


def main(path):
    html = open(path, encoding="utf-8").read()
    if "<summary>Run details</summary>" in html:
        return
    res = json.load(open(os.path.join(os.path.dirname(path) or ".", "results.json"), encoding="utf-8"))
    html = EYEBROW.sub(r'\1', html, 1)  # the version moves to a chip
    html = cards(html, res)
    bar = BAR.search(html)
    if not bar or FULL not in html:
        sys.exit(f"{path}: not the page layout this script knows; left as it is")
    chips = CHIP.findall(bar.group(1))
    top, rest = [], []
    for pattern, label in KEEP:
        for chip in chips:
            m = re.fullmatch(pattern, chip)
            if m:
                top.append(m.expand(label) if label else chip)
                break
        if pattern.startswith("host_specs"):  # after the host, or after the engine on a run without one
            top.append(f"BetterBench {res['betterbench_version']}")
    for chip in chips:
        # The header shortens the engine note, so its full text stays in the details.
        if chip.startswith("server_engine:") or not any(re.fullmatch(p, chip) for p, _ in KEEP):
            rest.append(chip)
    span = lambda text: f'<span class="chip">{text}</span>'
    html = html.replace(bar.group(0), '<div class="runbar">' + "".join(map(span, top)) + "</div>", 1)
    details = ('  <details>\n    <summary>Run details</summary>\n'
               '    <div class="runbar" style="padding-bottom:16px">' + "".join(map(span, rest)) + "</div>\n"
               "  </details>\n")
    html = html.replace(FULL, details + FULL, 1)
    open(path, "w", encoding="utf-8").write(html)
    print(f"{path}: {len(top)} chips in the header, {len(rest)} in Run details")


if __name__ == "__main__":
    if sys.argv[1] == "--host-specs":
        print(host_specs())
    else:
        main(sys.argv[1])
