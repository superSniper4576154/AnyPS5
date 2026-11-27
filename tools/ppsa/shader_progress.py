"""shader_progress.py - how far the current PPSA38500 run is through the big shader compiles.

Every pipeline of 100k+ SPIR-V words that any archived run built is the "known" set; the current
run.log says which of them this run has built. What is left is estimated from each program's
slowest (cold) build time in earlier runs, scaled by the median speed-up this run shows over those
same programs (shrink passes, unoptimized flag, cache hits). Programs no run has reached yet are
not counted: the total grows as the game gets further.

    python tools/ppsa/shader_progress.py [E:\\raw_dump-pc]
"""
import glob
import os
import re
import sys
import time

root = sys.argv[1] if len(sys.argv) > 1 else r"E:\raw_dump-pc"
pattern = re.compile(r"created a pipeline for (\d+) SPIR-V words in (\d+) ms \(program (0x[0-9a-f]+)\)")
MIN_WORDS = 100000


def builds(path):
    try:
        text = open(path, errors="ignore").read()
    except OSError:
        return {}
    found = {}
    for words, ms, program in pattern.findall(text):
        words, ms = int(words), int(ms)
        if words >= MIN_WORDS:
            found[program] = (words, ms)
    return found


earlier = {}
for log in sorted(glob.glob(os.path.join(root, "runs", "*", "run.log"))):
    for program, (words, ms) in builds(log).items():
        if program not in earlier or ms > earlier[program][1]:
            earlier[program] = (words, ms)
current_log = os.path.join(root, "run.log")
current = builds(current_log)

known = set(earlier) | set(current)
left = known - set(current)
ratios = sorted(current[p][1] / earlier[p][1] for p in current if p in earlier and earlier[p][1] > 1000 and current[p][1] > 50)
ratio = ratios[len(ratios) // 2] if ratios else 1.0
left_cold = sum(earlier[p][1] for p in left) / 1000
estimate = left_cold * ratio
hits = sum(1 for p in current if current[p][1] < 1000)

age = time.time() - os.path.getmtime(current_log) if os.path.exists(current_log) else float("nan")
print(f"run.log last written {age:.0f} s ago")
print(f"big programs (>= {MIN_WORDS // 1000}k words) known from all runs: {len(known)}")
print(f"done this run: {len(current)} ({hits} from cache in < 1 s, {sum(ms for _, ms in current.values()) / 1000:.0f} s of compile)")
print(f"left (known, not built yet this run): {len(left)} - {left_cold:.0f} s cold; this run builds {1 / ratio:.1f}x faster than cold -> about {estimate / 60:.0f} min")
print(f"new this run (no earlier run reached them): {len(set(current) - set(earlier))}")
for words, ms, program in sorted(((earlier[p][0], earlier[p][1], p) for p in left), reverse=True)[:5]:
    print(f"   biggest left: {program} {words:,} words, {ms / 1000:.0f} s cold")
