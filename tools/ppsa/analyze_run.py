#!/usr/bin/env python3
"""analyze_run.py - summarize one AnyPS5 run of PPSA38500 from its run.log and aps5-summary.jsonl.

    python analyze_run.py <run folder or run.log> [--warnings N]

Prints: how the run ended (game watchdog, guest assert, other crash, stopped, clean), frames per
5 s window, when presents stopped, the slowest image tables ([table-steps]), GPU lock holders
([gpu-lock]), slow pipeline compiles, the queue each label wait was stuck on, and the most
frequent warning/error lines (numbers folded so repeats group together).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

WATCHDOG_RIP = "app.exe+0x8be3a40"


def fold(line: str) -> str:
    line = re.sub(r"0x[0-9a-fA-F]+", "0x#", line)
    line = re.sub(r"\b\d+(\.\d+)?\b", "#", line)
    return line[:200]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    target = Path(sys.argv[1])
    log = target / "run.log" if target.is_dir() else target
    summary = log.with_name("aps5-summary.jsonl")
    top = int(sys.argv[sys.argv.index("--warnings") + 1]) if "--warnings" in sys.argv else 25
    text = log.read_text(encoding="utf-8", errors="replace").splitlines()

    # How it ended.
    fatal = next((i for i, l in enumerate(text) if l.startswith("FATAL:")), None)
    if fatal is None:
        ending = "no crash report (stopped by -MaxS, still running, or clean exit)"
    else:
        rip = text[fatal + 1].strip() if fatal + 1 < len(text) else ""
        detail = " ".join(text[fatal + 1:fatal + 4])
        if WATCHDOG_RIP in rip:
            ending = f"GAME WATCHDOG (heartbeat stalled 30 s): {rip}"
        elif "int 0x41" in detail:
            ending = f"GUEST ASSERT (int 0x41): {rip}"
        else:
            ending = f"CRASH: {text[fatal]} | {rip}"
    print(f"== {log}\nend: {ending}")

    # Frames.
    if summary.exists():
        presents = []
        for line in summary.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "presents" in record:
                presents.append(int(record["presents"]))
        if presents:
            fps = [p / 5 for p in presents]
            print("fps per 5 s: " + " ".join(f"{f:.0f}" for f in fps))
            playing = [f for f in fps[2:] if f > 0]
            if playing:
                print(f"fps: mean {sum(playing) / len(playing):.1f}, min {min(playing):.1f}, windows {len(fps)} (~{len(fps) * 5} s)")
            last_good = max((i for i, f in enumerate(fps) if f >= 5), default=-1)
            if last_good + 1 < len(fps):
                print(f"presents fell below 5 fps after ~{(last_good + 1) * 5} s")

    # Image tables.
    tables = [l for l in text if l.startswith("[table-steps]")]
    if tables:
        times = [float(m.group(1)) for l in tables if (m := re.search(r"in ([0-9.]+) ms", l))]
        print(f"image tables >=1024 entries: {len(tables)}, ms mean {sum(times) / len(times):.0f}, max {max(times):.0f}")
    images = [int(m.group(1)) for l in text if (m := re.match(r"\[resources\] images took (\d+) ms", l))]
    if images:
        print(f"[resources] images >1 s: {sum(1 for t in images if t > 1000)} of {len(images)} slow builds, max {max(images)} ms")

    for prefix in ("[ampr]", "[wait-watch]", "[gpu-lock]", "[label-watch]", "[label-write]"):
        hits = [l for l in text if l.startswith(prefix)]
        if hits:
            print(f"{prefix} {len(hits)} lines; first: {hits[0][:160]}")
            if len(hits) > 1:
                print(f"{' ' * len(prefix)} last:  {hits[-1][:160]}")

    compiles = [l for l in text if "created a pipeline for" in l or "creating a pipeline for" in l]
    slow = [l for l in compiles if (m := re.search(r"in (\d+) ms", l)) and int(m.group(1)) > 500]
    started = Counter(re.sub(r".*for (\d+) SPIR-V.*", r"\1", l) for l in compiles if "creating" in l)
    finished = Counter(re.sub(r".*for (\d+) SPIR-V.*", r"\1", l) for l in compiles if "created" in l)
    unfinished = {k: v - finished.get(k, 0) for k, v in started.items() if v > finished.get(k, 0)}
    if compiles:
        print(f"pipeline compiles >100k words: {len(compiles) // 2}; slow (>500 ms): {len(slow)}")
        for l in slow[:5]:
            print("   " + l[:160])
        if unfinished:
            print(f"   NEVER FINISHED (SPIR-V words: count): {unfinished}")

    # The queue-0 wait the ring dump ends on.
    ring = [i for i, l in enumerate(text) if l.startswith("[pm4 ring] queue 0x0 #")]
    if ring:
        start = ring[-1]
        print("queue 0 last chunk: " + text[start][:150])
        for l in text[start + 1:start + 12]:
            if "WAIT_REG_MEM" in l:
                print("   first wait: " + l.strip()[:150])
                break

    # Warnings and errors.
    noisy = re.compile(r"warn|error|fail|unimplemented|not implemented|unresolved|refus|mismatch|differs|timed out|stale|missing", re.I)
    skip = ("[pm4 ring]", "  thread ", "    #", "      0x", "  [", "  rip", "  r", "[trophy]")
    counts = Counter(fold(l) for l in text if noisy.search(l) and not l.startswith(skip))
    if counts:
        print(f"top {top} warning/error lines (folded, by count):")
        for line, count in counts.most_common(top):
            print(f"{count:7d}  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
