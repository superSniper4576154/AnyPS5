#!/usr/bin/env python3
"""smoke_summary.py - one PASS/FAIL summary of a PPSA38500 smoke run, against a stored baseline.

    python tools/ppsa/smoke_summary.py RUN_DIR [--boot-s S] [--ram-mib M] [--checkpoint-reached]
        [--baseline smoke-baseline.json] [--save-baseline] [--json OUT.json] [--early-stop DECISION.json]
    python tools/ppsa/smoke_summary.py --watch RUN.LOG --decision DECISION.json [detector options]
    python tools/ppsa/smoke_summary.py --replay RUN_DIR... [--checkpoint-min 5] [detector options]

Reads RUN_DIR/run.log and aps5-summary.jsonl (archived by run-ppsa38500.ps1). The boot time and the
RAM at the checkpoint come from smoke-run.ps1, which measured them while the game ran.

  ending              FATAL / guest assert / game watchdog / clean (analyze_run.py's rules)
  boot_s              launch to the first [trophy] line (save/trophy data loaded)
  lookahead_hits      giant dispatches whose pipeline the lookahead had started ahead
  lookahead_misses    giant dispatches reached with no pipeline started ahead
  compile_s           summed Vulkan.ComputePipeline time (every compute pipeline build)
  queue0_submission   highest queue-0 submission serial the [lookahead] lines name (how far queue 0 got)
  ram_mib             private bytes of the game at the checkpoint

FAIL: a FATAL, guest assert or watchdog; the checkpoint not reached; or, against the baseline, boot more
than 1.5x and 60 s slower, queue 0 under 80% of the baseline's submissions, RAM over 125%, or more
than twice the lookahead misses (and 5 more). Exit 0 PASS, 1 FAIL.

--watch follows a live run.log and writes DECISION.json as soon as the verdict is known (the early-stop
detector, below); smoke-run.ps1 runs it beside the game. --replay feeds archived runs through the same
detector, timing each line by the [memory] working-set line the runner's APS5_TRACE_MEMORY writes every
10 s, and prints when each run would have stopped, why, and whether the verdict matches the full run.

Early stop: FAIL at once on a FATAL, an uncaught C++ exception, a guest assert, Vulkan device lost, a
recorded batch still running on the GPU after --gpu-hang-s, or more lookahead misses than the baseline
allows; after the [trophy] load, FAIL when no present is reported for --present-stall-s or queue 0 does
not advance for --queue-stall-s; PASS once queue 0 is past the baseline's submission and at least
--min-pass-s have passed since the [trophy] load with none of these seen.
"""
import argparse
import bisect
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

WATCHDOG_RIP = "app.exe+0x8be3a40"
TROPHY_RE = re.compile(r"^\[trophy\]")
QUEUE0_RE = re.compile(r"^\[lookahead\] queue 0x0 submission (\d+)")
PRESENT_RE = re.compile(r"^\[present\] (\d+) presents over")
GPU_HANG_RE = re.compile(r"^\[gpu\] recorded batch (\d+) still running on the GPU after (\d+) s")
ASSERT_RE = re.compile(r"\bassert(ion)? failed\b|GUEST ASSERT", re.I)
DEVICE_LOST_RE = re.compile(r"^\[device-fault\]|VK_ERROR_DEVICE_LOST|Vulkan result -4\b|device lost", re.I)
DISK_CACHE_RE = re.compile(r"^\[shader-disk-cache\] \(10 s\): (\d+) hits, (\d+) misses")
CLOCK_RE = re.compile(r"^\[memory\] working set")


def is_hit(line):
    return line.startswith("[lookahead] program") and "before its dispatch reached it" in line


def is_miss(line):
    return line.startswith("[lookahead] program") and "no pipeline started ahead" in line


def measure_lines(text):
    fatal = next((i for i, l in enumerate(text) if l.startswith("FATAL:")), None)
    if fatal is None:
        ending = "clean"
        detail = ""
    else:
        rip = text[fatal + 1].strip() if fatal + 1 < len(text) else ""
        detail = " ".join(text[fatal:fatal + 4])[:400]
        ending = "watchdog" if WATCHDOG_RIP in rip else "guest-assert" if "int 0x41" in detail else "fatal"
    hits = sum(1 for l in text if is_hit(l))
    misses = sum(1 for l in text if is_miss(l))
    serials = [int(m.group(1)) for l in text if (m := QUEUE0_RE.match(l))]
    asserts = [l[:200] for l in text if ASSERT_RE.search(l)][:5]
    return {"ending": ending, "fatal_detail": detail, "asserts": asserts, "lookahead_hits": hits, "lookahead_misses": misses,
            "queue0_submission": max(serials) if serials else 0}


def measure(run):
    log = run / "run.log"
    text = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
    m = measure_lines(text)
    compile_ms = 0.0
    summary = run / "aps5-summary.jsonl"
    if summary.exists():
        for line in summary.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            compile_ms += float(record.get("phase_totals_ms", {}).get("Vulkan.ComputePipeline", 0.0) or 0.0)
    m["compile_s"] = round(compile_ms / 1000.0, 1)
    return m


def miss_limit(base):
    return 2 * base.get("lookahead_misses", 0) + 5 if base else None


class Detector:
    def __init__(self, base, present_stall_s=90.0, queue_stall_s=90.0, gpu_hang_s=60.0, min_pass_s=180.0, settle_s=60.0):
        self.base_queue0 = (base or {}).get("queue0_submission") or 0
        self.base_giants = (base or {}).get("lookahead_hits", 0) + (base or {}).get("lookahead_misses", 0)
        self.miss_limit = miss_limit(base)
        self.present_stall_s = present_stall_s
        self.queue_stall_s = queue_stall_s
        self.gpu_hang_s = gpu_hang_s
        self.min_pass_s = min_pass_s
        self.settle_s = settle_s
        self.reset()

    def reset(self):
        self.verdict = None
        self.reason = ""
        self.at = None
        self.boot = None
        self.queue0 = 0
        self.misses = 0
        self.hits = 0
        self.giants_at = None
        self.presents_seen = False
        self.queue0_seen = False
        self.last_present = None
        self.last_queue0 = None
        self.pending = None

    def decide(self, verdict, reason, t):
        if self.verdict is None:
            self.verdict, self.reason, self.at = verdict, reason, t

    def feed(self, line, t):
        if self.verdict is not None:
            return
        if self.pending is not None:
            what = line.strip()
            kind = "Vulkan device lost" if DEVICE_LOST_RE.search(what) else "uncaught exception"
            self.decide("FAIL", "%s: %s" % (kind, what[:300]), t)
            return
        if line.startswith("terminate called"):
            self.pending = line
            return
        if line.startswith("FATAL:"):
            self.decide("FAIL", line.strip()[:300], t)
            return
        if DEVICE_LOST_RE.search(line):
            self.decide("FAIL", "Vulkan device lost: " + line.strip()[:300], t)
            return
        if ASSERT_RE.search(line):
            self.decide("FAIL", "assert: " + line.strip()[:300], t)
            return
        m = GPU_HANG_RE.match(line)
        if m and float(m.group(2)) >= self.gpu_hang_s:
            self.decide("FAIL", "GPU hang: recorded batch %s still running after %s s" % (m.group(1), m.group(2)), t)
            return
        if is_hit(line):
            self.hits += 1
        if is_miss(line):
            self.misses += 1
            if self.miss_limit is not None and self.misses > self.miss_limit:
                self.decide("FAIL", "lookahead misses %d over the baseline's limit %d" % (self.misses, self.miss_limit), t)
                return
        m = PRESENT_RE.match(line)
        if m:
            self.presents_seen = True
            if int(m.group(1)) > 0:
                self.last_present = t
        m = QUEUE0_RE.match(line)
        if m:
            self.queue0_seen = True
            if int(m.group(1)) > self.queue0:
                self.queue0 = int(m.group(1))
                self.last_queue0 = t
        if self.boot is None:
            if TROPHY_RE.match(line):
                self.boot = t
                self.last_present = t
                self.last_queue0 = t
            return
        if self.giants_at is None and self.hits + self.misses >= self.base_giants:
            self.giants_at = t
        self.tick(t)

    def tick(self, t):
        if self.verdict is not None or self.boot is None:
            return
        if self.presents_seen and t - self.last_present >= self.present_stall_s:
            self.decide("FAIL", "no presents for %.0f s (since %.0f s after boot)" % (t - self.last_present, self.last_present - self.boot), t)
        elif self.queue0_seen and t - self.last_queue0 >= self.queue_stall_s:
            self.decide("FAIL", "queue 0 stuck at submission %d for %.0f s" % (self.queue0, t - self.last_queue0), t)
        elif (self.base_queue0 and self.queue0 > self.base_queue0 and self.giants_at is not None
              and t - self.giants_at >= self.settle_s and t - self.boot >= self.min_pass_s):
            self.decide("PASS", "queue 0 at submission %d (baseline %d), %d giant dispatches (baseline %d), %.0f s after boot, no failure"
                        % (self.queue0, self.base_queue0, self.hits + self.misses, self.base_giants, t - self.boot), t)

    def decision(self):
        return {"verdict": self.verdict, "reason": self.reason,
                "after_boot_s": None if self.at is None or self.boot is None else round(self.at - self.boot, 1),
                "queue0_submission": self.queue0, "lookahead_hits": self.hits, "lookahead_misses": self.misses}


def detector_args(parser):
    parser.add_argument("--present-stall-s", type=float, default=90.0)
    parser.add_argument("--queue-stall-s", type=float, default=90.0)
    parser.add_argument("--gpu-hang-s", type=float, default=60.0)
    parser.add_argument("--min-pass-s", type=float, default=180.0)
    parser.add_argument("--settle-s", type=float, default=60.0)


def make_detector(args, base):
    return Detector(base, args.present_stall_s, args.queue_stall_s, args.gpu_hang_s, args.min_pass_s, args.settle_s)


def load_baseline(path):
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None


def watch(args):
    det = make_detector(args, load_baseline(args.baseline))
    log = Path(args.watch)
    start = time.monotonic()
    offset = 0
    partial = b""
    while True:
        now = time.monotonic() - start
        try:
            size = log.stat().st_size
        except OSError:
            size = None
        if size is not None and size < offset:
            det.reset()
            offset = 0
            partial = b""
        if size is not None and size > offset:
            with open(log, "rb") as f:
                f.seek(offset)
                chunk = f.read(size - offset)
            offset += len(chunk)
            data = partial + chunk
            parts = data.split(b"\n")
            partial = parts.pop()
            for raw in parts:
                det.feed(raw.decode("utf-8", errors="replace").rstrip("\r"), now)
                if det.verdict:
                    break
        det.tick(now)
        if det.verdict:
            d = det.decision()
            tmp = Path(args.decision + ".tmp")
            tmp.write_text(json.dumps(d, indent=1))
            os.replace(tmp, args.decision)
            print("early stop: %s - %s" % (d["verdict"], d["reason"]), flush=True)
            return 0 if d["verdict"] == "PASS" else 1
        time.sleep(args.poll_s)


def timed_lines(text):
    clock = [i for i, l in enumerate(text) if CLOCK_RE.match(l)]
    if not clock:
        return None
    gaps = [b - a for a, b in zip(clock, clock[1:])]
    tail = max(1, sum(gaps) // len(gaps)) if gaps else max(1, clock[0])

    def at(i):
        k = bisect.bisect_right(clock, i)
        if k == 0:
            return 10.0 * i / max(clock[0], 1)
        if k >= len(clock):
            return 10.0 * k + min(10.0, 10.0 * (i - clock[-1]) / tail)
        a, b = clock[k - 1], clock[k]
        return 10.0 * k + 10.0 * (i - a) / (b - a)
    return [at(i) for i in range(len(text))]


def full_verdict(text, base, reached):
    m = measure_lines(text)
    fails = []
    if m["ending"] != "clean":
        fails.append(m["ending"])
    if m["asserts"]:
        fails.append("assert")
    if not reached:
        fails.append("no checkpoint")
    if base:
        if base.get("queue0_submission") and m["queue0_submission"] < 0.8 * base["queue0_submission"]:
            fails.append("queue0 %d" % m["queue0_submission"])
        if m["lookahead_misses"] > miss_limit(base):
            fails.append("misses %d" % m["lookahead_misses"])
    return ("FAIL" if fails else "PASS"), ", ".join(fails), m


def replay_run(run, args, base):
    log = Path(run) / "run.log"
    if not log.exists():
        return None
    text = log.read_text(encoding="utf-8", errors="replace").splitlines()
    times = timed_lines(text)
    if times is None:
        return {"run": Path(run).name, "note": "no [memory] working-set clock lines"}
    boot_i = next((i for i, l in enumerate(text) if TROPHY_RE.match(l)), None)
    cold = False
    for l in text:
        m = DISK_CACHE_RE.match(l)
        if m:
            cold = int(m.group(2)) > int(m.group(1))
            break
    deadline = (args.max_min + (args.cold_extra_min if cold else 0)) * 60.0
    boot_t = times[boot_i] if boot_i is not None else None
    checkpoint_t = boot_t + args.checkpoint_min * 60.0 if boot_t is not None else None
    full_stop = min(deadline, checkpoint_t) if checkpoint_t is not None else deadline
    end = bisect.bisect_right(times, full_stop)
    fatal_i = next((i for i in range(end) if text[i].startswith("FATAL:")), None)
    game_end = times[-1] if end >= len(text) else full_stop
    if fatal_i is not None:
        game_end = min(game_end, times[min(fatal_i + 4, len(times) - 1)])
    reached = checkpoint_t is not None and checkpoint_t <= deadline and fatal_i is None and times[-1] >= checkpoint_t
    full, full_why, m = full_verdict(text[:end], base, reached)
    det = make_detector(args, base)
    for i in range(end):
        det.feed(text[i], times[i])
        if det.boot is not None and checkpoint_t > deadline:
            det.decide("FAIL", "booted %.0f s in: the checkpoint falls after the %.0f min limit" % (boot_t, deadline / 60.0), times[i])
        if det.verdict:
            break
    if not det.verdict:
        det.tick(min(game_end, full_stop))
    early_t = det.at if det.verdict else None
    stop_t = min(game_end, full_stop)
    return {"run": Path(run).name, "boot_s": boot_t, "cold": cold, "full": full, "full_why": full_why,
            "full_stop_s": stop_t, "early": det.verdict, "early_why": det.reason, "early_s": early_t,
            "after_boot_s": None if early_t is None or boot_t is None else early_t - boot_t,
            "saved_s": 0.0 if early_t is None else max(0.0, stop_t - early_t),
            "flip": bool(det.verdict) and det.verdict != full, "queue0": m["queue0_submission"], "misses": m["lookahead_misses"]}


def replay(args):
    base = load_baseline(args.baseline)
    runs = []
    for pattern in args.replay:
        runs += sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    rows = [r for r in (replay_run(run, args, base) for run in runs if os.path.isdir(run)) if r]
    print("| run | boot s | full run | early stop | after boot s | saved s | flip | reason |")
    print("|---|---:|---|---|---:|---:|---|---|")
    for r in rows:
        if "note" in r:
            print("| %s | | | | | | | %s |" % (r["run"], r["note"]))
            continue
        boot = "-" if r["boot_s"] is None else "%.0f%s" % (r["boot_s"], " cold" if r["cold"] else "")
        full = r["full"] + (" (%s)" % r["full_why"] if r["full_why"] else "")
        after = "-" if r["after_boot_s"] is None else "%.0f" % r["after_boot_s"]
        print("| %s | %s | %s | %s | %s | %.0f | %s | %s |" % (r["run"], boot, full, r["early"] or "none (full run)", after,
              r["saved_s"], "**FLIP**" if r["flip"] else "", (r["early_why"] or "")[:110].replace("|", "/")))
    timed = [r for r in rows if "note" not in r]
    full_s = sum(r["full_stop_s"] for r in timed)
    saved = sum(r["saved_s"] for r in timed)
    after_boot = sum(r["full_stop_s"] - r["boot_s"] for r in timed if r["boot_s"] is not None)
    flips = [r["run"] for r in timed if r["flip"]]
    print()
    print("%d runs: %d stopped early (%d PASS, %d FAIL), %.0f s saved of %.0f s in all (%.0f%%) and of %.0f s after boot (%.0f%%), %d verdict flips%s"
          % (len(timed), sum(1 for r in timed if r["early"]), sum(1 for r in timed if r["early"] == "PASS"),
             sum(1 for r in timed if r["early"] == "FAIL"), saved, full_s, 100.0 * saved / full_s if full_s else 0.0,
             after_boot, 100.0 * saved / after_boot if after_boot else 0.0, len(flips), (": " + ", ".join(flips)) if flips else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
    return 1 if flips else 0


def summarize(args):
    m = measure(Path(args.run))
    m["boot_s"] = args.boot_s
    m["ram_mib"] = args.ram_mib
    early = json.loads(Path(args.early_stop).read_text()) if args.early_stop and Path(args.early_stop).exists() else None
    if early and args.saved_s is not None:
        early["saved_s"] = args.saved_s
    m["early_stop"] = early
    reached = args.checkpoint_reached or bool(early and early.get("verdict") == "PASS")
    m["checkpoint_reached"] = reached
    fails, notes = [], []
    if m["ending"] != "clean":
        fails.append("run ended in %s: %s" % (m["ending"], m["fatal_detail"]))
    for a in m["asserts"]:
        fails.append("assert: " + a)
    if early and early.get("verdict") == "FAIL" and m["ending"] == "clean" and not m["asserts"]:
        fails.append("stopped early: " + early.get("reason", ""))
    elif not reached and not (early and early.get("verdict") == "FAIL"):
        fails.append("the checkpoint was not reached (no save/trophy load, or the game exited early)")
    base = None
    if not args.save_baseline:
        base = load_baseline(args.baseline)
    if base:
        if m["boot_s"] and base.get("boot_s") and m["boot_s"] > 1.5 * base["boot_s"] and m["boot_s"] - base["boot_s"] > 60:
            fails.append("boot %.0f s against %.0f s" % (m["boot_s"], base["boot_s"]))
        if base.get("queue0_submission") and m["queue0_submission"] < 0.8 * base["queue0_submission"] and not (early and early.get("verdict") == "FAIL"):
            fails.append("queue 0 reached submission %d against %d" % (m["queue0_submission"], base["queue0_submission"]))
        if m["ram_mib"] and base.get("ram_mib") and m["ram_mib"] > 1.25 * base["ram_mib"]:
            fails.append("RAM at the checkpoint %.0f MiB against %.0f MiB" % (m["ram_mib"], base["ram_mib"]))
        if m["lookahead_misses"] > miss_limit(base):
            fails.append("lookahead misses %d against %d" % (m["lookahead_misses"], base.get("lookahead_misses", 0)))
    else:
        notes.append("no baseline compared" + (" (saving this run as the baseline)" if args.save_baseline else ""))

    def row(key, fmt="%s"):
        value = m.get(key)
        cell = fmt % value if value is not None else "-"
        if base and base.get(key) is not None:
            cell += "   (baseline " + (fmt % base[key]) + ")"
        print("  %-20s %s" % (key, cell))

    print("smoke run: %s" % args.run)
    row("ending")
    row("boot_s", "%.0f")
    row("lookahead_hits", "%d")
    row("lookahead_misses", "%d")
    row("compile_s", "%.0f")
    row("queue0_submission", "%d")
    row("ram_mib", "%.0f")
    if early:
        saved = early.get("saved_s")
        print("  %-20s %s %.0f s after boot: %s%s" % ("early_stop", early.get("verdict"), early.get("after_boot_s") or 0,
              early.get("reason", ""), "" if saved is None else " (%.0f s saved against the full checkpoint)" % saved))
    for n in notes:
        print("note: " + n)
    for f in fails:
        print("FAIL: " + f)
    verdict = "FAIL" if fails else "PASS"
    print("SMOKE RUN: %s" % verdict)
    m["verdict"] = verdict
    m["fails"] = fails
    if args.save_baseline and verdict == "PASS":
        if early:
            print("note: this baseline comes from an early-stopped run; its counts end at the early stop")
        Path(args.baseline).write_text(json.dumps(m, indent=1))
        print("baseline saved: " + args.baseline)
    if args.json:
        Path(args.json).write_text(json.dumps(m, indent=1))
    return 0 if verdict == "PASS" else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?")
    parser.add_argument("--boot-s", type=float)
    parser.add_argument("--ram-mib", type=float)
    parser.add_argument("--checkpoint-reached", action="store_true")
    parser.add_argument("--baseline", default=r"E:\raw_dump-pc\replay-set\smoke-baseline.json")
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--json")
    parser.add_argument("--early-stop")
    parser.add_argument("--saved-s", type=float)
    parser.add_argument("--watch")
    parser.add_argument("--decision")
    parser.add_argument("--poll-s", type=float, default=1.0)
    parser.add_argument("--replay", nargs="+")
    parser.add_argument("--checkpoint-min", type=float, default=5.0)
    parser.add_argument("--max-min", type=float, default=10.0)
    parser.add_argument("--cold-extra-min", type=float, default=8.0)
    detector_args(parser)
    args = parser.parse_args()
    if args.watch:
        if not args.decision:
            parser.error("--watch needs --decision")
        return watch(args)
    if args.replay:
        return replay(args)
    if not args.run:
        parser.error("give RUN_DIR, --watch or --replay")
    return summarize(args)


if __name__ == "__main__":
    sys.exit(main())
