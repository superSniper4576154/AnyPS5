#!/usr/bin/env python3
"""run_diff.py - where two archived PPSA38500 runs first part ways.

    python tools/ppsa/run_diff.py RUN_A RUN_B [--json] [--interval S] [--threshold N] [--rel R]
        [--stall S] [--last-builds N] [--top N] [--runs-root E:\\raw_dump-pc\\runs]
    python tools/ppsa/run_diff.py --last          the two newest runs (older is A)

A run is a folder (or a folder name under --runs-root) holding run.log, aps5-summary.jsonl and run-info.txt.
run.log lines carry no time stamps; the run's clock is the "[memory] working set" report, which the
game prints every 10 s, so line times are interpolated between those reports (about +-5 s). Every time
below is seconds after the first [trophy] line (save/trophy data loaded); boot is the time of that line.

Sections: headline per run; queue-0 submissions at fixed intervals and the first interval where the
two runs differ by more than max(--threshold, --rel x the larger); the first fault (FATAL, guest assert,
std::runtime_error, Vulkan device lost, [device-fault]) in each run, or, without one, the last time
queue 0 advanced, with the pipeline builds, skipped dispatches and queue-0 stalls before it; the slowest
pipeline builds matched by program address; environment and build differences.
"""
import argparse
import bisect
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_run import WATCHDOG_RIP

RUNS_ROOT = r"E:\raw_dump-pc\runs"
CLOCK_STEP_S = 10.0

RE_SUBMISSION = re.compile(r"\[lookahead\] queue 0x0 submission (\d+)")
RE_CREATING = re.compile(r"\[dispatch\] creating a pipeline for (\d+) SPIR-V words \(program (0x[0-9a-f]+)\)")
RE_CREATED = re.compile(r"\[dispatch\] created a pipeline for (\d+) SPIR-V words in (\d+) ms \(program (0x[0-9a-f]+)\)")
RE_SKIPPING = re.compile(r"\[dispatch\] skipping the dispatches of compute shader (0x[0-9a-f]+) while its pipeline builds \((\d+) SPIR-V words\)")
RE_PACKETS = re.compile(r"\[packets\] queue (0x[0-9a-f]+) .*DISPATCH_DIRECT by outcome: skipped (\d+) ")
RE_MEMORY = re.compile(r"\[memory\] working set (\d+) MiB, private working set (\d+) MiB, private (\d+) MiB")
RE_FRAME = re.compile(r"\[gpu\] frame_\d+\.bmp: .* at ([0-9.]+) s")
RE_DISK_CACHE = re.compile(r"\[shader-disk-cache\] \(\d+ s\): (\d+) hits, (\d+) misses")
FAULTS = [
    ("guest assert", re.compile(r"int 0x41|GUEST ASSERT|\bassert(ion)? failed\b", re.I)),
    ("device lost", re.compile(r"Vulkan result -4\b|VK_ERROR_DEVICE_LOST|device lost", re.I)),
    ("device fault", re.compile(r"^\[device-fault\]")),
    ("exception", re.compile(r"^terminate called|^\s*what\(\):")),
    ("FATAL", re.compile(r"^FATAL:")),
]


class Clock:
    def __init__(self, marks, total_lines):
        self.marks = marks
        self.total = total_lines

    def at(self, line):
        m = self.marks
        if not m:
            return None
        k = bisect.bisect_right(m, line)
        if k == 0:
            return CLOCK_STEP_S * line / max(m[0], 1)
        if k == len(m):
            span = m[-1] - m[-2] if len(m) > 1 else m[-1]
            return CLOCK_STEP_S * len(m) + min(CLOCK_STEP_S, CLOCK_STEP_S * (line - m[-1]) / max(span, 1))
        lo, hi = m[k - 1], m[k]
        return CLOCK_STEP_S * (k + (line - lo) / max(hi - lo, 1))


def resolve(name, root):
    p = Path(name)
    if not p.exists():
        p = Path(root) / name
    if p.is_file():
        p = p.parent
    if not (p / "run.log").exists():
        raise SystemExit("no run.log in %s" % p)
    return p


def newest_runs(root, count=2):
    runs = [d for d in Path(root).iterdir() if (d / "run.log").exists()]
    runs.sort(key=lambda d: (d / "run.log").stat().st_mtime)
    if len(runs) < count:
        raise SystemExit("fewer than %d runs with a run.log in %s" % (count, root))
    return runs[-count:]


def read_summary(path):
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def read_info(path):
    if not path.exists():
        return "", {}
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    head, _, env = text.partition("; env: ")
    overrides = {}
    for item in env.split(","):
        if "=" in item:
            k, _, v = item.partition("=")
            overrides[k.strip()] = v.strip()
    return head, overrides


def ending_of(text):
    fatal = next((i for i, l in enumerate(text) if l.startswith("FATAL:")), None)
    if fatal is None:
        return "clean", None
    rip = text[fatal + 1].strip() if fatal + 1 < len(text) else ""
    detail = " ".join(text[fatal:fatal + 4])
    if WATCHDOG_RIP in rip:
        return "watchdog", fatal
    if "int 0x41" in detail:
        return "guest-assert", fatal
    return "fatal", fatal


def program_key(program, words):
    return program if program != "0x0" else "words:%d" % words


def parse(run, args):
    text = (run / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    summary = read_summary(run / "aps5-summary.jsonl")
    info_head, overrides = read_info(run / "run-info.txt")

    marks, memory, frames, submissions, created, creating, skipping, packet_skips, disk = [], [], [], [], [], [], [], [], []
    trophy = None
    fault = None
    fault_lines = []
    fault_kinds = {}
    for i, l in enumerate(text):
        c = l[:2]
        if c == "[m":
            m = RE_MEMORY.match(l)
            if m:
                marks.append(i)
                memory.append((i, int(m.group(1)), int(m.group(3))))
            continue
        if c == "[l":
            m = RE_SUBMISSION.match(l)
            if m:
                submissions.append((i, int(m.group(1))))
            continue
        if c == "[d":
            m = RE_CREATED.match(l)
            if m:
                created.append((i, int(m.group(1)), int(m.group(2)), m.group(3)))
                continue
            m = RE_CREATING.match(l)
            if m:
                creating.append((i, int(m.group(1)), m.group(2)))
                continue
            m = RE_SKIPPING.match(l)
            if m:
                skipping.append((i, m.group(1), int(m.group(2))))
                continue
        if c == "[p":
            m = RE_PACKETS.match(l)
            if m:
                packet_skips.append((i, m.group(1), int(m.group(2))))
                continue
        if c == "[g":
            m = RE_FRAME.match(l)
            if m:
                frames.append((i, float(m.group(1))))
                continue
        if c == "[s":
            m = RE_DISK_CACHE.match(l)
            if m:
                disk.append((int(m.group(1)), int(m.group(2))))
                continue
        if trophy is None and l.startswith("[trophy]"):
            trophy = i
        if len(fault_lines) < 8:
            for kind, rx in FAULTS:
                if rx.search(l):
                    if fault is None:
                        fault = (i, kind)
                    if fault_kinds.get(kind, 0) < 2:
                        fault_kinds[kind] = fault_kinds.get(kind, 0) + 1
                        fault_lines.append(l.strip()[:220])
                    break

    clock = Clock(marks, len(text))
    t0 = clock.at(trophy) if trophy is not None else 0.0

    def t(line):
        v = clock.at(line)
        return None if v is None else round(v - t0, 1)

    ending, _ = ending_of(text)
    hits = sum(1 for l in text if l.startswith("[lookahead] program") and "before its dispatch reached it" in l)
    misses = sum(1 for l in text if l.startswith("[lookahead] program") and "no pipeline started ahead" in l)
    compile_ms = sum(float(r.get("phase_totals_ms", {}).get("Vulkan.ComputePipeline", 0.0) or 0.0) for r in summary)

    offset = None
    if frames and marks:
        diffs = sorted(clock.at(i) - s for i, s in frames)
        offset = diffs[len(diffs) // 2]
    presents_stop = None
    windows = [r for r in summary if "presents" in r and "interval_end_s" in r]
    if windows:
        good = [r for r in windows[2:] if r["presents"] / max(r["interval_end_s"] - r["interval_start_s"], 0.1) >= 5]
        if good:
            end = good[-1]["interval_end_s"]
            presents_stop = round(end + (offset or 0.0) - t0, 1) if offset is not None else None
            if windows[-1] is good[-1]:
                presents_stop = None

    first_seen = {}
    for i, s in submissions:
        if s not in first_seen:
            first_seen[s] = i
    progress = []
    best = -1
    for i, s in submissions:
        if s > best:
            best = s
            progress.append((t(i), s, i))

    ram = None
    if memory:
        ram = {"peak_private_mib": max(m[2] for m in memory), "peak_working_set_mib": max(m[1] for m in memory),
               "last_private_mib": memory[-1][2]}

    q0_skips = sum(n for _, q, n in packet_skips if q == "0x0")
    all_skips = sum(n for _, _, n in packet_skips)
    env = dict(summary[0].get("env", {})) if summary else {}
    for k, v in overrides.items():
        env.setdefault(k, v)
    build = {}
    if summary:
        for k in ("commit", "dirty", "gpu", "driver", "content_version", "resolution"):
            if k in summary[0]:
                build[k] = summary[0][k]

    cache = None
    if disk:
        h, m = disk[0]
        cache = "cold" if m > h else "warm"

    finished = {}
    for i, words, ms, prog in created:
        finished.setdefault(program_key(prog, words), []).append(i)
    unfinished = []
    for i, words, prog in creating:
        key = program_key(prog, words)
        done = [j for j in finished.get(key, []) if j > i]
        if not done:
            unfinished.append({"t": t(i), "program": key, "words": words})

    event = None
    if fault is not None:
        event = {"kind": fault[1], "line": fault[0] + 1, "t": t(fault[0]), "text": fault_lines}
    elif progress:
        last_t, last_s, last_i = progress[-1]
        end_t = t(len(text) - 1)
        if end_t is not None and last_t is not None and end_t - last_t > args.stall:
            event = {"kind": "queue-0 stopped", "line": last_i + 1, "t": last_t,
                     "text": ["queue 0 last advanced to submission %d; the log runs %.0f s longer" % (last_s, end_t - last_t)]}
    if event is not None:
        cut = event["line"] - 1
        event["builds_before"] = [{"t": t(i), "program": program_key(p, w), "words": w, "ms": ms}
                                  for i, w, ms, p in created if i < cut][-args.last_builds:]
        event["building_at"] = [u for u in unfinished if u["t"] is not None and event["t"] is not None and u["t"] <= event["t"]]
        sk = [(i, p, w) for i, p, w in skipping if i < cut]
        event["skipping_before"] = [{"t": t(i), "program": p, "words": w} for i, p, w in sk[-args.last_builds:]]
        event["skipping_count"] = len(sk)
        window = [(i, q, n) for i, q, n in packet_skips if i < cut and n > 0]
        event["skipped_dispatches_last_reports"] = [{"t": t(i), "queue": q, "skipped": n} for i, q, n in window[-args.last_builds:]]
        stalls = []
        prev = None
        for pt, s, i in progress:
            if i >= cut:
                break
            if prev is not None and pt is not None and prev[0] is not None and pt - prev[0] > args.stall:
                stalls.append({"from_t": prev[0], "to_t": pt, "gap_s": round(pt - prev[0], 1), "submission": prev[1]})
            prev = (pt, s)
        if prev is not None and prev[0] is not None and event["t"] is not None and event["t"] - prev[0] > args.stall:
            stalls.append({"from_t": prev[0], "to_t": event["t"], "gap_s": round(event["t"] - prev[0], 1), "submission": prev[1]})
        event["queue0_stalls_before"] = stalls[-args.last_builds:]
        event["slow_builds_before"] = [{"t": t(i), "program": program_key(p, w), "words": w, "ms": ms}
                                       for i, w, ms, p in created if i < cut and ms >= args.stall * 1000][-args.last_builds:]

    builds = {}
    for i, words, ms, prog in created:
        key = program_key(prog, words)
        b = builds.setdefault(key, {"program": key, "words": words, "ms": 0, "count": 0, "t": t(i)})
        b["count"] += 1
        if ms > b["ms"]:
            b["ms"] = ms
            b["t"] = t(i)
            b["words"] = words

    return {
        "run": str(run),
        "info": info_head,
        "ending": ending,
        "cache": cache,
        "boot_s": round(t0, 1) if trophy is not None and marks else None,
        "trophy_line": trophy + 1 if trophy is not None else None,
        "clock_reports": len(marks),
        "log_end_t": t(len(text) - 1),
        "queue0_submission": progress[-1][1] if progress else 0,
        "queue0_last_advance_t": progress[-1][0] if progress else None,
        "presents_stop_t": presents_stop,
        "summary_window_s": round(windows[-1]["interval_end_s"], 1) if windows else None,
        "compute_pipeline_s": round(compile_ms / 1000.0, 1),
        "log_build_s": round(sum(c[2] for c in created) / 1000.0, 1),
        "builds_logged": len(created),
        "unfinished_builds": unfinished,
        "skipped_dispatches_q0": q0_skips,
        "skipped_dispatches_all": all_skips,
        "skipping_events": len(skipping),
        "lookahead_hits": hits,
        "lookahead_misses": misses,
        "ram": ram,
        "build": build,
        "env": env,
        "progress": progress,
        "event": event,
        "builds": builds,
    }


def submission_at(progress, when):
    best = 0
    for pt, s, _ in progress:
        if pt is None or pt > when:
            break
        best = s
    return best


def timeline(a, b, args):
    end = max(x for x in (a["log_end_t"], b["log_end_t"], 0.0) if x is not None)
    start = -max(a["boot_s"] or 0.0, b["boot_s"] or 0.0)
    base_a, base_b = submission_at(a["progress"], 0.0), submission_at(b["progress"], 0.0)
    step = args.interval
    rows = []
    first = first_since = None
    when = step * int(start // step)

    def apart(x, y):
        return abs(x - y) > max(args.threshold, args.rel * max(x, y))

    while when <= end + step:
        sa, sb = submission_at(a["progress"], when), submission_at(b["progress"], when)
        row = {"t": round(when, 1), "a": sa, "b": sb, "diff": sb - sa, "diverged": apart(sa, sb),
               "a_since": sa - base_a if when >= 0 else None, "b_since": sb - base_b if when >= 0 else None}
        row["diverged_since"] = when >= 0 and apart(row["a_since"], row["b_since"])
        rows.append(row)
        if row["diverged"] and first is None:
            first = row
        if row["diverged_since"] and first_since is None:
            first_since = row
        when += step
    return rows, first, first_since


def compiles(a, b, top):
    keys = set(sorted(a["builds"], key=lambda k: -a["builds"][k]["ms"])[:top])
    keys |= set(sorted(b["builds"], key=lambda k: -b["builds"][k]["ms"])[:top])
    rows = []
    for k in keys:
        x, y = a["builds"].get(k), b["builds"].get(k)
        rows.append({"program": k, "words": (x or y)["words"], "a_ms": x["ms"] if x else None, "b_ms": y["ms"] if y else None,
                     "a_t": x["t"] if x else None, "b_t": y["t"] if y else None})
    rows.sort(key=lambda r: -max(r["a_ms"] or 0, r["b_ms"] or 0))
    return rows


def env_diff(a, b):
    out = []
    for k in sorted(set(a["env"]) | set(b["env"])):
        va, vb = a["env"].get(k), b["env"].get(k)
        if va != vb:
            out.append({"key": k, "a": va, "b": vb})
    build = []
    for k in sorted(set(a["build"]) | set(b["build"])):
        va, vb = a["build"].get(k), b["build"].get(k)
        if va != vb:
            build.append({"key": k, "a": va, "b": vb})
    return out, build


def fmt(v, spec="%s"):
    return "-" if v is None else spec % v


def print_report(a, b, rows, first, first_since, comp, envs, builds, args):
    print("A: %s" % a["run"])
    print("B: %s" % b["run"])
    print("times: seconds after the first [trophy] line (clock: [memory] reports every 10 s, +-5 s)")
    print()
    ra, rb = a["ram"] or {}, b["ram"] or {}
    head = [
        ("end", a["ending"], b["ending"]),
        ("run-info", a["info"][:40] or "-", b["info"][:40] or "-"),
        ("shader cache (first window)", fmt(a["cache"]), fmt(b["cache"])),
        ("boot s (to [trophy])", fmt(a["boot_s"], "%.0f"), fmt(b["boot_s"], "%.0f")),
        ("queue-0 highest submission", a["queue0_submission"], b["queue0_submission"]),
        ("queue-0 last advanced at", fmt(a["queue0_last_advance_t"], "%.0f"), fmt(b["queue0_last_advance_t"], "%.0f")),
        ("log ends at", fmt(a["log_end_t"], "%.0f"), fmt(b["log_end_t"], "%.0f")),
        ("presents < 5 fps from", fmt(a["presents_stop_t"], "%.0f"), fmt(b["presents_stop_t"], "%.0f")),
        ("Vulkan.ComputePipeline s", "%.0f (summary to %s s)" % (a["compute_pipeline_s"], fmt(a["summary_window_s"], "%.0f")),
         "%.0f (summary to %s s)" % (b["compute_pipeline_s"], fmt(b["summary_window_s"], "%.0f"))),
        ("100k+ word builds (log)", "%d, %.0f s" % (a["builds_logged"], a["log_build_s"]), "%d, %.0f s" % (b["builds_logged"], b["log_build_s"])),
        ("builds never finished", len(a["unfinished_builds"]), len(b["unfinished_builds"])),
        ("skipped dispatches q0 / all", "%d / %d" % (a["skipped_dispatches_q0"], a["skipped_dispatches_all"]),
         "%d / %d" % (b["skipped_dispatches_q0"], b["skipped_dispatches_all"])),
        ("'skipping while it builds' lines", a["skipping_events"], b["skipping_events"]),
        ("lookahead hits / misses", "%d / %d" % (a["lookahead_hits"], a["lookahead_misses"]),
         "%d / %d" % (b["lookahead_hits"], b["lookahead_misses"])),
        ("RAM peak private MiB", fmt(ra.get("peak_private_mib")), fmt(rb.get("peak_private_mib"))),
        ("RAM peak working set MiB", fmt(ra.get("peak_working_set_mib")), fmt(rb.get("peak_working_set_mib"))),
    ]
    print("%-34s %-30s %s" % ("", "A", "B"))
    for name, x, y in head:
        print("%-34s %-30s %s" % (name, x, y))
    print()

    print("queue-0 submission by time (every %g s); A+ and B+ count from the [trophy] line; "
          "'*' marks a gap over max(%d, %.0f%% of the larger)" % (args.interval, args.threshold, args.rel * 100))
    print("%8s %8s %8s %8s  %8s %8s %8s" % ("t", "A", "B", "B-A", "A+", "B+", "B+-A+"))
    last = None
    for r in rows:
        key = (r["a"], r["b"])
        if key == last and r is not rows[-1]:
            continue
        last = key
        since = ""
        if r["a_since"] is not None:
            since = "%8d %8d %+8d %s" % (r["a_since"], r["b_since"], r["b_since"] - r["a_since"], "*" if r["diverged_since"] else "")
        print("%8.0f %8d %8d %+8d %s %s" % (r["t"], r["a"], r["b"], r["diff"], "*" if r["diverged"] else " ", since))
    print("(rows where neither run moved are left out)")
    for name, row, ka, kb in (("absolute", first, "a", "b"), ("since [trophy]", first_since, "a_since", "b_since")):
        if row:
            print("first divergence, %s: t=%.0f s, A at %d, B at %d" % (name, row["t"], row[ka], row[kb]))
        else:
            print("first divergence, %s: none beyond the threshold" % name)
    print()

    for label, r in (("A", a), ("B", b)):
        e = r["event"]
        if not e:
            print("%s: no fault, and queue 0 kept advancing to the end of the log" % label)
            print()
            continue
        print("%s: first %s at t=%s s (run.log line %d)" % (label, e["kind"], fmt(e["t"], "%.0f"), e["line"]))
        for l in e["text"]:
            print("   | " + l)
        if e["building_at"]:
            print("   builds started and never finished by then:")
            for u in e["building_at"][-args.last_builds:]:
                print("     t=%6s  %-14s %7d words" % (fmt(u["t"], "%.0f"), u["program"], u["words"]))
        print("   last %d pipeline builds before it:" % len(e["builds_before"]))
        for x in e["builds_before"]:
            print("     t=%6s  %-14s %7d words %7d ms" % (fmt(x["t"], "%.0f"), x["program"], x["words"], x["ms"]))
        older = [x for x in e["slow_builds_before"] if x not in e["builds_before"]]
        if older:
            print("   earlier builds over %g s:" % args.stall)
            for x in older:
                print("     t=%6s  %-14s %7d words %7d ms" % (fmt(x["t"], "%.0f"), x["program"], x["words"], x["ms"]))
        print("   'skipping the dispatches while its pipeline builds': %d before it; last:" % e["skipping_count"])
        for x in e["skipping_before"]:
            print("     t=%6s  %-14s %7d words" % (fmt(x["t"], "%.0f"), x["program"], x["words"]))
        if e["skipped_dispatches_last_reports"]:
            print("   last [packets] reports with skipped dispatches:")
            for x in e["skipped_dispatches_last_reports"]:
                print("     t=%6s  queue %-5s skipped %d" % (fmt(x["t"], "%.0f"), x["queue"], x["skipped"]))
        if e["queue0_stalls_before"]:
            print("   queue-0 stalls over %g s before it:" % args.stall)
            for x in e["queue0_stalls_before"]:
                print("     t=%6s..%-6s %5.0f s at submission %d" % (fmt(x["from_t"], "%.0f"), fmt(x["to_t"], "%.0f"), x["gap_s"], x["submission"]))
        print()

    print("slowest pipeline builds (top %d of each, matched by program address; t = slowest build)" % args.top)
    print("%-16s %8s %9s %9s %7s %7s" % ("program", "words", "A ms", "B ms", "A t", "B t"))
    for r in comp:
        print("%-16s %8d %9s %9s %7s %7s" % (r["program"], r["words"], fmt(r["a_ms"]), fmt(r["b_ms"]), fmt(r["a_t"], "%.0f"), fmt(r["b_t"], "%.0f")))
    print()

    if builds:
        print("build differences:")
        for d in builds:
            print("   %-24s A=%s  B=%s" % (d["key"], d["a"], d["b"]))
    if envs:
        print("env differences:")
        for d in envs:
            print("   %-40s A=%s  B=%s" % (d["key"], fmt(d["a"]), fmt(d["b"])))
    if not builds and not envs:
        print("no env or build differences recorded")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--last", action="store_true", help="compare the two newest runs")
    parser.add_argument("--runs-root", default=RUNS_ROOT)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--interval", type=float, default=30.0, help="timeline step in seconds")
    parser.add_argument("--threshold", type=int, default=100, help="divergence in submissions (absolute floor)")
    parser.add_argument("--rel", type=float, default=0.10, help="divergence as a share of the larger run")
    parser.add_argument("--stall", type=float, default=20.0, help="seconds: queue-0 stall and slow-build cut-off")
    parser.add_argument("--last-builds", type=int, default=6)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    if args.last:
        paths = newest_runs(args.runs_root)
    elif len(args.runs) == 2:
        paths = [resolve(r, args.runs_root) for r in args.runs]
    else:
        parser.error("give RUN_A RUN_B or --last")
    a, b = (parse(p, args) for p in paths)
    rows, first, first_since = timeline(a, b, args)
    comp = compiles(a, b, args.top)
    envs, builds = env_diff(a, b)
    if args.json:
        out = {"a": {k: v for k, v in a.items() if k not in ("progress", "builds", "env")},
               "b": {k: v for k, v in b.items() if k not in ("progress", "builds", "env")},
               "timeline": rows, "first_divergence": first, "first_divergence_since_trophy": first_since, "compiles": comp, "env_diff": envs, "build_diff": builds}
        json.dump(out, sys.stdout, indent=1)
        print()
    else:
        print_report(a, b, rows, first, first_since, comp, envs, builds, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
