#!/usr/bin/env python3
"""smoke_summary.py - one PASS/FAIL summary of a PPSA38500 smoke run, against a stored baseline.

    python tools/ppsa/smoke_summary.py RUN_DIR [--boot-s S] [--ram-mib M] [--checkpoint-reached]
        [--baseline smoke-baseline.json] [--save-baseline] [--json OUT.json]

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
"""
import argparse
import json
import re
import sys
from pathlib import Path

WATCHDOG_RIP = "app.exe+0x8be3a40"


def measure(run):
    log = run / "run.log"
    text = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
    fatal = next((i for i, l in enumerate(text) if l.startswith("FATAL:")), None)
    if fatal is None:
        ending = "clean"
        detail = ""
    else:
        rip = text[fatal + 1].strip() if fatal + 1 < len(text) else ""
        detail = " ".join(text[fatal:fatal + 4])[:400]
        ending = "watchdog" if WATCHDOG_RIP in rip else "guest-assert" if "int 0x41" in detail else "fatal"
    hits = sum(1 for l in text if l.startswith("[lookahead] program") and "before its dispatch reached it" in l)
    misses = sum(1 for l in text if l.startswith("[lookahead] program") and "no pipeline started ahead" in l)
    serials = [int(m.group(1)) for l in text if (m := re.match(r"\[lookahead\] queue 0x0 submission (\d+)", l))]
    asserts = [l[:200] for l in text if re.search(r"\bassert(ion)? failed\b|GUEST ASSERT", l, re.I)][:5]
    compile_ms = 0.0
    summary = run / "aps5-summary.jsonl"
    if summary.exists():
        for line in summary.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            compile_ms += float(record.get("phase_totals_ms", {}).get("Vulkan.ComputePipeline", 0.0) or 0.0)
    return {"ending": ending, "fatal_detail": detail, "asserts": asserts, "lookahead_hits": hits, "lookahead_misses": misses,
            "compile_s": round(compile_ms / 1000.0, 1), "queue0_submission": max(serials) if serials else 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--boot-s", type=float)
    parser.add_argument("--ram-mib", type=float)
    parser.add_argument("--checkpoint-reached", action="store_true")
    parser.add_argument("--baseline", default=r"E:\raw_dump-pc\replay-set\smoke-baseline.json")
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()
    m = measure(Path(args.run))
    m["boot_s"] = args.boot_s
    m["ram_mib"] = args.ram_mib
    m["checkpoint_reached"] = args.checkpoint_reached
    fails, notes = [], []
    if m["ending"] != "clean":
        fails.append("run ended in %s: %s" % (m["ending"], m["fatal_detail"]))
    for a in m["asserts"]:
        fails.append("assert: " + a)
    if not args.checkpoint_reached:
        fails.append("the checkpoint was not reached (no save/trophy load, or the game exited early)")
    base = None
    if Path(args.baseline).exists() and not args.save_baseline:
        base = json.loads(Path(args.baseline).read_text())
    if base:
        if m["boot_s"] and base.get("boot_s") and m["boot_s"] > 1.5 * base["boot_s"] and m["boot_s"] - base["boot_s"] > 60:
            fails.append("boot %.0f s against %.0f s" % (m["boot_s"], base["boot_s"]))
        if base.get("queue0_submission") and m["queue0_submission"] < 0.8 * base["queue0_submission"]:
            fails.append("queue 0 reached submission %d against %d" % (m["queue0_submission"], base["queue0_submission"]))
        if m["ram_mib"] and base.get("ram_mib") and m["ram_mib"] > 1.25 * base["ram_mib"]:
            fails.append("RAM at the checkpoint %.0f MiB against %.0f MiB" % (m["ram_mib"], base["ram_mib"]))
        if m["lookahead_misses"] > 2 * base.get("lookahead_misses", 0) + 5:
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
    for n in notes:
        print("note: " + n)
    for f in fails:
        print("FAIL: " + f)
    verdict = "FAIL" if fails else "PASS"
    print("SMOKE RUN: %s" % verdict)
    m["verdict"] = verdict
    m["fails"] = fails
    if args.save_baseline and verdict == "PASS":
        Path(args.baseline).write_text(json.dumps(m, indent=1))
        print("baseline saved: " + args.baseline)
    if args.json:
        Path(args.json).write_text(json.dumps(m, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
