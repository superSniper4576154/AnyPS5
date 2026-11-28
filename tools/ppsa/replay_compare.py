#!/usr/bin/env python3
"""replay_compare.py - compare an agc_recipe_replay run with a stored baseline and print PASS/FAIL.

    python tools/ppsa/replay_compare.py BASELINE.jsonl CURRENT.jsonl [--words 2] [--blocks 5]
        [--pipeline 25] [--recompile 50] [--json VERDICT.json]

Per recipe (matched by file name):
  FAIL  replay error, spirv-val failure, SPIR-V words or entry-point blocks grown past the threshold
        (percent), or a two-lane module newly calling a DontInline BDA helper (#27811 hazard).
  WARN  one pipeline compile more than 1.5x and 5 s slower, a hazard the baseline already had.
Totals: FAIL when the summed vkCreateComputePipelines time grows past --pipeline percent or the summed
recompile time past --recompile percent. Exit code 0 = PASS, 1 = FAIL.
"""
import argparse
import json
import sys


def load(path):
    rows, summary = {}, None
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('{'):
                continue
            row = json.loads(line)
            if row.get('summary'):
                summary = row
            else:
                rows[row['recipe']] = row
    return rows, summary


def pct(new, old):
    return 100.0 * (new - old) / old if old else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline')
    parser.add_argument('current')
    parser.add_argument('--words', type=float, default=2.0)
    parser.add_argument('--blocks', type=float, default=5.0)
    parser.add_argument('--pipeline', type=float, default=25.0)
    parser.add_argument('--recompile', type=float, default=50.0)
    parser.add_argument('--json')
    args = parser.parse_args()
    base, base_summary = load(args.baseline)
    cur, cur_summary = load(args.current)
    fails, warns, notes = [], [], []
    totals = {'words': [0, 0], 'main_blocks': [0, 0], 'blocks': [0, 0], 'pipeline_ms': [0.0, 0.0], 'recompile_ms': [0.0, 0.0]}
    identity_changed = 0
    print('%-22s %10s %10s %7s %8s %8s %7s %9s %9s %7s  %s' % ('recipe', 'words', 'base', 'dW%', 'mainBB', 'base', 'dB%', 'pipe s', 'base s', 'dP%', 'val'))
    for name in sorted(base, key=lambda n: -base[n].get('words', 0)):
        b = base[name]
        c = cur.get(name)
        if c is None:
            fails.append('%s: missing from the current run' % name)
            continue
        if 'error' in c:
            if 'error' not in b:
                fails.append('%s: %s failed: %s' % (name, c.get('failed_phase'), c['error'][:300]))
            else:
                warns.append('%s: still fails (%s)' % (name, c['error'][:120]))
            continue
        if 'error' in b:
            notes.append('%s: now replays (baseline failed)' % name)
            continue
        if c.get('spirv_val') == 'fail':
            fails.append('%s: spirv-val failed: %s' % (name, c.get('spirv_val_error', '')[:300]))
        dw = pct(c['words'], b['words'])
        db = pct(c['main_blocks'], b['main_blocks'])
        if dw > args.words:
            fails.append('%s: SPIR-V words %d -> %d (+%.1f%%)' % (name, b['words'], c['words'], dw))
        if db > args.blocks:
            fails.append('%s: entry-point blocks %d -> %d (+%.1f%%)' % (name, b['main_blocks'], c['main_blocks'], db))
        if c.get('hazard_27811') and not b.get('hazard_27811'):
            fails.append('%s: two-lane module now calls DontInline BDA helpers %s (#27811)' % (name, c.get('bda_dont_inline')))
        elif c.get('hazard_27811'):
            warns.append('%s: two-lane module calls DontInline BDA helpers %s (#27811, also in baseline)' % (name, c.get('bda_dont_inline')))
        if c.get('identity') != b.get('identity'):
            identity_changed += 1
        bp, cp = b.get('pipeline_ms'), c.get('pipeline_ms')
        dp = pct(cp, bp) if bp and cp is not None else 0.0
        if bp and cp is not None and cp > 1.5 * bp and cp - bp > 5000:
            warns.append('%s: pipeline compile %.1f s -> %.1f s' % (name, bp / 1000, cp / 1000))
        for key in totals:
            if key in b and key in c and b[key] is not None and c[key] is not None:
                totals[key][0] += b[key]
                totals[key][1] += c[key]
        print('%-22s %10d %10d %+7.1f %8d %8d %+7.1f %9s %9s %+7.1f  %s' % (
            name[:22], c['words'], b['words'], dw, c['main_blocks'], b['main_blocks'], db,
            '%.1f' % (cp / 1000) if cp is not None else '-', '%.1f' % (bp / 1000) if bp else '-', dp, c.get('spirv_val')))
    for name in sorted(set(cur) - set(base)):
        notes.append('%s: not in the baseline (ignored)' % name)
    print()
    for key, (old, new) in totals.items():
        unit = 1000.0 if key.endswith('_ms') else 1.0
        print('total %-13s %14.1f -> %14.1f  (%+.1f%%)' % (key + (' s' if unit != 1 else ''), old / unit, new / unit, pct(new, old)))
    old, new = totals['pipeline_ms']
    if old and pct(new, old) > args.pipeline:
        fails.append('summed vkCreateComputePipelines time %.0f s -> %.0f s (+%.0f%%, limit %.0f%%)' % (old / 1000, new / 1000, pct(new, old), args.pipeline))
    old, new = totals['recompile_ms']
    if old and pct(new, old) > args.recompile:
        fails.append('summed recompile time %.0f s -> %.0f s (+%.0f%%, limit %.0f%%)' % (old / 1000, new / 1000, pct(new, old), args.recompile))
    if identity_changed:
        notes.append('%d of %d pipeline identities changed (the recompiler output differs; expected after a recompiler change)' % (identity_changed, len(base)))
    if cur_summary:
        notes.append('replay wall time %.0f s on %d threads' % (cur_summary.get('wall_s', 0), cur_summary.get('threads', 0)))
    print()
    for n in notes:
        print('note: ' + n)
    for w in warns:
        print('WARN: ' + w)
    for f in fails:
        print('FAIL: ' + f)
    verdict = 'FAIL' if fails else 'PASS'
    print('\nOFFLINE REPLAY: %s (%d fail, %d warn, %d recipes)' % (verdict, len(fails), len(warns), len(base)))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'verdict': verdict, 'fails': fails, 'warns': warns, 'notes': notes,
                       'totals': {k: {'baseline': v[0], 'current': v[1]} for k, v in totals.items()}}, f, indent=1)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
