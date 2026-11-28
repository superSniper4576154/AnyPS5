#!/usr/bin/env python3
"""pick_replay_set.py - copy a fixed, representative sample of compute-ahead recipes for offline replay.

The game prunes shader_cache/compute-ahead to 1024 recipes while it runs, so the replay works on a
copy. One recipe per program address (newest run wins), spread over size buckets:
giants (>= 800k words), large (500k-800k), mid (200k-500k) and small (< 200k).

    python tools/ppsa/pick_replay_set.py SOURCE_DIR DEST_DIR [--giants 8 --large 5 --mid 5 --small 6]
"""
import argparse
import json
import os
import shutil
import struct
import sys

HEADER = struct.Struct('<IIQQQQQQQQQQ')
MAGIC = 0x44484141


def headers(directory):
    for name in sorted(os.listdir(directory)):
        if not name.endswith('.ahead'):
            continue
        path = os.path.join(directory, name)
        with open(path, 'rb') as f:
            raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            continue
        magic, fmt, version, run, seq, address, words, low, high, text, payload, _ = HEADER.unpack(raw)
        if magic != MAGIC:
            continue
        yield {'name': name, 'path': path, 'source_version': version, 'run': run, 'sequence': seq,
               'address': address, 'words': words, 'identity': '%016x%016x' % (high, low)}


def spread(items, count):
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return items
    step = (len(items) - 1) / (count - 1) if count > 1 else 0
    return [items[round(i * step)] for i in range(count)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('dest')
    parser.add_argument('--giants', type=int, default=8)
    parser.add_argument('--large', type=int, default=5)
    parser.add_argument('--mid', type=int, default=5)
    parser.add_argument('--small', type=int, default=6)
    args = parser.parse_args()
    newest = {}
    for h in headers(args.source):
        key = h['address']
        if key not in newest or (h['run'], -h['sequence']) > (newest[key]['run'], -newest[key]['sequence']):
            newest[key] = h
    programs = sorted(newest.values(), key=lambda h: h['words'], reverse=True)
    buckets = [
        ('giant', [h for h in programs if h['words'] >= 800000], args.giants),
        ('large', [h for h in programs if 500000 <= h['words'] < 800000], args.large),
        ('mid', [h for h in programs if 200000 <= h['words'] < 500000], args.mid),
        ('small', [h for h in programs if h['words'] < 200000], args.small),
    ]
    os.makedirs(args.dest, exist_ok=True)
    manifest = []
    for bucket, items, count in buckets:
        for h in spread(items, count):
            shutil.copy2(h['path'], os.path.join(args.dest, h['name']))
            manifest.append({k: v for k, v in h.items() if k != 'path'} | {'bucket': bucket})
    with open(os.path.join(args.dest, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)
    print('%d programs in %s; copied %d recipes to %s' % (len(programs), args.source, len(manifest), args.dest))
    for m in manifest:
        print('  %-6s %8d words  0x%x  %s' % (m['bucket'], m['words'], m['address'], m['name']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
