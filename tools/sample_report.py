import argparse
import bisect
import collections
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import symbolize_samples

DESCRIPTION = """Turns the segment files the Windows samplers write (APS5_SAMPLE_THREADS or APS5_SAMPLE_WORKER, split per
pass by the frame replay tool's --profile) into the hotspot tables of one replayed frame.

Input: <name>.<segment>.collapsed.txt. Every line is 'thread;frame;...;frame count' (APS5_SAMPLE_THREADS) or
'frame;...;frame count' (APS5_SAMPLE_WORKER, one thread), root first, each frame module+0xRVA.

Frames of a module that carries DWARF line tables (a build with -g) are symbolized with addr2line, which also expands
inlined calls into frames of their own, so a function's inclusive count includes the time it was inlined into
another one. Frames of any other module use its COFF symbol table or export table (tools/symbolize_samples.py).
Return addresses are looked up one byte back so a call at the end of a function names the caller.

A sample whose leaf frame is a Windows wait or yield (NtWaitForSingleObject and the like) is blocked time, not CPU.
Tables show blocked time apart. Counts are scaled to milliseconds with --wall-ms (the pass's wall time: samples are
a fraction of it) or, without it, with the nominal --interval-us.

--phases maps the samples of a thread that runs queue packets onto the driver's phase timers: the line of the
Driver::dispatch or Driver::draw frame is matched with the next phaseTiming.Phase(...) marker of the same source
file, which is the phase the driver's own timer would have charged that code to."""

WAIT_LEAVES = {
    "NtWaitForSingleObject", "NtWaitForMultipleObjects", "NtDelayExecution", "NtWaitForAlertByThreadId",
    "NtYieldExecution", "NtRemoveIoCompletion", "NtRemoveIoCompletionEx", "NtWaitForWorkViaWorkerFactory",
    "NtWaitForKeyedEvent", "NtWaitForAddressEx", "ZwWaitForSingleObject", "ZwWaitForMultipleObjects",
    "ZwDelayExecution", "ZwWaitForAlertByThreadId", "ZwYieldExecution", "NtSignalAndWaitForSingleObject",
    "NtUserMsgWaitForMultipleObjectsEx", "NtUserWaitMessage", "NtUserGetMessage", "NtUserPeekMessage", "NtWaitForMultipleObjects32", "SwitchToThread", "NtTestAlert",
}


def read_pe_header(path):
    data = Path(path).read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    optional = pe + 24
    image_base = struct.unpack_from("<Q", data, optional + 24)[0]
    size = struct.unpack_from("<I", data, optional + 56)[0]
    timestamp = struct.unpack_from("<I", data, pe + 8)[0]
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    names = []
    for index in range(sections):
        entry = optional + optional_size + index * 40
        names.append(data[entry:entry + 8].rstrip(b"\0").decode("ascii", "replace"))
    return image_base, size, timestamp, names


def text_digest(path):
    data = Path(path).read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    for index in range(sections):
        entry = pe + 24 + optional_size + index * 40
        if data[entry:entry + 8].rstrip(b"\0") == b".text":
            size, _, raw_size, raw_pointer = struct.unpack_from("<IIII", data, entry + 8)
            return hashlib.sha256(data[raw_pointer:raw_pointer + raw_size]).hexdigest()
    return None


def has_dwarf(path):
    try:
        return any(name.startswith("/") or name.startswith(".debug_line") for name in read_pe_header(path)[3])
    except (OSError, struct.error):
        return False


class Frame:
    __slots__ = ("function", "file", "line", "module", "inlined")

    def __init__(self, function, file, line, module, inlined):
        self.function = function
        self.file = file
        self.line = line
        self.module = module
        self.inlined = inlined


OPERATOR_TOKENS = ("operator<<=", "operator>>=", "operator<=>", "operator<<", "operator>>", "operator<=", "operator>=", "operator->*", "operator->", "operator<", "operator>", "operator()")


def strip_templates(text):
    protected = {}
    for index, token in enumerate(OPERATOR_TOKENS):
        marker = f"\x00{index}\x00"
        protected[marker] = token
        text = text.replace(token, marker)
    result = []
    depth = 0
    for character in text:
        if character == "<":
            depth += 1
        elif character == ">" and depth:
            depth -= 1
        elif depth == 0:
            result.append(character)
    text = "".join(result)
    for marker, token in protected.items():
        text = text.replace(marker, token)
    return text


def short_function(name):
    text = name.strip()
    text = strip_templates(text)
    if text.endswith(")") or ") const" in text:
        depth = 0
        for index in range(len(text) - 1, -1, -1):
            character = text[index]
            if character == ")":
                depth += 1
            elif character == "(":
                depth -= 1
                if depth == 0:
                    if text[:index].endswith("operator"):
                        break
                    text = text[:index]
                    break
    text = re.sub(r"^(?:(?:static|virtual|inline)\s+)+", "", text)
    text = text.replace("AgcDriver::DriverDetail::", "").replace("AgcDriver::", "").replace("(anonymous namespace)::", "").replace("ShaderRecompiler::", "SR::")
    text = re.sub(r"^[\w:\s\*&,]+? ((?:\w+::)+~?\w+)$", r"\1", text)
    return text if len(text) <= 100 else text[:97] + "..."


def display_name(frame):
    name = short_function(frame.function)
    generic = name in ("operator()", "operator[]", "") or "{lambda" in name or name.startswith("<lambda") or name.endswith("::operator()")
    if generic and frame.file not in ("??", ""):
        name += f" [{Path(frame.file).name}:{frame.line}]"
    return name


class Resolver:
    def __init__(self, libs, headers, symbols, demangle):
        self.libs = [Path(directory) for directory in libs]
        self.symbol_dirs = [Path(directory) for directory in symbols]
        self.headers = headers
        self.cache = {}
        self.dwarf = {}
        self.symbolizer = symbolize_samples.Symbolizer([str(directory) for directory in self.libs], headers, demangle=demangle, warn=lambda text: print("warning: " + text, file=sys.stderr), unverified=False)
        self.addr2line = shutil.which("addr2line")
        self.warned = set()

    def find(self, name):
        for directory in self.libs:
            path = directory / name
            if path.exists():
                return path
        return None

    def prepare(self, wanted):
        by_module = collections.defaultdict(set)
        for module, rva in wanted:
            by_module[module].add(rva)
        for module, addresses in by_module.items():
            path = self.find(module)
            if path is None or self.addr2line is None:
                continue
            image_base, size, timestamp, _ = read_pe_header(path)
            recorded = self.headers.get(module.lower())
            for directory in self.symbol_dirs:
                candidate = directory / module
                if candidate.exists() and has_dwarf(candidate):
                    other_base, other_size, other_timestamp, _ = read_pe_header(candidate)
                    if other_base == image_base and text_digest(candidate) == text_digest(path):
                        path = candidate
                        size = recorded[0] if recorded and recorded is not False else size
                        break
            if not has_dwarf(path):
                continue
            if recorded and recorded is not False and recorded != (size, timestamp):
                print(f"warning: {module}: {path} does not match the sampled module (size/timestamp), not symbolized", file=sys.stderr)
                continue
            self.dwarf[module] = True
            ordered = sorted(addresses)
            for start in range(0, len(ordered), 4000):
                chunk = ordered[start:start + 4000]
                arguments = [self.addr2line, "-a", "-f", "-i", "-C", "-e", str(path)] + [f"0x{image_base + rva:x}" for rva in chunk]
                result = subprocess.run(arguments, capture_output=True, text=True, encoding="utf-8", errors="replace")
                self.parse_addr2line(module, chunk, result.stdout.splitlines(), image_base)

    def parse_addr2line(self, module, chunk, lines, image_base):
        current = None
        frames = []
        pending = None
        for line in lines:
            if re.fullmatch(r"0x[0-9a-fA-F]+", line.strip()):
                if current is not None:
                    self.cache[(module, current)] = frames
                current = int(line, 16) - image_base
                frames = []
                pending = None
                continue
            if pending is None:
                pending = line.strip()
                continue
            location = line.strip()
            file, _, number = location.rpartition(":")
            number = number.split(" ")[0]
            if not number.isdigit():
                file, number = location, "0"
            frames.append(Frame(pending, file.replace("\\", "/"), int(number), module, bool(frames)))
            pending = None
        if current is not None:
            self.cache[(module, current)] = frames

    def frames(self, module, rva, leaf):
        lookup = rva if leaf else rva - 1
        key = (module, lookup)
        if key in self.cache:
            result = self.cache[key]
            if result and result[0].function != "??":
                return result
        symbol = self.symbolizer.resolve_frame(f"{module}+0x{lookup:x}")
        if symbol is None:
            return [Frame(f"{module}+0x{lookup:x}", "??", 0, module, False)]
        name = self.symbolizer.pretty(symbol[1])
        if name.startswith("~"):
            name = module.lower() + "~" + name[1:]
        return [Frame(name, "??", 0, module, False)]


def parse_headers(path):
    headers = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# module "):
            fields = line.split()
            headers[fields[2].lower()] = (int(fields[3], 16), int(fields[4], 16))
    return headers


def parse_stacks(path):
    stacks = []
    interval = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# samples="):
            interval["worker thread"] = {item.split("=")[0]: float(item.split("=")[1]) for item in line.split()[1:] if "=" in item}
            continue
        if line.startswith("# thread "):
            fields = line.split()
            interval[fields[2]] = {item.split("=")[0]: float(item.split("=")[1]) for item in fields[3:] if "=" in item}
            continue
        if not line or line.startswith("#"):
            continue
        body, _, count = line.rpartition(" ")
        parts = body.split(";")
        thread = None
        if parts and "+0x" not in parts[0] and parts[0] != "[truncated]":
            thread = parts[0]
            parts = parts[1:]
        frames = []
        truncated = False
        for part in parts:
            if part == "[truncated]":
                truncated = True
                continue
            module, _, offset = part.partition("+0x")
            frames.append((module, int(offset, 16)))
        stacks.append((thread, frames, int(count), truncated))
    return stacks, interval


class Logical:
    def __init__(self):
        self.self_counts = collections.Counter()
        self.inclusive = collections.Counter()
        self.physical_self = collections.Counter()
        self.blocked_self = collections.Counter()
        self.total = 0
        self.blocked = 0


def expand(resolver, frames):
    logical = []
    physical = []
    last = len(frames) - 1
    for position, (module, rva) in enumerate(frames):
        chain = resolver.frames(module, rva, position == last)
        physical.append(chain[-1])
        for frame in reversed(chain):
            logical.append(frame)
    return logical, physical


def is_blocked(leaf):
    name = leaf.function.split("~")[-1]
    if name.startswith("Zw"):
        name = "Nt" + name[2:]
    return name in WAIT_LEAVES


def accumulate(resolver, stacks, selector):
    result = Logical()
    for thread, frames, count, truncated in stacks:
        if not frames or not selector(thread):
            continue
        logical, physical = expand(resolver, frames)
        leaf = logical[-1]
        blocked = is_blocked(physical[-1])
        result.total += count
        names = [display_name(frame) for frame in logical]
        if blocked:
            result.blocked += count
            key = display_name(physical[-1]) + " <- " + (display_name(physical[-2]) if len(physical) > 1 else "?")
            result.blocked_self[key] += count
            continue
        result.self_counts[names[-1]] += count
        result.physical_self[display_name(physical[-1])] += count
        for name in set(names):
            result.inclusive[name] += count
    return result


def source_files(source_roots, names):
    found = {}
    for root in source_roots:
        for path in Path(root).rglob("*"):
            if path.is_file() and path.name in names:
                found[path.name] = path
    return found


def load_markers(source_roots):
    markers = {}
    seen = set()
    for root in source_roots:
        for path in Path(root).rglob("*.cpp"):
            if path in seen:
                continue
            seen.add(path)
            text = path.read_text(encoding="utf-8", errors="replace")
            if "phaseTiming.Phase(" not in text:
                continue
            current = None
            for number, line in enumerate(text.splitlines(), 1):
                definition = re.match(r"^[A-Za-z_][^;]*?\b(?:\w+::)+(\w+)\(.*\)\s*(?:const\s*)?(?:noexcept\s*)?\{$", line)
                if definition:
                    current = definition.group(1)
                match = re.search(r"phaseTiming\.Phase\((\w+)\)", line)
                if match and current:
                    markers.setdefault((path.name, current), []).append((number, match.group(1)))
    return markers


def phase_names(source_roots):
    names = {}
    for root in source_roots:
        for path in Path(root).rglob("*Timing.hpp"):
            text = path.read_text(encoding="utf-8", errors="replace")
            for enum_name, array_name in (("DriverPhase", "DriverPhaseNames"), ("DrawDriverPhase", "DrawDriverPhaseNames")):
                enum = re.search(r"enum " + enum_name + r" \{([^}]*)\}", text)
                labels = re.search(array_name + r"\[\w+\] = \{([^}]*)\}", text)
                if enum and labels:
                    keys = [item.strip() for item in enum.group(1).split(",")][:-1]
                    names.update(zip(keys, re.findall(r'"([^"]*)"', labels.group(1))))
    return names


def phase_of(markers, names, frame, function):
    found = markers.get((Path(frame.file).name, function))
    if not found:
        return None
    lines = [line for line, _ in found]
    index = bisect.bisect_left(lines, frame.line)
    if index >= len(found):
        return None
    return names.get(found[index][1], found[index][1])


AHEAD_FILES = {"DispatchAhead.cpp", "ComputeLookahead.cpp", "ComputeAhead.cpp"}
DRIVER = "AgcDriver::DriverDetail::Driver::"


def function_key(frame):
    name = frame.function
    if not name.startswith(DRIVER):
        return None
    return name[len(DRIVER):].split("(")[0]


def classify(logical, markers):
    functions = [function_key(frame) for frame in logical]
    if "dispatchIndirect" in functions:
        kind = "indirect dispatch"
    elif "dispatch" in functions:
        kind = "direct dispatch"
    elif "finishDraw" in functions or "draw" in functions:
        kind = "draw"
    else:
        kind = None
    if kind is not None:
        for position in range(len(logical) - 1, -1, -1):
            key = functions[position]
            if key is not None and (Path(logical[position].file).name, key) in markers:
                return kind, position, logical[position], key
        return kind, None, None, None
    for frame in logical:
        if Path(frame.file).name in AHEAD_FILES:
            return "ahead step", None, None, None
    return "other", None, None, None


def phase_report(resolver, stacks, selector, markers, names):
    totals = collections.Counter()
    by_phase_self = collections.defaultdict(collections.Counter)
    by_phase_inclusive = collections.defaultdict(collections.Counter)
    for thread, frames, count, truncated in stacks:
        if not frames or not selector(thread):
            continue
        logical, physical = expand(resolver, frames)
        blocked = is_blocked(physical[-1])
        kind, position, frame, function = classify(logical, markers)
        if frame is None:
            label = (kind, "-" if kind in ("ahead step", "other") else "outside a phase marker")
            start = 0
        else:
            label = (kind, phase_of(markers, names, frame, function) or "after the last marker")
            start = position + 1
        totals[label] += count
        if blocked:
            by_phase_self[label]["(blocked) " + display_name(physical[-1]) + " <- " + (display_name(physical[-2]) if len(physical) > 1 else "?")] += count
            continue
        by_phase_self[label][display_name(logical[-1])] += count
        for name in {display_name(item) for item in logical[start:]}:
            by_phase_inclusive[label][name] += count
    return totals, by_phase_self, by_phase_inclusive


def milliseconds(count, total, wall_ms, interval_ms):
    if wall_ms and total:
        return count * wall_ms / total
    return count * interval_ms


def noisy(name):
    return name.startswith("std::") or name.startswith("__gnu_cxx::") or name.startswith("_Z") or name.startswith("SR::Detail::runOnce") or name.startswith("timed")


def table(title, counter, total, wall_ms, interval_ms, top, skip_noise=False):
    lines = [f"### {title}", "", "| rank | function | ms | share |", "|---:|---|---:|---:|"]
    shown = 0
    for name, count in counter.most_common():
        if skip_noise and noisy(name):
            continue
        shown += 1
        lines.append(f"| {shown} | `{name}` | {milliseconds(count, total, wall_ms, interval_ms):.0f} | {100.0 * count / total:.1f}% |")
        if shown >= top:
            break
    lines.append("")
    return lines


def lab_phase_totals(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    counters = data["passes"][-1]["total"]["counters"]
    wall = data["passes"][-1]["total"]["wall_ms"]
    return counters, wall


def main(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("collapsed", help="<name>.<segment>.collapsed.txt written by a sampler")
    parser.add_argument("--libs", action="append", required=True, help="directory holding the modules that ran (repeatable)")
    parser.add_argument("--symbols", action="append", default=[], help="directory of unstripped copies (with DWARF) of modules in --libs that ran stripped; matched by name, image base and timestamp")
    parser.add_argument("--source", action="append", default=[], help="source directory holding the Phase markers (repeatable)")
    parser.add_argument("--thread", default=None, help="thread label prefix of the thread to report, e.g. qworker_0x0-")
    parser.add_argument("--wall-ms", type=float, default=0.0, help="wall time of the segment, to scale samples to milliseconds")
    parser.add_argument("--interval-us", type=float, default=1000.0, help="nominal sampling interval when --wall-ms is not given")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--phases", action="store_true", help="also split the thread's time by driver phase")
    parser.add_argument("--lab-json", help="the --profile-json file of the same run, to show the driver's own phase timers beside the samples")
    parser.add_argument("--by-thread", action="store_true", help="list the busiest threads by name with their hottest functions")
    parser.add_argument("--lines", action="append", default=[], help="also list the source lines of this function that the samples were in or below (repeatable; e.g. Driver::tagVariantRuns)")
    parser.add_argument("--json", help="write the counts to this file")
    parser.add_argument("--demangle", action="store_true", default=True)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    headers = parse_headers(args.collapsed)
    stacks, thread_stats = parse_stacks(args.collapsed)
    resolver = Resolver(args.libs, headers, args.symbols, args.demangle)
    wanted = set()
    for thread, frames, count, truncated in stacks:
        for position, (module, rva) in enumerate(frames):
            wanted.add((module, rva if position == len(frames) - 1 else rva - 1))
    resolver.prepare(wanted)
    selector = (lambda thread: thread is not None and thread.startswith(args.thread)) if args.thread else (lambda thread: True)
    result = accumulate(resolver, stacks, selector)
    members = {thread for thread, frames, count, cut in stacks if frames and selector(thread)}
    base = result.total / max(len(members), 1)
    interval_ms = args.interval_us / 1000.0
    wall_ms = args.wall_ms
    counters = None
    if args.lab_json:
        counters, lab_wall = lab_phase_totals(args.lab_json)
        wall_ms = wall_ms or lab_wall
    out = []
    truncated = sum(count for thread, frames, count, cut in stacks if cut and selector(thread))
    out.append(f"{len(members)} thread(s); ms and shares below are thread-milliseconds, shares of the pass's wall time (200% = two cores' worth); {result.total} samples over {wall_ms:.0f} ms of wall time ({wall_ms / max(base, 1):.2f} ms between samples of one thread); {result.blocked} blocked ({100.0 * result.blocked / max(result.total, 1):.1f}%), {truncated} with a stack deeper than the sampler's limit (their outermost frames are cut)")
    for label, stats in thread_stats.items():
        if len(members) <= 4 and (args.thread is None or label.startswith(args.thread)):
            out.append(f"{label}: " + ", ".join(f"{key} {value:g}" for key, value in stats.items()))
    out.append("")
    out += table("inclusive time, running or blocked below the function (std:: internals hidden)", result.inclusive, base, wall_ms, interval_ms, args.top, True)
    out += table("self time, running (innermost inlined function)", result.self_counts, base, wall_ms, interval_ms, args.top)
    out += table("self time by physical function (inlined callees included), running", result.physical_self, base, wall_ms, interval_ms, args.top)
    out += table("blocked self time (wait function <- caller)", result.blocked_self, base, wall_ms, interval_ms, 12)
    if args.phases:
        names = phase_names(args.source)
        markers = load_markers(args.source)
        totals, by_self, by_inclusive = phase_report(resolver, stacks, selector, markers, names)
        out.append("### samples by item and driver phase")
        out.append("")
        out.append("| item | phase | sampled ms | share | driver timer ms |")
        out.append("|---|---|---:|---:|---:|")
        timer_keys = {"direct dispatch": "dispatch.q0direct.phase.{}.ms", "indirect dispatch": "dispatch.q0indirect.phase.{}.ms", "draw": "draw.phase.{}.ms"}
        for (kind, phase), count in totals.most_common():
            timer = ""
            if counters is not None and kind in timer_keys:
                timer = f"{counters.get(timer_keys[kind].format(phase), 0.0):.0f}"
            out.append(f"| {kind} | {phase} | {milliseconds(count, base, wall_ms, interval_ms):.0f} | {100.0 * count / base:.1f}% | {timer} |")
        out.append("")
        for label, count in totals.most_common(14):
            out += table(f"{label[0]} / {label[1]}: inclusive below the phase ({milliseconds(count, base, wall_ms, interval_ms):.0f} ms in total)", by_inclusive[label], base, wall_ms, interval_ms, 10, True)
            out += table(f"{label[0]} / {label[1]}: self", by_self[label], base, wall_ms, interval_ms, 8)
    if args.by_thread:
        groups = collections.defaultdict(lambda: [0, 0, collections.Counter(), set()])
        for thread, frames, count, truncated in stacks:
            if not frames or thread is None:
                continue
            group = groups[re.sub(r"-\d+$", "", thread)]
            logical, physical = expand(resolver, frames)
            group[0] += count
            group[3].add(thread)
            if is_blocked(physical[-1]):
                group[1] += count
            else:
                group[2][display_name(logical[-1])] += count
        out.append("### threads by name: share of samples running (not blocked on a wait), and their hottest self functions")
        out.append("")
        out.append("| thread name | threads | samples | running | running ms (sum over threads) | hottest self functions |")
        out.append("|---|---:|---:|---:|---:|---|")
        busy = sorted(groups.items(), key=lambda item: item[1][0] - item[1][1], reverse=True)
        for name, (total, blocked_count, selfs, members) in busy[:args.top]:
            running_count = total - blocked_count
            if running_count == 0:
                continue
            per_thread = total / len(members)
            top = ", ".join(f"{function} {100.0 * count / running_count:.0f}%" for function, count in selfs.most_common(3))
            out.append(f"| {name} | {len(members)} | {total} | {100.0 * running_count / total:.1f}% | {running_count * wall_ms / per_thread:.0f} | {top} |")
        out.append("")
    for function in args.lines:
        by_line = collections.Counter()
        for thread, frames, count, truncated in stacks:
            if not frames or not selector(thread):
                continue
            logical, physical = expand(resolver, frames)
            for frame in reversed(logical):
                name = short_function(frame.function)
                if name == function or name.endswith("::" + function):
                    by_line[f"{Path(frame.file).name}:{frame.line}"] += count
                    break
        out += table(f"lines of {function} on the stack (innermost occurrence)", by_line, base, wall_ms, interval_ms, 12)
    print("\n".join(out))
    if args.json:
        Path(args.json).write_text(json.dumps({"total": result.total, "blocked": result.blocked, "wall_ms": wall_ms, "self": result.self_counts.most_common(300), "inclusive": result.inclusive.most_common(300), "blocked_self": result.blocked_self.most_common(50)}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
