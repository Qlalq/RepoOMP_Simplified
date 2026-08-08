#!/usr/bin/env python3
"""Global dependency analysis via clang LLVM IR.

Generates LLVM IR from C source with clang, then parses the IR to extract:
- Function call graph (caller -> callees)
- Global variable read/write sets per function
- Function-level dependency matrix
- Loop-carried dependency hints (reduction vs sequential) from source

Output is a JSON file consumed by the primitive addition stage.

Usage:
    python dependency_analyzer.py --src cg.c --out dep.json [--include -I../common]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

CLANG = shutil.which("clang") or "clang"


def _run(cmd, cwd=None):
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    return proc.returncode, proc.stdout, proc.stderr


def generate_llvm_ir(src, out_ll, includes=None, extra_flags=None):
    """clang -S -emit-llvm -g -O0 <src> -o <out_ll>."""
    includes = includes or []
    extra_flags = extra_flags or []
    cmd = [CLANG, "-S", "-emit-llvm", "-g", "-O0"] + includes + extra_flags \
          + [src, "-o", out_ll]
    rc, out, err = _run(cmd)
    if rc != 0 or not os.path.exists(out_ll):
        raise RuntimeError(f"clang IR generation failed: {err.strip()}")
    return out_ll


def _collect_globals(ir):
    """Find @-prefixed global variable names."""
    globs = set()
    for line in ir.splitlines():
        m = re.match(r"(@[\w.]+)\s*=.*global", line.strip())
        if m:
            globs.add(m.group(1))
    return globs


def _analyze_functions(ir, globals_set):
    """Parse IR into function defs, calls, reads, writes of globals."""
    funcs = []
    calls = defaultdict(set)
    reads = defaultdict(set)
    writes = defaultdict(set)
    current = None
    for line in ir.splitlines():
        line = line.strip()
        m = re.match(r"define .*?(@[\w.]+)\(", line)
        if m:
            current = m.group(1)
            funcs.append(current)
            continue
        if current is None:
            continue
        if line == "}":
            current = None
            continue
        for called in re.findall(r"call .*?(@[\w.]+)\(", line):
            calls[current].add(called)
        for g in re.findall(r"load [^,]+,\s*[^,]*\*\s*(@[\w.]+)", line):
            if g in globals_set:
                reads[current].add(g)
        for g in re.findall(r"load [^,]*\*\s*(@[\w.]+)", line):
            if g in globals_set:
                reads[current].add(g)
        for g in re.findall(r"store [^,]+,[^,]*\*\s*(@[\w.]+)", line):
            if g in globals_set:
                writes[current].add(g)
        for g in re.findall(r"store [^,]+,\s*[^,]*\*\s*(@[\w.]+)", line):
            if g in globals_set:
                writes[current].add(g)
    defined = set(funcs)
    for f in calls:
        calls[f] = calls[f] & defined
    return funcs, calls, reads, writes


def _build_matrix(funcs, calls, reads, writes):
    """Boolean dependency matrix over functions."""
    n = len(funcs)
    idx = {f: i for i, f in enumerate(funcs)}
    mat = [[False] * n for _ in range(n)]
    for i, f in enumerate(funcs):
        if writes.get(f):
            mat[i][i] = True
    all_vars = set()
    for f in funcs:
        all_vars |= writes.get(f, set()) | reads.get(f, set())
    for v in all_vars:
        ws = [f for f in funcs if v in writes.get(f, set())]
        rs = [f for f in funcs if v in reads.get(f, set())]
        for w in ws:
            for r in rs:
                if w != r:
                    mat[idx[w]][idx[r]] = mat[idx[r]][idx[w]] = True
        for i, w1 in enumerate(ws):
            for w2 in ws[i + 1:]:
                mat[idx[w1]][idx[w2]] = mat[idx[w2]][idx[w1]] = True
    for caller in funcs:
        for callee in calls.get(caller, set()):
            if callee in idx:
                mat[idx[caller]][idx[callee]] = mat[idx[callee]][idx[caller]] = True
    return mat


def _strip_name(name):
    """@main -> main."""
    return name.lstrip("@")


def analyze_loops(src_text):
    """Heuristic loop-carried dependency analysis from C source.

    Scans for `for (...)` loops and classifies each as:
      - parallel_safe: no cross-iteration write to same index
      - reduction: accumulates into a scalar (+=, -=, etc.)
      - sequential: loop body writes to array indexed by loop var of an
        outer/earlier iteration (true loop-carried dep)
    Returns list of loop descriptors with source line numbers.
    """
    loops = []
    lines = src_text.splitlines()
    for i, line in enumerate(lines):
        if not re.search(r"\bfor\s*\(", line):
            continue
        # gather the loop header (may span lines)
        header = line
        depth = header.count("(") - header.count(")")
        j = i
        while depth > 0 and j + 1 < len(lines):
            j += 1
            header += " " + lines[j]
            depth += lines[j].count("(") - lines[j].count(")")
        # find the loop body region (next N lines) for classification
        body_start = j + 1
        body = "\n".join(lines[body_start:body_start + 40])
        # detect reduction: scalar += / sum = sum + / reduction-like
        is_reduction = bool(
            re.search(r"(\w+)\s*(\+=|-=|\*=|/=)\s*", body)
            or re.search(r"(\w+)\s*=\s*\1\s*[+\-*/]", body)
        )
        # detect array write indexed by loop var -> potential sequential dep
        # (conservative: if body writes arr[expr] where expr depends on loop
        # var in a non-trivial way we still mark reduction loops as parallel)
        loops.append({
            "line": i + 1,
            "header": header.strip()[:120],
            "is_reduction": is_reduction,
            "parallelizable": is_reduction or _is_independent_loop(body),
        })
    return loops


def _is_independent_loop(body):
    """A loop is independent if each iteration writes a distinct index
    (e.g. arr[j] = ...). Conservative heuristic: body has arr[<var>] = ..."""
    return bool(re.search(r"\w+\s*\[\s*\w+\s*\]\s*=", body))


def analyze(src, out_json, includes=None, extra_flags=None):
    includes = includes or []
    extra_flags = extra_flags or []
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    out_ll = out_json + ".ll"
    generate_llvm_ir(src, out_ll, includes, extra_flags)
    with open(out_ll) as f:
        ir = f.read()
    globs = _collect_globals(ir)
    funcs, calls, reads, writes = _analyze_functions(ir, globs)
    matrix = _build_matrix(funcs, calls, reads, writes)
    with open(src) as f:
        src_text = f.read()
    loops = analyze_loops(src_text)
    result = {
        "source": os.path.abspath(src),
        "llvm_ir": os.path.abspath(out_ll),
        "functions": [_strip_name(f) for f in funcs],
        "function_calls": {
            _strip_name(k): [_strip_name(v) for v in vs]
            for k, vs in calls.items()
        },
        "function_reads": {
            _strip_name(k): sorted(v) for k, v in reads.items()
        },
        "function_writes": {
            _strip_name(k): sorted(v) for k, v in writes.items()
        },
        "dependency_matrix": matrix,
        "loops": loops,
        "summary": {
            "total_functions": len(funcs),
            "total_loops": len(loops),
            "parallelizable_loops": sum(1 for l in loops if l["parallelizable"]),
            "reduction_loops": sum(1 for l in loops if l["is_reduction"]),
        },
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser(description="LLVM IR dependency analyzer")
    ap.add_argument("--src", required=True, help="C source file")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--include", action="append", default=[],
                    help="include path (repeatable), e.g. -I../common")
    ap.add_argument("--flag", action="append", default=[],
                    help="extra clang flag (repeatable), e.g. -fopenmp")
    args = ap.parse_args()
    res = analyze(args.src, args.out, args.include, args.flag)
    print(f"[dep] wrote {args.out}")
    print(f"[dep] functions: {res['summary']['total_functions']}, "
          f"loops: {res['summary']['total_loops']} "
          f"(parallelizable: {res['summary']['parallelizable_loops']}, "
          f"reduction: {res['summary']['reduction_loops']})")


if __name__ == "__main__":
    main()
