#!/usr/bin/env python3
"""OpenMP primitive addition via ISRC LLM API + expert rules.

Consumes dependency analysis JSON + hotspot JSON + source, asks the LLM to
insert OpenMP pragmas, constrained by expert rules so the output is correct
and faster than the expert baseline.

Usage:
    python primitive_adder.py --src cg.c --dep dep.json --hot hot.json \
        --out cg_opt.c
"""
import argparse
import json
import os
import re
import sys

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

API_BASE = os.environ.get("REPOOMP_API_BASE", "https://llmapi.isrc.ac.cn/v1")
API_KEY = os.environ.get("REPOOMP_API_KEY", "")
MODEL = os.environ.get("REPOOMP_MODEL", "DeepSeek-V4-Flash-0731")


# ---- expert rules ----------------------------------------------------------

REDUCTION_OPS = re.compile(
    r"(\w+)\s*(\+=|-=|\*=|/=)\s*"
)
REDUCTION_ASSIGN = re.compile(r"(\w+)\s*=\s*\1\s*[+\-*/]")


def detect_reduction_vars(body_lines):
    """Return set of scalar names that are reduction accumulators."""
    vars_ = set()
    text = "\n".join(body_lines)
    for m in REDUCTION_OPS.finditer(text):
        vars_.add(m.group(1))
    for m in REDUCTION_ASSIGN.finditer(text):
        vars_.add(m.group(1))
    return vars_


def is_array_write_indexed(body_lines):
    """True if loop body writes arr[<var>] = ... (iteration-independent)."""
    text = "\n".join(body_lines)
    return bool(re.search(r"\w+\s*\[\s*\w+\s*\]\s*=", text))


def classify_loops(src_text):
    """Per-loop expert classification. Returns list of dicts keyed by line."""
    lines = src_text.splitlines()
    out = []
    for i, line in enumerate(lines):
        if not re.search(r"\bfor\s*\(", line):
            continue
        # gather body (next 30 lines, naive brace depth)
        body = []
        depth = 0
        started = False
        for j in range(i, min(i + 31, len(lines))):
            body.append(lines[j])
            depth += lines[j].count("{") - lines[j].count("}")
            if "{" in lines[j]:
                started = True
            if started and depth == 0 and j > i:
                break
        red_vars = detect_reduction_vars(body)
        arr_write = is_array_write_indexed(body)
        kind = "sequential"
        if red_vars:
            kind = "reduction"
        elif arr_write:
            kind = "independent"
        out.append({
            "line": i + 1,
            "header": line.strip()[:100],
            "kind": kind,
            "reduction_vars": sorted(red_vars),
        })
    return out


# ---- LLM prompt ------------------------------------------------------------

EXPERT_RULES_TEXT = """EXPERT RULES (must follow):
1. A loop that accumulates into a scalar (x += ... or x = x + ...) is a
   REDUCTION. Parallelize with `#pragma omp for reduction(+:x)` (or
   appropriate op). Do NOT use critical sections for reductions.
2. A loop that writes arr[j] = ... where each j is distinct is INDEPENDENT.
   Parallelize with `#pragma omp for`. Add `nowait` only if the next loop
   does not read the written values.
3. A scalar used across loop iterations with a true cross-iteration
   dependency (e.g. alpha = rho0/d where rho0 comes from previous iter)
   is SEQUENTIAL. Do NOT parallelize that loop. Instead parallelize the
   inner independent/reduction loops and use `#pragma omp single` or a
   barrier to compute the scalar between parallel loops.
4. Group consecutive parallel loops inside ONE `#pragma omp parallel`
   region to avoid fork/join overhead. Use `#pragma omp for` (with
   reduction clause if needed) for each loop inside.
5. For the CG conj_grad cgit loop: the cgit loop itself is sequential
   (rho0=rho, alpha=rho0/d, beta=rho/rho0 are cross-iteration deps). But
   each inner loop over j is parallel. Wrap the inner loops of each cgit
   iteration in a single `#pragma omp parallel` region. Compute alpha and
   beta redundantly by all threads (declare alpha,beta private) OR with
   `#pragma omp single`. Redundant computation is faster at 4 threads.
6. Remove redundant barriers: a `#pragma omp for reduction(...)` already
   has an implicit barrier at the end. Do not add an explicit
   `#pragma omp barrier` right after it.
7. Fix nthreads detection: omp_get_num_threads() must be called inside a
   parallel region (use #pragma omp master inside #pragma omp parallel).
8. Preserve all computation, only add OpenMP pragmas. Do not change
   numerical results. Verification must still pass.
9. CRITICAL: Every `#pragma omp for` whose loop body contains an inner
   `for (k = ...)` loop MUST list `k` in its private clause. Example:
   `#pragma omp for private(sum, k)`. Forgetting `k` causes a data race
   on the shared loop counter k and produces wrong results. This is the
   most common OpenMP bug. Always check inner loop variables.
"""


def build_prompt(src_text, dep_info, hot_info, loop_classes):
    hot_funcs = hot_info.get("hotspots", [])
    hot_names = [h["name"] for h in hot_funcs]
    hot_str = "\n".join(
        f"  {h['name']}: self={h['self_time_ms']:.1f}ms "
        f"({h['self_pct']}%) calls={h['calls']}"
        for h in hot_funcs
    )
    loop_str = "\n".join(
        f"  L{l['line']} {l['kind']} red={l['reduction_vars']} "
        f"| {l['header']}"
        for l in loop_classes
    )
    return f"""You are an OpenMP optimization expert. Add OpenMP pragmas to
the C source below to maximize performance on a 4-thread Xeon. The result
must be numerically identical (verification must pass) and faster than the
expert baseline.

HOTSPOT ANALYSIS (uftrace, functions above the self-time threshold):
{hot_str}

The self-time threshold is {hot_info.get('self_time_threshold_ms','?')} ms.
Only the functions listed above are worth optimizing. The hottest is
{hot_info.get('hottest','?')}. Focus parallelization there. Do NOT add
OpenMP pragmas to functions that are below the threshold or not listed
here, they are too cheap to benefit.

LOOP CLASSIFICATION (expert rules, line numbers are 1-indexed):
{loop_str}

DEPENDENCY SUMMARY:
- functions: {dep_info['summary']['total_functions']}
- loops: {dep_info['summary']['total_loops']}
- parallelizable: {dep_info['summary']['parallelizable_loops']}
- reduction loops: {dep_info['summary']['reduction_loops']}

{EXPERT_RULES_TEXT}

OUTPUT: Return ONLY the complete modified C source code, no explanation,
no markdown fences. The code must compile with `gcc -O0 -fopenmp`.

SOURCE:
{src_text}
"""


# ---- post-processing: fix missing private clauses -------------------------

def fix_parallel_private_conflicts(code):
    """A variable used in a `reduction(+:X)` clause on an inner `omp for`
    must NOT appear in the enclosing `#pragma omp parallel private(...)`.
    gcc rejects this with "reduction variable is private in outer context".

    Scan each parallel region, collect its reduction variables from inner
    `omp for reduction(...)` lines, and strip them from the parallel
    private clause.
    """
    lines = code.splitlines()
    # find parallel region spans
    regions = []
    i = 0
    while i < len(lines):
        if re.match(r"\s*#pragma omp parallel\b", lines[i]):
            start = i
            depth = 0
            j = i
            while j < len(lines):
                depth += lines[j].count("{") - lines[j].count("}")
                if j > i and depth <= 0:
                    break
                j += 1
            regions.append((start, j))
            i = j + 1
        else:
            i += 1
    # collect reduction vars per region
    for rs, re_ in regions:
        red_vars = set()
        for k in range(rs, re_ + 1):
            for m in re.finditer(r"reduction\s*\([^:]*:([^)]*)\)", lines[k]):
                for v in m.group(1).split(","):
                    red_vars.add(v.strip())
        if not red_vars:
            continue
        # strip them from the parallel private clause
        pm = re.search(r"private\s*\(([^)]*)\)", lines[rs])
        if not pm:
            continue
        priv = [v.strip() for v in pm.group(1).split(",")]
        new_priv = [v for v in priv if v not in red_vars]
        if new_priv != priv:
            new_clause = "private(" + ", ".join(new_priv) + ")"
            lines[rs] = re.sub(r"private\s*\([^)]*\)", new_clause, lines[rs])
    return "\n".join(lines)


def postfix_private_clauses(code):
    """Expert-rule post-processing: ensure every `#pragma omp for` whose
    body has an inner `for (k = ...)` lists `k` as private.

    LLMs frequently forget inner loop variables in private clauses, which
    causes data races and wrong numerical results. This is a deterministic
    fix that does not depend on the LLM getting it right.
    """
    lines = code.splitlines()
    out = []
    for i, line in enumerate(lines):
        m = re.match(r"(\s*)#pragma omp for(\s+(.*))?$", line)
        if m:
            indent = m.group(1)
            tail = (m.group(3) or "").strip()
            # scan only the body of THIS loop: from the line after the
            # pragma, track brace depth, stop when the loop body closes.
            # This avoids picking up loop vars from a later sibling loop.
            body_lines = []
            depth = 0
            seen_for = False
            for j in range(i + 1, min(i + 30, len(lines))):
                ln = lines[j]
                depth += ln.count("{") - ln.count("}")
                if "for " in ln or "for(" in ln:
                    seen_for = True
                body_lines.append(ln)
                if seen_for and depth <= 0:
                    break
            ahead = "\n".join(body_lines)
            inner_vars = set(re.findall(r"for\s*\(\s*(\w+)\s*=", ahead))
            # the outer loop var is the first `for` after the pragma
            outer_match = re.search(r"for\s*\(\s*(\w+)\s*=", ahead)
            outer_var = outer_match.group(1) if outer_match else None
            # inner vars = all loop vars except the outer one
            inner = inner_vars - {outer_var} if outer_var else inner_vars
            # parse existing private vars
            priv_match = re.search(r"private\s*\(([^)]*)\)", tail)
            existing = set()
            if priv_match:
                existing = {v.strip() for v in priv_match.group(1).split(",")}
            # parse reduction vars: these MUST NOT be added to private
            # (a variable cannot be both reduction and private)
            red_match = re.search(r"reduction\s*\([^:]*:([^)]*)\)", tail)
            red_vars = set()
            if red_match:
                red_vars = {v.strip() for v in red_match.group(1).split(",")}
            needed = (inner - existing) - red_vars
            if needed:
                all_priv = sorted(existing | needed)
                # rebuild the clause
                if priv_match:
                    new_priv = "private(" + ", ".join(all_priv) + ")"
                    tail = re.sub(r"private\s*\([^)]*\)", new_priv, tail)
                else:
                    sep = " " if tail else ""
                    tail = tail + sep + "private(" + ", ".join(all_priv) + ")"
                line = f"{indent}#pragma omp for {tail}".rstrip()
                if not tail:
                    line = f"{indent}#pragma omp for private(" + ", ".join(sorted(needed)) + ")"
        out.append(line)
    return "\n".join(out)


def strip_preamble(code):
    """LLMs sometimes emit a natural-language preamble before the code.
    Keep only from the first `#include` line onward."""
    m = re.search(r"^[ \t]*#\s*include\b", code, re.MULTILINE)
    if m:
        return code[m.start():]
    return code


def single_to_redundant(code):
    """Convert `#pragma omp single` scalar computations into bare
    redundant computation (every thread computes it).

    When a parallel region declares alpha/beta as private (so every
    thread has its own copy), `#pragma omp single` is wrong: only one
    thread writes its private copy, the others read uninitialized
    values. The expert pattern is redundant computation. This rewrite
    unifies on the expert pattern and avoids the single/private mismatch
    that produces NaN.

    Handles both forms:
      #pragma omp single\n    { stmt; }
      #pragma omp single\n    stmt;
    """
    # form 1: single with braces
    pat1 = re.compile(
        r"[ \t]*#pragma omp single\s*\n"
        r"\s*\{\s*\n"
        r"\s*([^\n]+;)\s*\n"
        r"\s*\}",
        re.MULTILINE,
    )
    code = pat1.sub(r"\1", code)
    # form 2: single without braces, single statement on next line
    pat2 = re.compile(
        r"([ \t]*)#pragma omp single\s*\n"
        r"\s*([^\n{}]+;)\s*\n",
        re.MULTILINE,
    )
    code = pat2.sub(r"\1\2\n", code)
    return code


def ensure_includes(code, src_text):
    """LLMs sometimes drop the project header that defines boolean/FALSE/
    TRUE. If the source had `#include "npb-C.h"` but the output does not,
    re-add it before npbparams.h."""
    if '#include "npb-C.h"' in code:
        return code
    # find what the original source included
    if '#include "npb-C.h"' in src_text:
        # insert before the first #include in the output
        m = re.search(r"^[ \t]*#\s*include\b", code, re.MULTILINE)
        if m:
            return '#include "npb-C.h"\n' + code[m.start():]
    return code


def call_llm(prompt, model, src_text=None):
    if OpenAI is None:
        raise RuntimeError("openai package is required for LLM transformation")
    if not API_KEY:
        raise RuntimeError("REPOOMP_API_KEY is required for LLM transformation")
    client = OpenAI(base_url=API_BASE, api_key=API_KEY)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    code = resp.choices[0].message.content.strip()
    # strip markdown fences if present
    code = re.sub(r"^```c\n", "", code)
    code = re.sub(r"\n```$", "", code)
    # strip any natural-language preamble before the first #include
    code = strip_preamble(code)
    # re-add dropped project headers (boolean/FALSE/TRUE live in npb-C.h)
    if src_text is not None:
        code = ensure_includes(code, src_text)
    # expert-rule post-processing: fix missing private clauses for inner
    # loop variables (common LLM mistake that causes data races)
    code = postfix_private_clauses(code)
    # fix reduction vars wrongly placed in parallel private clause
    code = fix_parallel_private_conflicts(code)
    # convert omp single to redundant computation (avoids single/private
    # mismatch when alpha/beta are declared private)
    code = single_to_redundant(code)
    return code


def _compile_check(src_path, include_dirs=None):
    """Return gcc exit code for a syntax-only compile. 0 = ok."""
    import shutil
    import subprocess
    import tempfile
    cc = shutil.which("gcc") or "gcc"
    inc = []
    if include_dirs:
        for d in include_dirs:
            inc.append("-I" + d)
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as tf:
        out = tf.name
    cmd = [cc, "-c", "-O0", "-fopenmp"] + inc + [src_path, "-o", out]
    p = subprocess.run(cmd, capture_output=True, text=True)
    try:
        os.remove(out)
    except OSError:
        pass
    return p.returncode


# ---- main ------------------------------------------------------------------

def add_primitives(src, dep_json, hot_json, out_path, model=MODEL,
                   retries=2):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(src) as f:
        src_text = f.read()
    with open(dep_json) as f:
        dep_info = json.load(f)
    with open(hot_json) as f:
        hot_info = json.load(f)
    loop_classes = classify_loops(src_text)
    prompt = build_prompt(src_text, dep_info, hot_info, loop_classes)

    code = None
    # locate include dirs: source's own dir (for npbparams.h) + ../common
    src_dir = os.path.dirname(os.path.abspath(src))
    include_dirs = [src_dir,
                    os.path.join(src_dir, "..", "common")]
    include_dirs = [d for d in include_dirs if os.path.isdir(d)]
    for attempt in range(1, retries + 1):
        code = call_llm(prompt, model, src_text)
        with open(out_path, "w") as f:
            f.write(code)
        # quick compile check
        rc = _compile_check(out_path, include_dirs)
        if rc == 0:
            break
        print(f"[prim] attempt {attempt} failed compile (rc={rc}), "
              f"retrying...")
    # save prompt for traceability
    with open(out_path + ".prompt.txt", "w") as f:
        f.write(prompt)
    return out_path, loop_classes


def main():
    ap = argparse.ArgumentParser(description="OpenMP primitive adder")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dep", required=True, help="dependency JSON")
    ap.add_argument("--hot", required=True, help="hotspot JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    out, loops = add_primitives(args.src, args.dep, args.hot, args.out,
                               args.model)
    n_pragma = 0
    with open(out) as f:
        n_pragma = f.read().count("#pragma omp")
    print(f"[prim] wrote {out}")
    print(f"[prim] loops classified: {len(loops)} "
          f"(reduction={sum(1 for l in loops if l['kind']=='reduction')}, "
          f"independent={sum(1 for l in loops if l['kind']=='independent')}, "
          f"sequential={sum(1 for l in loops if l['kind']=='sequential')})")
    print(f"[prim] #pragma omp count in output: {n_pragma}")


if __name__ == "__main__":
    main()
