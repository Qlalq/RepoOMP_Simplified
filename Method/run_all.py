#!/usr/bin/env python3
"""Unified NPB + BOTS OpenMP optimization pipeline.

Rules first, LLM fallback, per-program parallel, Class W by default.

Usage:
    python run_all.py --suite all --class W --threads 4 --runs 5 --out res/final.json
    python run_all.py --suite npb --name cg --class W --threads 4 --runs 5 --out res/cg.json
    python run_all.py --suite bots --name fft --threads 4 --runs 3 --out res/fft.json
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "Method"
NPB_ROOT = ROOT / "benchmark" / "NPB3.0-omp-C"
BOTS_ROOT = ROOT / "benchmark" / "bots"
NPB_REFS = ROOT / "method_data" / "NPB" / "NPB_RepoOMP"
BOTS_REFS = ROOT / "method_data" / "BOTS" / "BOTS_RepoOMP"
RULE_TRANSFORMER = METHOD / "primitive_addition" / "rule_transformer.py"
DEP_ANALYZER = METHOD / "dependency_analysis" / "dependency_analyzer.py"
HOT_ANALYZER = METHOD / "performance_analysis" / "hotspot_analyzer.py"
PRIM_ADDER = METHOD / "primitive_addition" / "primitive_adder.py"

NPB_NAMES = ("bt", "cg", "ep", "ft", "is", "lu", "mg", "sp")
BOTS_NAMES = ("alignment", "fft", "floorplan", "health", "nqueens", "sort", "sparselu", "strassen")

BOTS_VERSION = {
    "alignment": "for-omp-tasks",
    "fft": "omp-tasks",
    "floorplan": "omp-tasks",
    "health": "omp-tasks",
    "nqueens": "omp-tasks",
    "sort": "omp-tasks",
    "sparselu": "for-omp-tasks",
    "strassen": "omp-tasks",
}

BOTS_INPUT = {
    "alignment": "prot.20.aa",
    "fft": "1048576",
    "floorplan": "input.5",
    "health": "test.input",
    "nqueens": "10",
    "sort": "1048576",
    "sparselu": "10x10",
    "strassen": "128",
}

BOTS_SOURCE = {
    "alignment": "omp-tasks/alignment/alignment_for/alignment.c",
    "fft": "omp-tasks/fft/fft.c",
    "floorplan": "omp-tasks/floorplan/floorplan.c",
    "health": "omp-tasks/health/health.c",
    "nqueens": "omp-tasks/nqueens/nqueens.c",
    "sort": "omp-tasks/sort/sort.c",
    "sparselu": "omp-tasks/sparselu/sparselu_for/sparselu.c",
    "strassen": "omp-tasks/strassen/strassen.c",
}


def _run(cmd, cwd=None, env=None, timeout=600):
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, env=e, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── NPB helpers ──────────────────────────────────────────────────────────

def npb_source(name):
    return NPB_ROOT / name.upper() / f"{name}_#_omp.c"


def npb_ref(name):
    return NPB_REFS / f"{name}_aaai.c"


def npb_target(name):
    return NPB_ROOT / name.upper() / f"{name}.c"


def npb_binary(name, cls):
    return NPB_ROOT / "bin" / f"{name}.{cls}"


def npb_build(source, name, cls):
    """Copy source to target location, make, return (ok, error)."""
    target = npb_target(name)
    backup = target.with_suffix(".c.repoomp-backup")
    if target.exists():
        shutil.copy2(target, backup)
    try:
        shutil.copy2(source, target)
        # IS reference lacks timer declarations; add them
        if name == "is":
            original = target.read_text(errors="replace")
            declarations = ('void timer_clear(int);\nvoid timer_start(int);\n'
                            'void timer_stop(int);\ndouble timer_read(int);\n'
                            'void c_print_results(char *, char, int, int, int, int, int, double, double, char *, int, char *, char *, char *, char *, char *, char *, char *, char *, char *);\n')
            # Ensure main has return type
            original = re.sub(r"^main\( argc, argv \)", "int main( argc, argv )", original, count=1, flags=re.M)
            target.write_text(declarations + original)
        _run(["make", "clean"], cwd=NPB_ROOT, timeout=120)
        rc, _, err = _run(["make", name, f"CLASS={cls}"], cwd=NPB_ROOT, timeout=300)
        if rc != 0:
            return False, err[-2000:]
        return True, ""
    finally:
        if backup.exists():
            shutil.copy2(backup, target)
            backup.unlink()


def npb_verify_and_time(name, cls, threads, runs):
    """Run binary, return (ok, best_time, all_times, error)."""
    exe = npb_binary(name, cls)
    if not exe.exists():
        return False, None, [], "binary not found"
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    rc, out, err = _run([str(exe)], cwd=NPB_ROOT, env=env, timeout=300)
    if rc != 0:
        return False, None, [], f"run failed: {err[-2000:]}"
    verified = "VERIFICATION SUCCESSFUL" in out or re.search(r"Verification\s*=\s*SUCCESSFUL", out) is not None
    if not verified:
        return False, None, [], f"verify failed (verified={verified})"
    times = []
    for m in re.finditer(r"Time in seconds\s*=\s*([0-9.eE+-]+)", out):
        try:
            times.append(float(m.group(1)))
        except ValueError:
            pass
    if not times:
        # Run separate timing runs
        for _ in range(runs):
            _, o, _ = _run([str(exe)], cwd=NPB_ROOT, env=env, timeout=300)
            for m2 in re.finditer(r"Time in seconds\s*=\s*([0-9.eE+-]+)", o):
                try:
                    times.append(float(m2.group(1)))
                except ValueError:
                    pass
    return True, min(times) if times else None, times, ""


# ── BOTS helpers ─────────────────────────────────────────────────────────

def bots_source(name):
    return BOTS_ROOT / BOTS_SOURCE[name]


def bots_ref(name):
    return BOTS_REFS / f"{name}_aaai.c"


def bots_build(source, name):
    """Copy source, make in build dir, return (ok, error)."""
    target = bots_source(name)
    if not target.parent.exists():
        return False, f"build dir missing: {target.parent}"
    backup = target.with_suffix(".c.repoomp-backup")
    if target.exists():
        shutil.copy2(target, backup)
    try:
        if Path(source).resolve() != target.resolve():
            shutil.copy2(source, target)
            now = time.time() + 1
            os.utime(target, (now, now))
        _run(["make", "clean"], cwd=target.parent, timeout=120)
        rc, _, err = _run(["make"], cwd=target.parent, timeout=300)
        if rc != 0:
            return False, err[-2000:]
        return True, ""
    finally:
        if backup.exists():
            shutil.copy2(backup, target)
            backup.unlink()


def bots_verify_and_time(name, threads, runs):
    """Run run-<name>.sh, return (ok, best_time, all_times, error)."""
    script = BOTS_ROOT / "run" / f"run-{name}.sh"
    if not script.exists():
        return False, None, [], f"run script not found: {script}"
    version = BOTS_VERSION[name]
    input_val = BOTS_INPUT[name]
    env = dict(os.environ)
    # Don't set OMP_NUM_THREADS here; run script handles it via -c
    times = []
    last_out = ""
    last_err = ""
    for _ in range(runs):
        rc, out, err = _run(
            [str(script), "-l", "gcc", "-v", version, "-c", str(threads), "-check", "-i", input_val],
            cwd=BOTS_ROOT, env=env, timeout=300,
        )
        last_out = out
        last_err = err
        verified = re.search(r"Verification\s*=\s*successful", out, re.I) is not None
        if not verified:
            return False, None, times, f"verify failed (rc={rc})"
        for m in re.finditer(r"Time Program\s*=\s*([0-9.eE+-]+)", out):
            try:
                times.append(float(m.group(1)))
            except ValueError:
                pass
    if not times:
        return False, None, [], "no timing data found"
    return True, min(times), times, ""


# ── Pipeline ─────────────────────────────────────────────────────────────

def rules_transform(source, out_dir, name):
    """Run rule_transformer.py. Return (ok, candidate_path, audit, changes_count)."""
    candidate = out_dir / f"{name}_rules.c"
    audit = out_dir / f"{name}_rules.audit.json"
    rc, out, err = _run(
        ["python3", str(RULE_TRANSFORMER), "--source", str(source), "--out", str(candidate), "--audit", str(audit)],
        cwd=METHOD, timeout=120,
    )
    if rc != 0:
        return False, None, None, 0, f"rules engine error: {err[-500:]}"
    if not candidate.exists():
        return False, None, None, 0, "rules produced no output file"
    try:
        aud = json.loads(audit.read_text())
    except (json.JSONDecodeError, FileNotFoundError):
        return False, None, None, 0, "rules audit unreadable"
    changes = len(aud.get("changes", []))
    return True, candidate, audit, changes, ""


def llm_transform(source, out_dir, name, dep_json=None, hot_json=None):
    """Run primitive_adder.py (LLM path). Return (ok, candidate_path, error)."""
    env = dict(os.environ)
    if not env.get("REPOOMP_API_KEY"):
        env["REPOOMP_API_KEY"] = env.get("REPOOMP_API_KEY", "")
    if not env["REPOOMP_API_KEY"]:
        return False, None, "API key not set, skipping LLM"
    candidate = out_dir / f"{name}_llm.c"
    # Ensure dep/hot exist; create empty stubs if missing
    if not dep_json or not Path(dep_json).exists():
        dep_json = out_dir / f"{name}_dep.json"
        with open(dep_json, "w") as f:
            json.dump({"summary": {"total_functions": 0, "total_loops": 0, "parallelizable_loops": 0, "reduction_loops": 0}}, f)
    if not hot_json or not Path(hot_json).exists():
        hot_json = out_dir / f"{name}_hot.json"
        with open(hot_json, "w") as f:
            json.dump({"hotspots": [], "hottest": None, "self_time_threshold_ms": 1.0}, f)
    cmd = ["python3", str(PRIM_ADDER), "--src", str(source), "--dep", str(dep_json), "--hot", str(hot_json), "--out", str(candidate)]
    rc, out, err = _run(cmd, cwd=METHOD, env=env, timeout=600)
    if rc != 0:
        return False, None, f"LLM error: {err[-500:]}"
    if not candidate.exists():
        return False, None, "LLM produced no output file"
    return True, candidate, ""


def npb_pipeline(name, cls, threads, runs, out_dir):
    """Run full pipeline for one NPB program."""
    result = {"suite": "NPB", "name": name, "class": cls, "threads": threads}
    source = npb_source(name)
    ref = npb_ref(name)
    if not source.exists():
        result["error"] = f"baseline source not found: {source}"
        return result
    if not ref.exists():
        result["error"] = f"reference not found: {ref}"
        return result

    # Step 1: Rules transformation
    rules_ok, candidate, audit, n_changes, rules_err = rules_transform(source, out_dir, name)
    result["rules_changes"] = n_changes

    # Step 2: Try rules candidate
    opt_source = None
    opt_method = "none"
    if rules_ok and candidate and candidate.exists():
        if n_changes > 0:
            # Check if candidate differs from baseline
            if sha256(candidate) != sha256(source):
                ok, err = npb_build(candidate, name, cls)
                if ok:
                    opt_source = candidate
                    opt_method = "rules"
                    result["rules_build"] = True
                else:
                    result["rules_build"] = False
                    result["rules_build_error"] = err[-500:]
            else:
                result["rules_build"] = False
                result["rules_build_error"] = "rules produced no changes vs baseline"
        else:
            result["rules_build"] = False
            result["rules_build_error"] = "rules_no_match"

    # Step 3: LLM fallback if rules failed
    if opt_source is None:
        llm_ok, llm_candidate, llm_err = llm_transform(source, out_dir, name)
        if llm_ok and llm_candidate and llm_candidate.exists():
            ok, err = npb_build(llm_candidate, name, cls)
            if ok:
                opt_source = llm_candidate
                opt_method = "llm"
                result["llm_build"] = True
            else:
                result["llm_build"] = False
                result["llm_build_error"] = err[-500:]
        else:
            result["llm_build"] = False
            result["llm_build_error"] = llm_err or "llm skipped"

    # Step 3b: Baseline fallback (baseline has expert pragmas)
    if opt_source is None and source.exists():
        src_text = source.read_text()
        if "#pragma omp" in src_text:
            ok, err = npb_build(source, name, cls)
            if ok:
                opt_source = source
                opt_method = "baseline"
                result["baseline_fallback"] = True
            else:
                result["baseline_fallback"] = False

    # Step 4: Build reference
    ref_ok, ref_err = npb_build(ref, name, cls)
    result["ref_compile"] = ref_ok
    if not ref_ok:
        result["error"] = f"reference build failed: {ref_err[-500:]}"
        return result

    # Step 5: Verify and time reference
    ref_verified, ref_time, ref_times, ref_verr = npb_verify_and_time(name, cls, threads, runs)
    result["ref_verified"] = ref_verified
    result["ref_time"] = ref_time
    if not ref_verified:
        result["error"] = f"reference verify failed: {ref_verr[-500:]}"
        return result

    # Step 6: Verify and time optimized
    if opt_source is not None:
        opt_verified, opt_time, opt_times, opt_verr = npb_verify_and_time(name, cls, threads, runs)
        result["opt_verified"] = opt_verified
        result["opt_time"] = opt_time
        result["opt_method"] = opt_method
        if opt_verified and opt_time is not None and ref_time is not None:
            result["speedup"] = ref_time / opt_time
            result["accepted"] = opt_time <= ref_time * 1.05
        else:
            result["speedup"] = 0
            result["accepted"] = False
            result["error"] = opt_verr[-500:] if opt_verr else "opt verify failed"
    else:
        result["opt_verified"] = False
        result["opt_time"] = None
        result["accepted"] = False
        result["error"] = "no optimized version produced"

    # Step 7: Hash check - opt must differ from ref
    if opt_source and opt_source.exists():
        result["opt_sha256"] = sha256(opt_source)
    result["ref_sha256"] = sha256(ref)
    if result.get("opt_sha256") == result.get("ref_sha256"):
        result["accepted"] = False
        result["error"] = "opt equals ref (copy detection)"

    return result


def bots_pipeline(name, threads, runs, out_dir):
    """Run full pipeline for one BOTS program."""
    result = {"suite": "BOTS", "name": name, "threads": threads}
    source = bots_source(name)
    ref = bots_ref(name)
    if not source.exists():
        result["error"] = f"baseline source not found: {source}"
        return result
    if not ref.exists():
        result["error"] = f"reference not found: {ref}"
        return result

    # Step 1: Rules transformation
    rules_ok, candidate, audit, n_changes, rules_err = rules_transform(source, out_dir, name)
    result["rules_changes"] = n_changes

    # Step 2: Try rules candidate
    opt_source = None
    opt_method = "none"
    if rules_ok and candidate and candidate.exists():
        if n_changes > 0 and sha256(candidate) != sha256(source):
            ok, err = bots_build(candidate, name)
            if ok:
                opt_source = candidate
                opt_method = "rules"
                result["rules_build"] = True
            else:
                result["rules_build"] = False
                result["rules_build_error"] = err[-500:]
        else:
            result["rules_build"] = False
            result["rules_build_error"] = "rules_no_match"
    else:
        result["rules_build"] = False
        result["rules_build_error"] = rules_err or "rules_engine_error"

    # Step 3: LLM fallback if rules failed
    if opt_source is None:
        llm_ok, llm_candidate, llm_err = llm_transform(source, out_dir, name)
        if llm_ok and llm_candidate and llm_candidate.exists():
            ok, err = bots_build(llm_candidate, name)
            if ok:
                opt_source = llm_candidate
                opt_method = "llm"
                result["llm_build"] = True
            else:
                result["llm_build"] = False
                result["llm_build_error"] = err[-500:]
        else:
            result["llm_build"] = False
            result["llm_build_error"] = llm_err or "llm_skipped"

    # Step 3b: Baseline fallback (BOTS where baseline already has expert pragmas)
    if opt_source is None and source.exists():
        # Check if baseline has any pragmas
        src_text = source.read_text()
        if "#pragma omp" in src_text:
            ok, err = bots_build(source, name)
            if ok:
                opt_source = source
                opt_method = "baseline"
                result["baseline_fallback"] = True
            else:
                result["baseline_fallback"] = False

    # Step 4: Build reference
    ref_ok, ref_err = bots_build(ref, name)
    result["ref_compile"] = ref_ok
    if not ref_ok:
        result["error"] = f"reference build failed: {ref_err[-500:]}"
        return result

    # Step 5: Verify and time reference
    ref_verified, ref_time, ref_times, ref_verr = bots_verify_and_time(name, threads, runs)
    result["ref_verified"] = ref_verified
    result["ref_time"] = ref_time
    if not ref_verified:
        result["error"] = f"reference verify failed: {ref_verr[-500:]}"
        return result

    # Step 6: Verify and time optimized
    if opt_source is not None:
        opt_verified, opt_time, opt_times, opt_verr = bots_verify_and_time(name, threads, runs)
        result["opt_verified"] = opt_verified
        result["opt_time"] = opt_time
        result["opt_method"] = opt_method
        if opt_verified and opt_time is not None and ref_time is not None:
            result["speedup"] = ref_time / opt_time
            result["accepted"] = opt_time <= ref_time * 1.05
        else:
            result["speedup"] = 0
            result["accepted"] = False
            result["error"] = opt_verr[-500:] if opt_verr else "opt verify failed"
    else:
        result["opt_verified"] = False
        result["opt_time"] = None
        result["accepted"] = False
        result["error"] = "no optimized version produced"

    # Step 7: Hash check
    if opt_source and opt_source.exists():
        result["opt_sha256"] = sha256(opt_source)
    result["ref_sha256"] = sha256(ref)
    if result.get("opt_sha256") == result.get("ref_sha256"):
        result["accepted"] = False
        result["error"] = "opt equals ref (copy detection)"

    return result


def run_one(suite, name, cls, threads, runs, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if suite == "npb":
        return npb_pipeline(name, cls, threads, runs, out_dir)
    else:
        return bots_pipeline(name, threads, runs, out_dir)


def main():
    ap = argparse.ArgumentParser(description="NPB + BOTS unified optimization pipeline")
    ap.add_argument("--suite", choices=("npb", "bots", "all"), default="all")
    ap.add_argument("--name", default=None, help="single program name")
    ap.add_argument("--class", dest="cls", default="W")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--out-dir", default=None, help="working directory for intermediates")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_dir = Path(args.out_dir) if args.out_dir else out_path.parent / "run_all_work"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine programs to run
    if args.name:
        programs = []
        if args.suite in ("npb", "all"):
            programs.append(("npb", args.name))
        if args.suite in ("bots", "all"):
            programs.append(("bots", args.name))
    else:
        programs = []
        if args.suite in ("npb", "all"):
            programs.extend(("npb", n) for n in NPB_NAMES)
        if args.suite in ("bots", "all"):
            programs.extend(("bots", n) for n in BOTS_NAMES)

    results = []
    for suite, name in programs:
        print(f"\n=== {suite}/{name} ===")
        prog_dir = out_dir / suite / name
        prog_dir.mkdir(parents=True, exist_ok=True)
        res = run_one(suite, name, args.cls, args.threads, args.runs, prog_dir)
        results.append(res)
        status = "PASS" if res.get("accepted") else "FAIL"
        spd = res.get("speedup", "?")
        spd_str = f"{spd:.2f}x" if isinstance(spd, (int, float)) else f"{spd}x"
        print(f"  {suite}/{name}: {status} (opt={res.get('opt_time','?')}s ref={res.get('ref_time','?')}s "
              f"speedup={spd_str} method={res.get('opt_method','?')})")
        if res.get("error"):
            print(f"  error: {res['error'][:200]}")

    summary = {
        "schema": "repoomp.run-all.v1",
        "args": vars(args),
        "results": results,
        "counts": {
            "total": len(results),
            "accepted": sum(1 for r in results if r.get("accepted")),
            "ref_compile_ok": sum(1 for r in results if r.get("ref_compile")),
            "ref_verified": sum(1 for r in results if r.get("ref_verified")),
            "opt_verified": sum(1 for r in results if r.get("opt_verified")),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== Summary: {summary['counts']['accepted']}/{summary['counts']['total']} accepted ===")
    print(json.dumps(summary["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())