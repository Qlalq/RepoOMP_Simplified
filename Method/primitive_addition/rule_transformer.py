#!/usr/bin/env python3
"""Deterministic OpenMP loop insertion with reduction, nested, and independent detection.

Patterns (in order):
1. Reduction: x += expr / x = x op expr → #pragma omp parallel for reduction(op:x)
2. Nested loop: outer for with only inner for → #pragma omp for collapse(2) or private(k)
3. Independent array: arr[i] = expr → #pragma omp parallel for

Never fails. If no pattern matches, return empty changes.
"""
import argparse
import json
import re
from pathlib import Path

FOR_RE = re.compile(
    r"^(\s*)(for\s*\(\s*(?:(?:const|volatile|unsigned|signed|short|long|int|size_t)\s+)*"
    r"([A-Za-z_]\w*)\s*=\s*[^;]+;[^;]+;[^)]*\))\s*\{"
)
CONTROL_RE = re.compile(r"\b(?:break|continue|goto|return|exit|abort)\b")
REDUCTION_ASSIGN = re.compile(
    r"(\w+)\s*(\+=|-=|\*=|/=)\s*"
)
REDUCTION_EQUAL = re.compile(
    r"(\w+)\s*=\s*\1\s*([+\-*/])"
)
COLLAPSE_RE = re.compile(
    r"^\s*for\s*\(\s*(?:(?:const|volatile|unsigned|signed|short|long|int|size_t)\s+)*"
    r"([A-Za-z_]\w*)\s*=\s*[^;]+;[^;]+;[^)]*\)\s*\{"
)


def _mask_noncode(line, state):
    out = []
    index = 0
    mode = state
    while index < len(line):
        if mode == "block":
            end = line.find("*/", index)
            if end < 0:
                return " " * len(line), mode
            out.extend(" " * (end + 2 - index))
            index = end + 2
            mode = None
            continue
        if line.startswith("//", index):
            out.extend(" " * (len(line) - index))
            break
        if line.startswith("/*", index):
            out.extend("  ")
            index += 2
            mode = "block"
            continue
        if line[index] in "\"'":
            quote = line[index]
            out.append(" ")
            index += 1
            while index < len(line):
                out.append(" ")
                if line[index] == "\\" and index + 1 < len(line):
                    out.append(" ")
                    index += 2
                    continue
                if line[index] == quote:
                    index += 1
                    break
                index += 1
            continue
        out.append(line[index])
        index += 1
    return "".join(out), mode


def _masked_lines(lines):
    masked = []
    state = None
    for line in lines:
        value, state = _mask_noncode(line, state)
        masked.append(value)
    return masked


def _balanced_block(masked, start):
    depth = 0
    opened = False
    for index in range(start, len(masked)):
        for char in masked[index]:
            if char == "{":
                depth += 1
                opened = True
            elif char == "}":
                depth -= 1
                if depth < 0:
                    return None
                if opened and depth == 0:
                    return index
    return None


def _block_text(masked, start, end):
    return "\n".join(masked[start:end + 1])


def _array_assignment(text, variables):
    names = "|".join(re.escape(v) for v in variables)
    assignment = r"(?:\+=|-=|\*=|/=|(?<![=!<>])=(?!=))"
    pattern = (
        r"(?m)^\s*[A-Za-z_]\w*(?:\s*\[[^\]\n]*\b(?:" + names
        + r")\b[^\]\n]*\])+\s*" + assignment
    )
    return re.search(pattern, text) is not None


def _pragma_regions(masked):
    regions = [False] * len(masked)
    pending = False
    stack = []
    depth = 0
    for index, line in enumerate(masked):
        regions[index] = bool(stack) or pending
        stripped = line.strip()
        if stripped.startswith("#pragma") and re.search(r"\bomp\b", stripped):
            pending = True
        for char in line:
            if char == "{":
                depth += 1
                if pending:
                    stack.append(depth)
                    pending = False
            elif char == "}":
                if stack and stack[-1] == depth:
                    stack.pop()
                depth -= 1
        if pending and stripped and not stripped.startswith("#pragma") and "{" not in line:
            pending = False
    return regions


def _detect_reduction(block_text, loop_var):
    """Detect reduction patterns. Return (var, op) or None."""
    # x += expr, x -= expr, etc.
    for m in REDUCTION_ASSIGN.finditer(block_text):
        var = m.group(1)
        if var == loop_var:
            continue
        op = m.group(2)
        op_map = {"+=": "+", "-=": "-", "*=": "*", "/=": "/"}
        return var, op_map.get(op, "+")
    # x = x + expr
    for m in REDUCTION_EQUAL.finditer(block_text):
        var = m.group(1)
        if var == loop_var:
            continue
        op = m.group(2)
        op_map = {"+": "+", "-": "-", "*": "*", "/": "/"}
        return var, op_map.get(op, "+")
    return None


def _detect_nested_loop(masked, start, end):
    """Check if outer loop body contains only an inner for loop.
    Return (inner_var, inner_line_index) or None."""
    body_start = start + 1
    for idx in range(body_start, end):
        line = masked[idx].strip()
        if not line or line.startswith("{") or line.startswith("}"):
            continue
        if line.startswith("#pragma"):
            continue
        m = COLLAPSE_RE.match(masked[idx])
        if m:
            # Check nothing else in body besides this inner for
            inner_var = m.group(1)
            inner_end = _balanced_block(masked, idx)
            if inner_end is None:
                continue
            # Check if all lines between body_start and end are
            # whitespace, braces, or the inner loop
            other_lines = False
            for ci in range(body_start, end):
                if ci == idx:
                    continue
                if ci > idx and ci <= inner_end:
                    continue
                stripped = masked[ci].strip()
                if stripped and stripped not in ("{", "}", ""):
                    other_lines = True
                    break
            if not other_lines:
                return inner_var, idx
        break
    return None


def transform(source, out, audit_out, line_range=None):
    lines = Path(source).read_text(errors="replace").splitlines()
    masked = _masked_lines(lines)
    omp_regions = _pragma_regions(masked)
    first, last = line_range or (1, len(lines))
    task_heavy = re.search(r"#\s*pragma\s+omp\s+task\b", "\n".join(masked)) is not None
    insertions = {}
    changes = []

    for index, line in enumerate(masked):
        line_number = index + 1
        if line_number < first or line_number > last or omp_regions[index] or task_heavy:
            continue
        match = FOR_RE.match(line)
        if not match or (index and masked[index - 1].lstrip().startswith("#pragma omp")):
            continue
        end = _balanced_block(masked, index)
        if end is None or end + 1 > last:
            continue
        block = _block_text(masked, index, end)
        variable = match.group(1)
        loop_var = match.group(2)
        has_control = bool(CONTROL_RE.search(block))
        if has_control:
            continue

        # Pattern 1: Reduction
        reduction = _detect_reduction(block, loop_var)
        if reduction:
            red_var, red_op = reduction
            pragma = match.group(1) + f"#pragma omp parallel for reduction({red_op}:{red_var})"
            insertions[index] = pragma
            changes.append({
                "line": line_number,
                "loop_var": loop_var,
                "kind": "reduction",
                "reduction_var": red_var,
                "reduction_op": red_op,
            })
            continue

        # Pattern 2: Nested loop (outer for has only inner for)
        inner = _detect_nested_loop(masked, index, end)
        if inner:
            inner_var, inner_idx = inner
            has_inner_reduction = _detect_reduction(
                _block_text(masked, inner_idx, _balanced_block(masked, inner_idx)),
                inner_var
            )
            if has_inner_reduction:
                ir_var, ir_op = has_inner_reduction
                pragma = match.group(1) + f"#pragma omp parallel for private({inner_var}) reduction({ir_op}:{ir_var})"
            else:
                pragma = match.group(1) + f"#pragma omp parallel for private({inner_var})"
            insertions[index] = pragma
            changes.append({
                "line": line_number,
                "loop_var": loop_var,
                "kind": "nested",
                "inner_var": inner_var,
            })
            continue

        # Pattern 3: Independent array write
        if _array_assignment(block, (loop_var,)):
            pragma = match.group(1) + "#pragma omp parallel for"
            insertions[index] = pragma
            changes.append({
                "line": line_number,
                "loop_var": loop_var,
                "kind": "independent-array-write",
            })
            continue

    result = []
    for i, line in enumerate(lines):
        if i in insertions:
            result.append(insertions[i])
        result.append(line)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(result) + "\n")
    audit = {
        "schema": "repoomp.rule-transform.v2",
        "source": str(Path(source).resolve()),
        "output": str(Path(out).resolve()),
        "line_range": [first, last],
        "task_heavy_source": task_heavy,
        "changes": changes,
        "changed": bool(changes),
        "generated_from_rules": True,
    }
    Path(audit_out).write_text(json.dumps(audit, indent=2))
    return audit


def main():
    parser = argparse.ArgumentParser(description="Apply conservative OpenMP rules")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit", required=True)
    args = parser.parse_args()
    result = transform(args.source, args.out, args.audit)
    print(f"[rules] wrote {args.out} changes={len(result['changes'])}")


if __name__ == "__main__":
    main()