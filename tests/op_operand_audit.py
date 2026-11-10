#!/usr/bin/env python3
"""Every operand list a block issues must match the op's registered schema.

`rad_issue` checks the operand count against the schema at run time, so a block that
issues `kv_store` with three operands where the schema declares four does not fail
until a request reaches a card. That is 30 minutes of image build away from the fix,
which is how this check came to exist: `arch/common/rad_block_dspine.h` shipped three
such sites. This reads the operand specs out of libref and the issue sites out of the
block headers, and compares them without building anything.

Counts only. It cannot see which buffer lands in which slot, nor a dtype a kernel
refuses from inside itself, which is a different bug and needs an engine run.
"""

import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = os.path.join(ROOT, "libref", "ref_registry.cpp")

# Declared by a helper rather than a RAD_OP literal: the helper names the op.
HELPER_OPS = {
    r"decl_rotary\(": "rope",
    r"decl_gated_fold\(": "gemm_nt_q_gated",
    r"\.gemm\(": "gemm_nt_q",
}


def split_top(body):
    """Split on commas outside brackets."""
    items, depth, cur = [], 0, ""
    for ch in body:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            items.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        items.append(cur)
    return [i.strip() for i in items if i.strip()]


def span(text, open_idx):
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return open_idx + 1, i
    return None, None


def operand_specs(reg):
    """Spec name -> (operands, optional operands)."""
    specs = {}
    for m in re.finditer(
        r"static const RadOperandSpec\s+(\w+)\s*\[\]\s*=\s*\{(.*?)\};", reg, re.S
    ):
        items = split_top(m.group(2))
        opt = sum(1 for i in items if re.match(r"(OPD_O|OUT_O|WGT_O)\b", i))
        specs[m.group(1)] = (len(items), opt)
    return specs


def schema_ops(reg):
    """Op name -> operand spec variable."""
    rows = {}
    for m in re.finditer(r'\{\s*"([\w.]+)"\s*,\s*ARR\((\w+)\)\s*,\s*ARR\((\w+)\)', reg):
        rows.setdefault(m.group(1), m.group(3))
    return rows


def declared_ops(body):
    """Issue-site variable -> op name, literal declares and helper declares alike."""
    out = {}
    for m in re.finditer(
        r"(op_\w+)(?:\[[^\]]*\])?\s*=\s*[^;]*?RAD_OP\(\s*b,\s*\"([\w.]+)\"", body, re.S
    ):
        out.setdefault(re.sub(r"\[[^\]]*\]", "", m.group(1)), m.group(2))
    for pattern, op in HELPER_OPS.items():
        for m in re.finditer(r"(op_\w+)(?:\[[^\]]*\])?\s*=\s*[^;]*?" + pattern, body):
            out.setdefault(re.sub(r"\[[^\]]*\]", "", m.group(1)), op)
    return out


def audit(path, specs, rows):
    body = open(path).read()
    declared = declared_ops(body)
    problems, unknown = [], []
    for m in re.finditer(r"RAD_ISSUE_N\s*\(", body):
        s, e = span(body, m.end() - 1)
        if s is None:
            continue
        args = split_top(body[s:e])
        if len(args) < 3:
            continue
        var = re.sub(r"\[[^\]]*\]", "", args[1])
        issued = len(args) - 3          # the context, the op, and the row count
        line = body[: m.start()].count("\n") + 1
        op = declared.get(var)
        if not op:
            unknown.append("%s:%d %s" % (path, line, var))
            continue
        spec = rows.get(op)
        if not spec or spec not in specs:
            unknown.append("%s:%d %s -> %s (no host schema)" % (path, line, var, op))
            continue
        total, opt = specs[spec]
        if issued < total - opt or issued > total:
            problems.append(
                "%s:%d issues %d operands for '%s', whose schema %s declares %d"
                " (%d optional)" % (path, line, issued, op, spec, total, opt)
            )
    return problems, unknown


# Audited as a gate: the block whose operand lists have already broken a serve three
# times. Wider is welcome, but it needs the libr4d schemas parsed alongside libref's,
# because the engine validates against whichever library serves the band and the two
# can describe one op with a different number of trailing optional operands.
DEFAULT_FILES = [os.path.join("arch", "common", "rad_block_dspine.h")]


def main():
    if not os.path.exists(REGISTRY):
        print("op_operand_audit: cannot find %s" % REGISTRY)
        return 1
    reg = open(REGISTRY).read()
    specs, rows = operand_specs(reg), schema_ops(reg)
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not args:
        args = DEFAULT_FILES
    headers = []
    for a in args:
        headers += sorted(glob.glob(os.path.join(ROOT, a))) or [os.path.join(ROOT, a)]
    problems, unknown = [], []
    for path in headers:
        p, u = audit(path, specs, rows)
        problems += p
        unknown += u
    rel = lambda s: s.replace(ROOT + os.sep, "")
    for p in problems:
        print("FAIL %s" % rel(p))
    if "--verbose" in sys.argv:
        for u in unknown:
            print("note %s" % rel(u))
    print("op_operand_audit: %d header(s), %d site(s) not followed (%d problems)"
          % (len(headers), len(unknown), len(problems)))
    return 1 if problems else 0


sys.exit(main())
