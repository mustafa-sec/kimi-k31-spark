#!/usr/bin/env python3
"""Paired Downstream Accuracy & Throughput Harness for Kimi-Spark Benchmark Kimi-K3.1-Pro.

Supports:
  - Built-in deterministic verification suite across 4 families (math_gsm_like,
    aime_like, gpqa_like, humaneval_like), OR loading full external JSONL suites
    (e.g. GSM8K / MATH-500 / AIME / GPQA-D / HumanEval / LiveCodeBench) via --dataset.
  - Invoking ds4-kimi-spark/ds4 with arbitrary env overrides, capturing output text,
    wall-clock time, output token rate, expert cache hit rates, and draft acceptance.
  - Paired comparison (--compare ref.json test.json) reporting exact per-family
    accuracy, delta percentage points, paired disagreement counts, and > -2.0 pp
    noninferiority gate verdict.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path


BUILTIN_SUITE = [
    # --- MATH / GSM8K-style ---
    {
        "id": "math_01",
        "family": "math",
        "type": "number",
        "answer": "72",
        "prompt": "A store sells notebooks for $4 each and pens for $1.50 each. Maya buys 12 notebooks and 16 pens. How many dollars does she spend in total? End your response with 'FINAL_ANSWER: <number>'.",
    },
    {
        "id": "math_02",
        "family": "math",
        "type": "number",
        "answer": "144",
        "prompt": "How many positive divisors does 2^5 * 3^3 * 5^2 * 7^1 have? Show the divisor-function calculation and end your response with 'FINAL_ANSWER: <number>'.",
    },
    {
        "id": "math_03",
        "family": "math",
        "type": "number",
        "answer": "5050",
        "prompt": "Compute the exact sum 1 + 2 + 3 + ... + 100. End your response with 'FINAL_ANSWER: <number>'.",
    },
    {
        "id": "math_04",
        "family": "math",
        "type": "number",
        "answer": "36",
        "prompt": "A train travels 180 km at 60 km/h and returns the same 180 km at 90 km/h. Compute half of the round-trip average speed in km/h. End your response with 'FINAL_ANSWER: <number>'.",
    },
    # --- AIME-style exact integer ---
    {
        "id": "aime_01",
        "family": "aime",
        "type": "number",
        "answer": "24",
        "prompt": "Find the number of trailing zeros in 100!. End your response with 'FINAL_ANSWER: <integer>'.",
    },
    {
        "id": "aime_02",
        "family": "aime",
        "type": "number",
        "answer": "19",
        "prompt": "Find the smallest positive integer n such that n leaves remainder 1 when divided by 2, remainder 1 when divided by 3, remainder 3 when divided by 4, and remainder 4 when divided by 5. End your response with 'FINAL_ANSWER: <integer>'.",
    },
    {
        "id": "aime_03",
        "family": "aime",
        "type": "number",
        "answer": "210",
        "prompt": "Compute C(10, 4), the binomial coefficient '10 choose 4'. End your response with 'FINAL_ANSWER: <integer>'.",
    },
    # --- GPQA-style scientific MCQ ---
    {
        "id": "gpqa_01",
        "family": "gpqa",
        "type": "mcq",
        "answer": "C",
        "prompt": (
            "Which property of a normalized Walsh-Hadamard transform H_n (n = 2^k) guarantees "
            "that applying H_n simultaneously to weight rows W and activations x preserves every "
            "dot product exactly in exact arithmetic?\n"
            "A) H_n is upper triangular with positive eigenvalues\n"
            "B) H_n is a stochastic Markov matrix with unit row sums\n"
            "C) H_n is real symmetric and orthogonal (H_n^T H_n = I)\n"
            "D) H_n has rank n/2 and preserves L1 norm\n"
            "End your response with 'FINAL_ANSWER: <A|B|C|D>'."
        ),
    },
    {
        "id": "gpqa_02",
        "family": "gpqa",
        "type": "mcq",
        "answer": "B",
        "prompt": (
            "In a Mixture-of-Experts layer with top-k routing and sigmoid gating plus bias b_e "
            "used only for top-k selection (not for combining weights), which quantity determines "
            "the convex combination weights of the selected experts?\n"
            "A) Softmax of (sigmoid(logits) + b_e) over all experts\n"
            "B) Renormalized sigmoid(logits) over the top-k experts selected by sigmoid(logits) + b_e\n"
            "C) Uniform 1/k weights scaled by exp(b_e)\n"
            "D) Softmax of raw logits over the bottom-k experts\n"
            "End your response with 'FINAL_ANSWER: <A|B|C|D>'."
        ),
    },
    {
        "id": "gpqa_03",
        "family": "gpqa",
        "type": "mcq",
        "answer": "A",
        "prompt": (
            "Under Linux O_DIRECT file I/O on an NVMe SSD with 4096-byte logical/filesystem block "
            "alignment, what happens when pread() is invoked with a file offset that is not a "
            "multiple of the device block alignment?\n"
            "A) The kernel rejects the syscall with EINVAL\n"
            "B) The kernel silently buffers the read through the page cache without error\n"
            "C) The NVMe controller zero-pads the buffer to 4096 bytes and succeeds\n"
            "D) The read succeeds only if the transfer length is prime\n"
            "End your response with 'FINAL_ANSWER: <A|B|C|D>'."
        ),
    },
    # --- HumanEval-style executable Python coding ---
    {
        "id": "code_01",
        "family": "coding",
        "type": "python_test",
        "prompt": (
            "Write a Python function `longest_increasing_subseq_len(nums: list[int]) -> int` "
            "that returns the length of the strictly longest increasing subsequence in O(n log n) time. "
            "Provide the implementation inside a ```python ... ``` code block."
        ),
        "test_code": (
            "assert longest_increasing_subseq_len([]) == 0\n"
            "assert longest_increasing_subseq_len([10, 9, 2, 5, 3, 7, 101, 18]) == 4\n"
            "assert longest_increasing_subseq_len([0, 1, 0, 3, 2, 3]) == 4\n"
            "assert longest_increasing_subseq_len([7, 7, 7, 7]) == 1\n"
        ),
    },
    {
        "id": "code_02",
        "family": "coding",
        "type": "python_test",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping closed intervals [start, end] and returns them sorted by start. "
            "Provide the implementation inside a ```python ... ``` code block."
        ),
        "test_code": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
        ),
    },
    {
        "id": "code_03",
        "family": "coding",
        "type": "python_test",
        "prompt": (
            "Write a Python function `edit_distance(a: str, b: str) -> int` that computes the "
            "Levenshtein edit distance (insertions, deletions, substitutions) between strings a and b. "
            "Provide the implementation inside a ```python ... ``` code block."
        ),
        "test_code": (
            "assert edit_distance('', '') == 0\n"
            "assert edit_distance('kitten', 'sitting') == 3\n"
            "assert edit_distance('intention', 'execution') == 5\n"
            "assert edit_distance('abc', 'abc') == 0\n"
        ),
    },
]


def grade_item(item: dict, text: str) -> tuple[bool, str]:
    t = item["type"]
    if t == "number":
        m = re.findall(r"FINAL_ANSWER\s*:\s*([-+]?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        if not m:
            m = re.findall(r"\\boxed\{([^}]+)\}", text)
        if not m:
            nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
            pred = nums[-1] if nums else ""
        else:
            pred = m[-1].strip()
        try:
            ok = abs(float(pred) - float(item["answer"])) < 1e-6
        except ValueError:
            ok = pred == str(item["answer"])
        return ok, pred
    if t == "mcq":
        m = re.findall(r"FINAL_ANSWER\s*:\s*\(?([A-D])\)?", text, flags=re.IGNORECASE)
        if not m:
            m = re.findall(r"\b([A-D])\b", text[-60:])
        pred = m[-1].upper() if m else ""
        return pred == item["answer"].upper(), pred
    if t == "python_test":
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        code = blocks[-1] if blocks else text
        script = code + "\n\n" + item["test_code"] + "\nprint('KIMI_TEST_OK')\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            tpath = tf.name
        try:
            cp = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=10)
            ok = cp.returncode == 0 and "KIMI_TEST_OK" in cp.stdout
            detail = "PASS" if ok else f"rc={cp.returncode} err={cp.stderr[-200:]}"
            return ok, detail
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        finally:
            try:
                os.unlink(tpath)
            except OSError:
                pass
    raise ValueError(f"Unknown item type: {t}")


def parse_ds4_stderr(stderr: str) -> dict:
    info: dict = {}
    # Capture throughput / timing / cache lines reported by ds4
    for line in stderr.splitlines():
        m = re.search(r"(\d+)\s+tokens?\s+in\s+([\d.]+)\s*s\s*\(([\d.]+)\s*tok/s\)", line)
        if m:
            info["gen_tokens"] = int(m.group(1))
            info["gen_secs"] = float(m.group(2))
            info["tok_per_s"] = float(m.group(3))
        m2 = re.search(r"decode:\s*([\d.]+)\s*tok/s", line)
        if m2:
            info["decode_tok_s"] = float(m2.group(1))
        m3 = re.search(r"expert cache:\s*device\s+(\d+),\s*host\s+(\d+),\s*disk\s+(\d+)", line)
        if m3:
            info.setdefault("cache_device", 0)
            info.setdefault("cache_host", 0)
            info.setdefault("cache_disk", 0)
            info["cache_device"] += int(m3.group(1))
            info["cache_host"] += int(m3.group(2))
            info["cache_disk"] += int(m3.group(3))
    return info


def run_eval(args: argparse.Namespace) -> None:
    if args.dataset:
        items = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    else:
        items = BUILTIN_SUITE
    if args.limit:
        items = items[: args.limit]

    env = os.environ.copy()
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    results = []
    by_family: dict[str, list[bool]] = defaultdict(list)

    for idx, item in enumerate(items, 1):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as pf:
            pf.write(item["prompt"])
            ppath = pf.name
        cmd = [
            str(args.ds4_bin),
            "-m", str(args.model),
            "--cuda",
            "--ssd-streaming",
            "--prompt-file", ppath,
            "-n", str(args.max_tokens),
            "--temp", "0",
            "--nothink",
        ]
        if args.ctx:
            cmd += ["-c", str(args.ctx)]
        t0 = time.perf_counter()
        cp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
        elapsed = time.perf_counter() - t0
        os.unlink(ppath)

        ok, detail = grade_item(item, cp.stdout)
        stats = parse_ds4_stderr(cp.stderr)
        by_family[item["family"]].append(ok)
        rec = {
            "id": item["id"],
            "family": item["family"],
            "correct": ok,
            "detail": detail,
            "returncode": cp.returncode,
            "wall_s": round(elapsed, 3),
            "stats": stats,
            "output_tail": cp.stdout[-400:],
        }
        results.append(rec)
        print(f"[{idx}/{len(items)}] {item['id']} ({item['family']}): {'PASS' if ok else 'FAIL'} ({detail}) wall={elapsed:.1f}s stats={stats}", flush=True)

    summary = {
        "label": args.label,
        "model": str(args.model),
        "env_overrides": args.env,
        "total": len(results),
        "overall_acc_pct": 100.0 * sum(r["correct"] for r in results) / max(len(results), 1),
        "by_family": {
            fam: {
                "n": len(vals),
                "correct": sum(vals),
                "acc_pct": 100.0 * sum(vals) / max(len(vals), 1),
            }
            for fam, vals in sorted(by_family.items())
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


def run_compare(ref_path: Path, test_path: Path, noninf_pp: float) -> int:
    ref = json.loads(ref_path.read_text())
    tst = json.loads(test_path.read_text())
    ref_map = {r["id"]: r for r in ref["results"]}
    tst_map = {r["id"]: r for r in tst["results"]}
    common = sorted(set(ref_map) & set(tst_map))
    if not common:
        raise ValueError("No overlapping item IDs between ref and test runs")

    fam_pairs: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for iid in common:
        fam = ref_map[iid]["family"]
        fam_pairs[fam].append((bool(ref_map[iid]["correct"]), bool(tst_map[iid]["correct"])))

    report = {"ref": ref.get("label"), "test": tst.get("label"), "noninferiority_pp": noninf_pp, "families": {}}
    all_pass = True
    for fam, pairs in sorted(fam_pairs.items()):
        n = len(pairs)
        r_acc = 100.0 * sum(a for a, _ in pairs) / n
        t_acc = 100.0 * sum(b for _, b in pairs) / n
        delta = t_acc - r_acc
        passed = delta >= -noninf_pp
        if not passed:
            all_pass = False
        report["families"][fam] = {
            "n": n,
            "ref_acc_pct": round(r_acc, 2),
            "test_acc_pct": round(t_acc, 2),
            "delta_pp": round(delta, 2),
            "both_ok": sum(a and b for a, b in pairs),
            "ref_only": sum(a and not b for a, b in pairs),
            "test_only": sum(not a and b for a, b in pairs),
            "both_fail": sum(not a and not b for a, b in pairs),
            "pass": passed,
        }
    report["overall_pass"] = all_pass
    print(json.dumps(report, indent=2))
    return 0 if all_pass else 2


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", nargs=2, type=Path, metavar=("REF_JSON", "TEST_JSON"))
    p.add_argument("--noninf-pp", type=float, default=2.0)
    p.add_argument("--ds4-bin", type=Path, default=Path("$KIMI_DIR/ds4-kimi-spark/ds4"))
    p.add_argument("--model", type=Path)
    p.add_argument("--dataset", type=Path, help="Optional JSONL file of eval items")
    p.add_argument("--out", type=Path)
    p.add_argument("--label", default="run")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--env", action="append", default=[], help="KEY=VAL env var overrides for ds4")
    args = p.parse_args()

    if args.compare:
        return run_compare(args.compare[0], args.compare[1], args.noninf_pp)
    if not args.model or not args.out:
        p.error("--model and --out required when running eval")
    run_eval(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
