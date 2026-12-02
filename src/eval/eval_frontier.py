#!/usr/bin/env python3
"""Kimi-Spark Benchmark Frontier Hard Benchmark Runner & Paired Comparator (over warm-cache ds4 --k3-serve).

Downloads real public frontier benchmarks from HuggingFace into a deterministic cached JSONL suite:
  - AIME 2024 / 2025 (competition math, exact integer 0..999)
  - MATH-500 Level 5 (hardest competition math)
  - GPQA-Diamond (PhD-level science MCQ)
  - HumanEval (official executable Python coding + unit tests)

Evaluates against a live OpenAI-compatible `ds4 --k3-serve` endpoint (keeping the spine + unified
expert cache warm across turns, matching real production serving) and logs per-item accuracy,
warm output tok/s, and exact paired comparisons (--compare ref.json test.json).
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
import urllib.request
from collections import defaultdict
from pathlib import Path


def extract_boxed(text: str) -> str:
    """Extract the last \\boxed{...} expression supporting nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def norm_math(s: str) -> str:
    s = str(s).strip()
    s = s.replace("\\$", "").replace("$", "").replace(" ", "")
    # Strip thousands separators (e.g. 1,000 -> 1000) without mangling root lists (e.g. -2,1)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = re.sub(r"^\\text\{([^}]*)\}$", r"\1", s)
    s = re.sub(r"^\\mathrm\{([^}]*)\}$", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    # Strip trailing period
    s = s.rstrip(".")
    # Canonical integer check (e.g. 042 -> 42, 42.0 -> 42)
    if re.fullmatch(r"[-+]?\d+(?:\.0+)?", s):
        return str(int(float(s)))
    return s


def grade_item(item: dict, text: str) -> tuple[bool, str]:
    t = item["type"]
    if t == "aime_int":
        ans = str(int(str(item["answer"]).strip()))
        pred = extract_boxed(text)
        if not pred:
            m = re.findall(r"FINAL_ANSWER\s*:\s*(\d+)", text, flags=re.IGNORECASE)
            pred = m[-1] if m else ""
        if not pred:
            nums = re.findall(r"\b(\d{1,3})\b", text[-200:])
            pred = nums[-1] if nums else ""
        pred_clean = norm_math(pred)
        return pred_clean == ans, pred_clean

    if t == "math_boxed":
        ans = norm_math(item["answer"])
        pred = extract_boxed(text)
        if not pred:
            m = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
            pred = m[-1].strip() if m else ""
        pred_clean = norm_math(pred)
        if pred_clean == ans:
            return True, pred_clean
        # Strip leading variable assignment e.g. x=5 vs 5
        a_rhs = re.sub(r"^[a-zA-Z]=", "", ans)
        p_rhs = re.sub(r"^[a-zA-Z]=", "", pred_clean)
        if a_rhs == p_rhs and a_rhs:
            return True, pred_clean
        # Unordered root list e.g. 1,-2 vs -2,1 (only when not a parenthesized tuple)
        if "," in ans and "," in pred_clean and not ans.startswith("(") and not pred_clean.startswith("("):
            if sorted(ans.split(",")) == sorted(pred_clean.split(",")):
                return True, pred_clean
        # Try float equivalence for simple fractions/decimals
        try:
            def to_f(expr: str) -> float:
                m = re.fullmatch(r"\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}", expr)
                if m:
                    return float(m.group(1)) / float(m.group(2))
                return float(expr)
            if abs(to_f(p_rhs) - to_f(a_rhs)) < 1e-6:
                return True, pred_clean
        except Exception:
            pass
        return False, pred_clean

    if t == "mcq":
        ans = str(item["answer"]).strip().upper()
        pred = extract_boxed(text).upper()
        m_box = re.search(r"([A-D])", pred)
        if m_box:
            pred = m_box.group(1)
        else:
            m = re.findall(r"(?:FINAL_ANSWER|Answer)\s*[:\*]*\s*\(?([A-D])\)?", text, flags=re.IGNORECASE)
            if not m:
                m = re.findall(r"\b([A-D])\b", text[-120:])
            pred = m[-1].upper() if m else ""
        return pred == ans, pred

    if t == "humaneval":
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        code = blocks[-1] if blocks else text
        # If the model only wrote the function body or full function, support both
        prompt_prefix = item["prompt_code"]
        entry = item["entry_point"]
        if f"def {entry}" in code:
            # Ensure standard imports from prompt_prefix are present
            imports = "\n".join(l for l in prompt_prefix.splitlines() if l.startswith(("from ", "import ")))
            full = imports + "\n\n" + code
        else:
            full = prompt_prefix + "\n" + code
        script = full + "\n\n" + item["test_code"] + f"\ncheck({entry})\nprint('KIMI_HE_OK')\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            tpath = tf.name
        try:
            cp = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=10)
            ok = cp.returncode == 0 and "KIMI_HE_OK" in cp.stdout
            detail = "PASS" if ok else f"rc={cp.returncode} err={cp.stderr[-180:]}"
            return ok, detail
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        finally:
            try:
                os.unlink(tpath)
            except OSError:
                pass

    raise ValueError(f"Unknown type: {t}")


def fetch_hf_rows(dataset: str, config: str, split: str, length: int = 100, offset: int = 0) -> list[dict]:
    import urllib.parse
    qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "KimiSparkEval/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [r["row"] for r in data.get("rows", [])]


def build_suite(out_path: Path, n_aime: int, n_math5: int, n_gpqa: int, n_he: int) -> None:
    items: list[dict] = []

    # 1. AIME 2024 (real competition math)
    if n_aime > 0:
        rows = fetch_hf_rows("HuggingFaceH4/aime_2024", "default", "train", length=30)
        for i, row in enumerate(rows[:n_aime]):
            prob = row.get("problem") or row.get("Problem")
            ans = str(row.get("answer") or row.get("Answer")).strip()
            items.append({
                "id": f"aime24_{i+1:02d}",
                "family": "aime24",
                "type": "aime_int",
                "answer": ans,
                "prompt": f"Solve the following AIME problem. Put your final integer answer inside \\boxed{{}}.\n\n{prob}",
            })
        print(f"Loaded {min(n_aime, len(rows))} AIME-2024 problems", flush=True)

    # 2. MATH-500 Level 5 (hardest competition math)
    if n_math5 > 0:
        all_rows = []
        for off in (0, 100, 200):
            all_rows.extend(fetch_hf_rows("HuggingFaceH4/MATH-500", "default", "test", length=100, offset=off))
        l5 = [r for r in all_rows if int(r.get("level", 0)) == 5]
        for i, row in enumerate(l5[:n_math5]):
            items.append({
                "id": f"math500_l5_{i+1:02d}",
                "family": "math500_l5",
                "type": "math_boxed",
                "answer": str(row["answer"]).strip(),
                "prompt": f"Solve the following math problem concisely and put your exact final answer inside \\boxed{{}}.\n\n{row['problem']}",
            })
        print(f"Loaded {min(n_math5, len(l5))} MATH-500 Level-5 problems", flush=True)

    # 3. GPQA-Diamond (try ungated public mirrors)
    if n_gpqa > 0:
        gpqa_loaded = False
        for repo, cfg, sp in [
            ("fingertap/GPQA-Diamond", "default", "test"),
            ("hendrydong/gpqa_diamond", "default", "test"),
            ("Wanfq/gpqa", "gpqa_diamond", "train"),
        ]:
            try:
                rows = fetch_hf_rows(repo, cfg, sp, length=min(100, max(n_gpqa, 50)))
                if not rows:
                    continue
                for i, row in enumerate(rows[:n_gpqa]):
                    q = row.get("question") or row.get("Question") or ""
                    ans = str(row.get("answer") or row.get("Answer") or "").strip().upper()
                    if ans not in ("A", "B", "C", "D") and "Correct Answer" in row:
                        import random
                        rng = random.Random(42 + i)
                        choices = [
                            (row["Correct Answer"], True),
                            (row["Incorrect Answer 1"], False),
                            (row["Incorrect Answer 2"], False),
                            (row["Incorrect Answer 3"], False),
                        ]
                        rng.shuffle(choices)
                        letters = ["A", "B", "C", "D"]
                        ans = [letters[k] for k, (_, is_c) in enumerate(choices) if is_c][0]
                        q = q + "\n" + "\n".join(f"{letters[k]}) {txt}" for k, (txt, _) in enumerate(choices))
                    items.append({
                        "id": f"gpqa_d_{i+1:02d}",
                        "family": "gpqa_diamond",
                        "type": "mcq",
                        "answer": ans,
                        "prompt": f"Answer the following graduate-level science multiple-choice question. Put the single letter (A, B, C, or D) inside \\boxed{{}}.\n\n{q}",
                    })
                print(f"Loaded {min(n_gpqa, len(rows))} GPQA-Diamond questions from {repo}", flush=True)
                gpqa_loaded = True
                break
            except Exception as e:
                print(f"GPQA mirror {repo} unavailable: {e}", flush=True)
        if not gpqa_loaded:
            print("WARNING: Could not load GPQA-Diamond from mirrors", flush=True)

    # 4. HumanEval (official executable Python coding, hard tail 100..163)
    if n_he > 0:
        hard_rows = fetch_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", length=64, offset=100)
        for i, row in enumerate(hard_rows[:n_he]):
            items.append({
                "id": f"humaneval_{row['task_id'].split('/')[-1]}",
                "family": "humaneval_hard",
                "type": "humaneval",
                "prompt_code": row["prompt"],
                "entry_point": row["entry_point"],
                "test_code": row["test"],
                "prompt": (
                    "Complete the following Python function. Output the complete working Python "
                    "implementation inside a single ```python ... ``` code block with no extra commentary.\n\n"
                    f"```python\n{row['prompt']}```"
                ),
            })
        print(f"Loaded {min(n_he, len(hard_rows))} HumanEval (hard tail 100+) problems", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"Wrote {len(items)} frontier items -> {out_path}", flush=True)


def query_serve(url: str, prompt: str, max_tokens: int, thinking: bool, effort: str, timeout: int) -> dict:
    payload: dict = {
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if thinking:
        payload["thinking"] = True
        if effort:
            payload["reasoning_effort"] = effort
    else:
        payload["thinking"] = False
        payload["reasoning_effort"] = "none"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    dt = time.perf_counter() - t0
    obj = json.loads(raw)
    msg = obj["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = obj.get("usage") or {}
    comp_tok = int(usage.get("completion_tokens", 0))
    prompt_tok = int(usage.get("prompt_tokens", 0))
    return {
        "content": content,
        "reasoning": reasoning,
        "full_text": (reasoning + "\n" + content).strip() if reasoning else content,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "wall_s": dt,
        "tok_s": comp_tok / max(dt, 1e-6),
    }


def run_eval(args: argparse.Namespace) -> None:
    items = [json.loads(l) for l in args.dataset.read_text().splitlines() if l.strip()]
    if args.families:
        fams = set(args.families.split(","))
        items = [x for x in items if x["family"] in fams]
    if args.per_family_limit:
        counts: dict[str, int] = defaultdict(int)
        filtered = []
        for x in items:
            if counts[x["family"]] < args.per_family_limit:
                filtered.append(x)
                counts[x["family"]] += 1
        items = filtered
    if args.limit:
        items = items[: args.limit]

    # Optional warmup turn so unified cache is warm before timing!
    if args.warmup:
        print("Running 1 warmup prompt to populate unified RAM expert cache...", flush=True)
        w = query_serve(
            args.url,
            "Write a concise Python implementation of red-black tree insertion and explain its invariants.",
            max_tokens=192, thinking=False, effort="none", timeout=args.timeout,
        )
        print(f"Warmup done: {w['completion_tokens']} tok in {w['wall_s']:.1f}s ({w['tok_s']:.2f} tok/s)", flush=True)

    results = []
    by_family: dict[str, list[bool]] = defaultdict(list)
    tok_total = 0
    sec_total = 0.0

    # Resume support if output file already exists
    done_map = {}
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text())
        for r in prev.get("results", []):
            done_map[r["id"]] = r
        print(f"Resuming with {len(done_map)} completed items from {args.out}", flush=True)

    for idx, item in enumerate(items, 1):
        if item["id"] in done_map:
            rec = done_map[item["id"]]
            results.append(rec)
            by_family[item["family"]].append(bool(rec["correct"]))
            tok_total += rec.get("completion_tokens", 0)
            sec_total += rec.get("wall_s", 0.0)
            continue

        mt = args.max_tokens_think if args.thinking else args.max_tokens
        res = query_serve(args.url, item["prompt"], mt, args.thinking, args.reasoning_effort, args.timeout)
        # Grade primarily on content, fallback to full_text if content empty
        ok, detail = grade_item(item, res["content"] if res["content"].strip() else res["full_text"])
        by_family[item["family"]].append(ok)
        tok_total += res["completion_tokens"]
        sec_total += res["wall_s"]
        rec = {
            "id": item["id"],
            "family": item["family"],
            "correct": ok,
            "detail": detail,
            "gold": item.get("answer", "unit_tests"),
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "wall_s": round(res["wall_s"], 3),
            "tok_s": round(res["tok_s"], 3),
            "reasoning_chars": len(res["reasoning"]),
            "content_tail": res["content"][-300:],
        }
        results.append(rec)
        print(
            f"[{idx}/{len(items)}] {item['id']} ({item['family']}): "
            f"{'PASS' if ok else 'FAIL'} (pred={detail} gold={rec['gold']}) "
            f"{res['completion_tokens']} tok in {res['wall_s']:.1f}s ({res['tok_s']:.2f} tok/s)",
            flush=True,
        )
        # Checkpoint after every item!
        summary = {
            "label": args.label,
            "thinking": args.thinking,
            "reasoning_effort": args.reasoning_effort,
            "total": len(results),
            "overall_acc_pct": round(100.0 * sum(r["correct"] for r in results) / max(len(results), 1), 2),
            "aggregate_tok_s": round(tok_total / max(sec_total, 1e-6), 3),
            "by_family": {
                fam: {"n": len(v), "correct": sum(v), "acc_pct": round(100.0 * sum(v) / max(len(v), 1), 2)}
                for fam, v in sorted(by_family.items())
            },
            "results": results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")

    summary = {
        "label": args.label,
        "thinking": args.thinking,
        "reasoning_effort": args.reasoning_effort,
        "total": len(results),
        "overall_acc_pct": round(100.0 * sum(r["correct"] for r in results) / max(len(results), 1), 2),
        "aggregate_tok_s": round(tok_total / max(sec_total, 1e-6), 3),
        "by_family": {
            fam: {"n": len(v), "correct": sum(v), "acc_pct": round(100.0 * sum(v) / max(len(v), 1), 2)}
            for fam, v in sorted(by_family.items())
        },
        "results": results,
    }
    print("\n=== FINAL FRONTIER SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


def run_compare(ref_p: Path, tst_p: Path, noninf_pp: float) -> int:
    ref = json.loads(ref_p.read_text())
    tst = json.loads(tst_p.read_text())
    rm = {r["id"]: r for r in ref["results"]}
    tm = {r["id"]: r for r in tst["results"]}
    common = sorted(set(rm) & set(tm))
    fam_pairs = defaultdict(list)
    for iid in common:
        fam_pairs[rm[iid]["family"]].append((bool(rm[iid]["correct"]), bool(tm[iid]["correct"])))
    rep = {
        "ref": ref.get("label"),
        "test": tst.get("label"),
        "n_common": len(common),
        "ref_agg_tok_s": ref.get("aggregate_tok_s"),
        "test_agg_tok_s": tst.get("aggregate_tok_s"),
        "families": {},
    }
    overall_ref = sum(bool(rm[i]["correct"]) for i in common)
    overall_tst = sum(bool(tm[i]["correct"]) for i in common)
    rep["overall_ref_pct"] = round(100.0 * overall_ref / max(len(common), 1), 2)
    rep["overall_test_pct"] = round(100.0 * overall_tst / max(len(common), 1), 2)
    rep["overall_delta_pp"] = round(rep["overall_test_pct"] - rep["overall_ref_pct"], 2)
    for fam, pairs in sorted(fam_pairs.items()):
        n = len(pairs)
        ra = 100.0 * sum(a for a, _ in pairs) / n
        ta = 100.0 * sum(b for _, b in pairs) / n
        rep["families"][fam] = {
            "n": n,
            "ref_acc_pct": round(ra, 2),
            "test_acc_pct": round(ta, 2),
            "delta_pp": round(ta - ra, 2),
            "both_ok": sum(a and b for a, b in pairs),
            "ref_only": sum(a and not b for a, b in pairs),
            "test_only": sum(not a and b for a, b in pairs),
            "both_fail": sum(not a and not b for a, b in pairs),
            "pass": (ta - ra) >= -noninf_pp,
        }
    print(json.dumps(rep, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--out", type=Path, required=True)
    pb.add_argument("--n-aime", type=int, default=15)
    pb.add_argument("--n-math5", type=int, default=20)
    pb.add_argument("--n-gpqa", type=int, default=25)
    pb.add_argument("--n-he", type=int, default=20)

    pe = sub.add_parser("eval")
    pe.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    pe.add_argument("--dataset", type=Path, required=True)
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--label", default="run")
    pe.add_argument("--families", default="")
    pe.add_argument("--per-family-limit", type=int, default=0)
    pe.add_argument("--limit", type=int, default=0)
    pe.add_argument("--max-tokens", type=int, default=768)
    pe.add_argument("--max-tokens-think", type=int, default=2048)
    pe.add_argument("--thinking", action="store_true")
    pe.add_argument("--reasoning-effort", default="low")
    pe.add_argument("--warmup", action="store_true")
    pe.add_argument("--resume", action="store_true")
    pe.add_argument("--timeout", type=int, default=600)

    pc = sub.add_parser("compare")
    pc.add_argument("ref", type=Path)
    pc.add_argument("test", type=Path)
    pc.add_argument("--noninf-pp", type=float, default=2.0)

    args = ap.parse_args()
    if args.cmd == "build":
        build_suite(args.out, args.n_aime, args.n_math5, args.n_gpqa, args.n_he)
    elif args.cmd == "eval":
        run_eval(args)
    elif args.cmd == "compare":
        return run_compare(args.ref, args.test, args.noninf_pp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
