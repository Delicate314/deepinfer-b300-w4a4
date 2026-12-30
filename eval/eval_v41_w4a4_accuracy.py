from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

_DEEPINFER_DIR = os.environ.get("DEEPINFER_DIR", str(Path.cwd()))
sys.path.insert(0, _DEEPINFER_DIR)
sys.path.insert(0, f"{_DEEPINFER_DIR}/examples")
sys.path.insert(0, f"{_DEEPINFER_DIR}/eval")

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

MODE_FILE = Path("/dev/shm/deepinfer_w4a4_mode")
SYNC_DIR = Path("/dev/shm/deepinfer_w4a4_sync")
DATA_DIR = Path(os.environ.get("EVAL_DATA_DIR", "./eval_data"))
OUT_JSON = Path("./logs/v41_w4a4_model_accuracy.json")

EP_SIZE = 4
DP_SIZE = 4


def file_barrier(tag: str, dp_rank: int, dp_size: int) -> None:
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    flag = SYNC_DIR / f"{tag}.r{dp_rank}"
    flag.write_text("1")
    while True:
        if all((SYNC_DIR / f"{tag}.r{r}").exists() for r in range(dp_size)):
            break
        time.sleep(0.02)


def set_mode_sync(mode: str, step_tag: str, dp_rank: int, dp_size: int) -> None:
    file_barrier(f"pre_{step_tag}_{mode}", dp_rank, dp_size)
    if dp_rank == 0:
        MODE_FILE.write_text(mode)
    file_barrier(f"post_{step_tag}_{mode}", dp_rank, dp_size)


def extract_lp(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else None
    if isinstance(val, dict):
        for v in val.values():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                return float(v)
            if hasattr(v, "logprob") and math.isfinite(float(v.logprob)):
                return float(v.logprob)
    if hasattr(val, "logprob"):
        f = float(val.logprob)
        return f if math.isfinite(f) else None
    return None


def extract_gsm8k_pred(text: str) -> tuple[str | None, str]:
    from aime.bench import extract_boxed
    _, has_think, ans = text.rpartition("</think>")
    body = ans if has_think else text
    boxed = extract_boxed(body)
    if boxed is not None:
        m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed)
        if m:
            return m[-1].replace(",", "").rstrip("."), "boxed"
    # Check #### or final number
    m_hash = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", body)
    if m_hash:
        return m_hash[-1].replace(",", "").rstrip("."), "hash"
    tail = body[-400:]
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
    if nums:
        return nums[-1].replace(",", "").rstrip("."), "tail_num"
    return None, "none"


def gsm8k_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold.replace(",", ""))) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def main(dp_size: int, dp_rank: int) -> None:
    setup_common_env(
        model_name=DEFAULT_MODEL_NAME,
        sampler_force_topk=0,
        set_override_experts=True,
        enable_eplb=False,
    )
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "3"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"
    os.environ["DEEPINFER_ENFORCE_EAGER"] = "1"
    os.environ["DEEPINFER_W4A4_EVAL"] = "1"
    os.environ["DEEPINFER_DECODE_TOKEN_BLACKLIST"] = "0,2,129262..129264"
    os.environ["DEEPINFER_LOGGING_INTERVAL_STEP"] = "0"
    if dp_rank == 0:
        if SYNC_DIR.exists():
            for p in SYNC_DIR.iterdir():
                p.unlink(missing_ok=True)
        MODE_FILE.write_text("w4a8")

    llm = create_llm(
        DEFAULT_MODEL_NAME,
        dp_rank,
        ep_size=EP_SIZE,
        cp_size=1,
        data_parallel_size=dp_size,
        max_num_batched_tokens=32768,
        max_model_len=32768,
        max_num_seqs=128,
        gpu_memory_utilization=0.88,
        lookahead_tokens=1,
    )

    from deepinfer.sampling_params import SamplingParams
    from common.encoder import load_encoder
    from aime.bench import extract_answer_with_source as aime_extract, is_correct as aime_correct, EN_BOXED_INSTR as AIME_PROMPT
    from gpqa.bench import extract_answer_with_source as gpqa_extract, is_correct as gpqa_correct, GPQA_PROMPT, _strip_trailing_instruction

    tokenizer = llm.llm_engine.tokenizer
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    if dp_rank == 0:
        print(f"Tokenizer eos_token_id={eos_id}", flush=True)
    encoder = load_encoder(DEFAULT_MODEL_NAME)

    # =========================================================================
    # SUITE 1: Exact Teacher-Forced WikiText-2 PPL & Logprob Drift (16,384 tok)
    # =========================================================================
    wt_text = (DATA_DIR / "wikitext2_test.txt").read_text()
    wt_ids = tokenizer.encode(wt_text)
    chunk_len = 1024
    num_chunks = 16  # 16 * 1024 = 16,384 tokens across 4 ranks (4 chunks/rank)
    wt_chunks = [wt_ids[i * chunk_len : (i + 1) * chunk_len] for i in range(num_chunks)]
    my_wt_indices = list(range(dp_rank, num_chunks, dp_size))
    my_wt_chunks = [wt_chunks[i] for i in my_wt_indices]

    ppl_modes = ["w4a8", "full", "l2_only", "l1_only", "skip_edge"]
    for mode in ppl_modes:
        set_mode_sync(mode, "wt2", dp_rank, dp_size)
        t0 = time.perf_counter()
        sps = [
            SamplingParams(temperature=1.0, max_tokens=1, ignore_eos=True, prompt_logprobs=True, top_logprobs=0, eos_id=eos_id)
            for _ in my_wt_chunks
        ]
        outputs = llm.generate(prompts=None, prompt_token_ids=my_wt_chunks, sampling_params=sps, use_tqdm=False)
        dt = time.perf_counter() - t0
        rank_lps = {}
        for idx, out in zip(my_wt_indices, outputs):
            raw = out[0].prompt_logprobs or []
            lps = [extract_lp(v) for v in raw[1:]]  # skip BOS/first token
            rank_lps[str(idx)] = lps
        (SYNC_DIR / f"wt2_{mode}_r{dp_rank}.json").write_text(json.dumps(rank_lps))
        file_barrier(f"wt2_done_{mode}", dp_rank, dp_size)
        if dp_rank == 0:
            print(f"[Suite 1 WikiText-2] mode={mode:10s} finished in {dt:.1f}s", flush=True)

    # =========================================================================
    # SUITE 2: Real Downstream Reasoning (GSM8K-100 + GPQA-198 + AIME-30)
    # =========================================================================
    gsm_rows = load_jsonl(DATA_DIR / "gsm8k_200.jsonl")[:100]
    gpqa_rows = load_jsonl(DATA_DIR / "gpqa_diamond.jsonl")[:198]
    aime_rows = load_jsonl(DATA_DIR / "aime_2026.jsonl")[:30]

    all_tasks = []
    for r in gsm_rows:
        prompt = encoder.encode_messages(
            [{"role": "user", "content": f"Solve the following math problem step by step and put your final numerical answer in \\boxed{{}}.\n\n{r['question']}"}],
            thinking_mode="thinking", reasoning_effort=50,
        )
        all_tasks.append({"bench": "gsm8k", "task_id": r["task_id"], "answer": r["answer"], "prompt": prompt, "max_tokens": 2048})
    for r in gpqa_rows:
        q = _strip_trailing_instruction(r["question"])
        prompt = encoder.encode_messages(
            [{"role": "user", "content": GPQA_PROMPT.format(question=q)}],
            thinking_mode="thinking", reasoning_effort=50,
        )
        all_tasks.append({"bench": "gpqa", "task_id": r["task_id"], "answer": r["answer"], "prompt": prompt, "max_tokens": 4096})
    for r in aime_rows:
        prompt = encoder.encode_messages(
            [{"role": "user", "content": AIME_PROMPT.format(question=r["question"].strip())}],
            thinking_mode="thinking", reasoning_effort=50,
        )
        all_tasks.append({"bench": "aime", "task_id": r["task_id"], "answer": r["answer"], "prompt": prompt, "max_tokens": 8192})

    # Round-robin shard across 4 DP ranks so every rank gets an equal mix of gsm8k, gpqa, aime
    my_task_indices = list(range(dp_rank, len(all_tasks), dp_size))
    my_tasks = [all_tasks[i] for i in my_task_indices]

    gen_modes = ["w4a8", "full", "l2_only", "prefill_only"]
    for mode in gen_modes:
        set_mode_sync(mode, "gen", dp_rank, dp_size)
        t0 = time.perf_counter()
        prompts = [t["prompt"] for t in my_tasks]
        sps = [
            SamplingParams(temperature=0.0, max_tokens=t["max_tokens"], seq_seed=42, eos_id=eos_id)
            for t in my_tasks
        ]
        outputs = llm.generate(prompts=prompts, sampling_params=sps, use_tqdm=False)
        dt = time.perf_counter() - t0
        rank_res = []
        for task, out in zip(my_tasks, outputs):
            text = tokenizer.decode([x.token_id for x in out], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            logps = [x.token_logprobs for x in out if math.isfinite(x.token_logprobs)]
            n_target = sum(1 for x in out if x.draft_tok > 0)
            n_draft = sum(x.draft_tok for x in out) - n_target
            n_acc = sum(x.accept_tok for x in out) - n_target
            if task["bench"] == "gsm8k":
                pred, src = extract_gsm8k_pred(text)
                ok = gsm8k_correct(pred, task["answer"])
            elif task["bench"] == "gpqa":
                pred, src = gpqa_extract(text)
                ok = gpqa_correct(pred, task["answer"])
            else:
                pred, src = aime_extract(text)
                ok = aime_correct(pred, task["answer"])
            rank_res.append({
                "bench": task["bench"],
                "task_id": task["task_id"],
                "gold": task["answer"],
                "pred": pred,
                "src": src,
                "correct": bool(ok),
                "out_tokens": len(out),
                "finish_reason": str(out[-1].finish_reason) if out else "empty",
                "mean_nll": (-sum(logps) / len(logps)) if logps else 0.0,
                "n_draft": n_draft,
                "n_acc": n_acc,
            })
        (SYNC_DIR / f"gen_{mode}_r{dp_rank}.json").write_text(json.dumps(rank_res))
        file_barrier(f"gen_done_{mode}", dp_rank, dp_size)
        if dp_rank == 0:
            print(f"[Suite 2 Reasoning] mode={mode:12s} ({len(all_tasks)} tasks) finished in {dt:.1f}s", flush=True)

    # =========================================================================
    # AGGREGATE & REPORT ON RANK 0
    # =========================================================================
    if dp_rank == 0:
        summary = {"wikitext2_ppl": {}, "benchmarks": {}}

        # Aggregate WikiText-2
        base_lps = []
        merged_wt = {}
        for mode in ppl_modes:
            all_chunks_lps = {}
            for r in range(dp_size):
                all_chunks_lps.update(json.loads((SYNC_DIR / f"wt2_{mode}_r{r}.json").read_text()))
            flat = []
            for i in range(num_chunks):
                flat.extend(all_chunks_lps[str(i)])
            merged_wt[mode] = flat
        ref = merged_wt["w4a8"]
        valid_idx = [i for i, v in enumerate(ref) if v is not None]
        ref_vals = [ref[i] for i in valid_idx]
        ref_ppl = math.exp(-sum(ref_vals) / len(ref_vals))

        print("\n=== SUITE 1: WikiText-2 Teacher-Forced PPL & Logprob Drift (16,384 tokens) ===", flush=True)
        for mode in ppl_modes:
            vals = [merged_wt[mode][i] for i in valid_idx]
            ppl = math.exp(-sum(vals) / len(vals))
            diffs = [abs(a - b) for a, b in zip(vals, ref_vals)]
            sdiffs = sorted(diffs)
            mae = sum(diffs) / len(diffs)
            rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
            p95 = sdiffs[int(0.95 * len(sdiffs))]
            p99 = sdiffs[int(0.99 * len(sdiffs))]
            dppl = ppl - ref_ppl
            dppl_pct = (ppl / ref_ppl - 1.0) * 100.0
            summary["wikitext2_ppl"][mode] = {
                "n_tokens": len(vals),
                "ppl": round(ppl, 4),
                "delta_ppl": round(dppl, 4),
                "delta_ppl_pct": round(dppl_pct, 3),
                "logp_mae": round(mae, 5),
                "logp_rmse": round(rmse, 5),
                "logp_p95": round(p95, 5),
                "logp_p99": round(p99, 5),
            }
            print(
                f"  {mode:10s} | PPL={ppl:7.4f} (dPPL={dppl:+7.4f} / {dppl_pct:+6.2f}%) | "
                f"logp MAE={mae:.4f} RMSE={rmse:.4f} P95={p95:.4f} P99={p99:.4f}",
                flush=True,
            )

        # Aggregate Reasoning Benchmarks
        all_gen = {}
        for mode in gen_modes:
            rows = []
            for r in range(dp_size):
                rows.extend(json.loads((SYNC_DIR / f"gen_{mode}_r{r}.json").read_text()))
            all_gen[mode] = {x["task_id"]: x for x in rows}

        print("\n=== SUITE 2: Real Downstream Reasoning Accuracy (Greedy temp=0, effort=50, nextn=3) ===", flush=True)
        base_map = all_gen["w4a8"]
        for mode in gen_modes:
            m_map = all_gen[mode]
            summary["benchmarks"][mode] = {}
            for bname in ("gsm8k", "gpqa", "aime"):
                brows = [x for x in m_map.values() if x["bench"] == bname]
                n = len(brows)
                n_ok = sum(1 for x in brows if x["correct"])
                acc = n_ok / n * 100.0
                avg_tok = sum(x["out_tokens"] for x in brows) / n
                trunc = sum(1 for x in brows if "length" in x["finish_reason"].lower())
                tot_draft = sum(x["n_draft"] for x in brows)
                tot_acc = sum(x["n_acc"] for x in brows)
                mtp_acc = (tot_acc / tot_draft * 100.0) if tot_draft > 0 else 0.0
                same_pred = sum(1 for x in brows if x["pred"] == base_map[x["task_id"]]["pred"]) / n * 100.0
                c2w = sum(1 for x in brows if base_map[x["task_id"]]["correct"] and not x["correct"])
                w2c = sum(1 for x in brows if not base_map[x["task_id"]]["correct"] and x["correct"])
                summary["benchmarks"][mode][bname] = {
                    "n": n, "correct": n_ok, "acc_pct": round(acc, 2),
                    "delta_acc_pp": round(acc - (sum(1 for x in base_map.values() if x["bench"] == bname and x["correct"]) / n * 100.0), 2),
                    "c2w": c2w, "w2c": w2c,
                    "same_pred_pct": round(same_pred, 1),
                    "avg_tokens": round(avg_tok, 1),
                    "truncated": trunc,
                    "mtp_accept_pct": round(mtp_acc, 2),
                }
                print(
                    f"  {mode:12s} | {bname:5s} ({n:3d}) | Acc={n_ok:3d}/{n:3d} ({acc:5.2f}%, d={summary['benchmarks'][mode][bname]['delta_acc_pp']:+6.2f}pp, "
                    f"C->W:{c2w:2d}/W->C:{w2c:2d}) | same_pred={same_pred:5.1f}% | avg_tok={avg_tok:6.1f} (trunc={trunc:2d}) | MTP_acc={mtp_acc:5.2f}%",
                    flush=True,
                )

        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(summary, indent=2))
        print(f"\nW4A4_MODEL_ACCURACY_DONE -> {OUT_JSON}", flush=True)

    file_barrier("all_done", dp_rank, dp_size)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP_SIZE)
