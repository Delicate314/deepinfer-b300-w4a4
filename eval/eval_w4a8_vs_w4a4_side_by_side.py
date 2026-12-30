from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

_DEEPINFER_DIR = os.environ.get("DEEPINFER_DIR", str(Path.cwd()))
sys.path.insert(0, _DEEPINFER_DIR)
sys.path.insert(0, f"{_DEEPINFER_DIR}/examples")
sys.path.insert(0, f"{_DEEPINFER_DIR}/eval")

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

DATA_DIR = Path(os.environ.get("EVAL_DATA_DIR", "./eval_data"))
EP_SIZE = 4
DP_SIZE = 4

DIVERGENT_PROMPTS = [
    {
        "id": "01_cn_literature",
        "category": "中文散文/文学风格",
        "thinking_mode": "chat",
        "max_tokens": 1024,
        "prompt": "用《滕王阁序》与张岱《湖心亭看雪》杂糅的清冷笔法，写一段 300 字左右的“冬夜独自在高铁站候车”的散文小品。要求意象克制、有文言韵律但不堆砌生僻词，不要套用模板。",
    },
    {
        "id": "02_scifi_story",
        "category": "硬核科幻微小说",
        "thinking_mode": "chat",
        "max_tokens": 1200,
        "prompt": "写一篇 500 字左右的硬核科幻微小说：如果人类发现“遗忘”并不是大脑的缺陷，而是一种跨维度的热力学税，主角是一位试图“逃税”的记忆审计员。要求有反转、细节扎实、克制收尾。",
    },
    {
        "id": "03_product_brainstorm",
        "category": "反直觉商业/产品发散",
        "thinking_mode": "chat",
        "max_tokens": 1500,
        "prompt": "给我 5 个反直觉、但商业逻辑上完全能跑通的“面向 2035 年银发族 + AI 硬件”的创业点子。每个点子必须写清：① 反直觉在哪里；② 为什么 2026 年做不了而 2035 年可以；③ 最可能死在哪个坑里。",
    },
    {
        "id": "04_humor_metaphor",
        "category": "幽默/贯穿式比喻",
        "thinking_mode": "chat",
        "max_tokens": 1200,
        "prompt": "用“一家濒临破产但还想保住三星的米其林餐厅后厨”作为贯穿全文的比喻，幽默又不失专业地解释：为什么大型分布式 GPU 推理集群（Prefill/Decode 分离 + MoE 专家负载均衡 + KV Cache 调度）经常半夜报警。",
    },
    {
        "id": "05_philosophy",
        "category": "开放式哲学与评价框架",
        "thinking_mode": "thinking",
        "reasoning_effort": 30,
        "max_tokens": 2048,
        "prompt": "如果两个 AI 模型在所有公开基准测试（数学、代码、知识问答）上得分完全相同，但在面对“如何安慰一位刚失业的 40 岁工程师”或“什么是值得过的人生”时给出了截然不同的回答，我们该用什么标准评判谁“更像真正理解了世界”？请提出你自己的评价框架，不要泛泛而谈。",
    },
    {
        "id": "06_empathy_roleplay",
        "category": "克制角色扮演/共情对话",
        "thinking_mode": "chat",
        "max_tokens": 1024,
        "prompt": "你是一位在深夜老面馆工作了 20 年的老板，说话克制、带一点烟火气、绝不说教也不用鸡汤。一位刚被裁员的 35 岁工程师凌晨一点点了一碗阳春面，低声说：“我好像把最好的十年都写进了一个没人记得的系统里。”写出你们 4–5 轮自然真实的对话。",
    },
    {
        "id": "07_sys_arch_design",
        "category": "开放式系统架构设计",
        "thinking_mode": "thinking",
        "reasoning_effort": 30,
        "max_tokens": 2048,
        "prompt": "假设你只有 1 台 8×B300 服务器（单卡 288GB HBM3e），要为一家 500 人研发公司同时提供：① 极低首字延迟的 IDE 代码补全（FIM），② 长上下文代码库审阅（128K），③ 夜间离线批量合成数据。请设计一套具体可落地的调度、量化与显存复用方案，并指出最核心的 3 个工程取舍。",
    },
    {
        "id": "08_alt_history",
        "category": "反事实历史推演",
        "thinking_mode": "chat",
        "max_tokens": 1400,
        "prompt": "如果明朝永乐年间郑和下西洋之后没有实行海禁，反而建立了一套由江南商帮与官府共治的“印度洋特许贸易公司”，推演 1500–1700 年间全球白银流动、航海技术传播与欧洲大航海时代可能发生的连锁变化。分 3 个历史阶段，保持严肃史学推演口吻，避免爽文腔。",
    },
    {
        "id": "09_modern_poetry",
        "category": "多约束现代诗与自评",
        "thinking_mode": "chat",
        "max_tokens": 800,
        "prompt": "以《凌晨三点的机房》为题写一首 16–20 行的现代诗。硬约束：全诗中绝对不能出现“代码”“星辰”“梦想”这三个词（包括其子串）。写完诗后，另起一段用 3 句话坦诚点评自己写得最好的一处意象和最薄弱的一处。",
    },
    {
        "id": "10_en_creative",
        "category": "English Creative Style Transfer",
        "thinking_mode": "chat",
        "max_tokens": 900,
        "prompt": "Write a 250-word monologue in the voice of an exhausted, witty Victorian-era clockmaker in 1889 trying to explain modern GPU Tensor Cores and 4-bit FP4 quantization to a deeply skeptical member of the Royal Society. Keep the period voice authentic and funny.",
    },
    {
        "id": "11_constrained_museum",
        "category": "极端场景创意策划",
        "thinking_mode": "chat",
        "max_tokens": 1400,
        "prompt": "为一座建在南海废弃深海石油钻井平台上的“极端气候艺术博物馆”写一份策划案：必须包含 ① 独特的馆名；② 3 个核心展厅的感官体验设计；③ 一个随真实海洋气象数据实时变化的常设装置；④ 解决台风季人员与展品安全的巧思。",
    },
    {
        "id": "12_long_essay",
        "category": "长程专栏写作（防退化/复读测试）",
        "thinking_mode": "chat",
        "max_tokens": 2200,
        "prompt": "写一篇约 1000–1200 字的深度技术专栏文章：《当算力便宜到像自来水一样，软件工程的哪些“铁律”会彻底失效？》。要求逻辑层层递进，至少举 4 个具体的技术反例，结尾干脆利落，禁止使用“总而言之”“综上所述”“未来可期”等空洞套话。",
    },
]


def file_barrier(sync_dir: Path, tag: str, dp_rank: int, dp_size: int) -> None:
    sync_dir.mkdir(parents=True, exist_ok=True)
    (sync_dir / f"{tag}.r{dp_rank}").write_text("1")
    while not all((sync_dir / f"{tag}.r{r}").exists() for r in range(dp_size)):
        time.sleep(0.02)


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
    m_hash = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", body)
    if m_hash:
        return m_hash[-1].replace(",", "").rstrip("."), "hash"
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", body[-400:])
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


def text_quality_metrics(text: str, token_ids: list[int]) -> dict:
    # Strip thinking section for surface stats if present
    _, has_think, body = text.rpartition("</think>")
    visible = body.strip() if has_think else text.strip()
    chars = [c for c in visible if not c.isspace()]
    n_tok = len(token_ids)
    # Token n-gram distinct & 4-gram repetition ratio
    d1 = len(set(token_ids)) / max(1, n_tok)
    bg = list(zip(token_ids, token_ids[1:]))
    d2 = len(set(bg)) / max(1, len(bg))
    tg = list(zip(token_ids, token_ids[1:], token_ids[2:]))
    d3 = len(set(tg)) / max(1, len(tg))
    fg = list(zip(token_ids, token_ids[1:], token_ids[2:], token_ids[3:]))
    fg_counts = Counter(fg)
    rep4 = sum(c - 1 for c in fg_counts.values() if c > 1) / max(1, len(fg))
    return {
        "n_tokens": n_tok,
        "visible_chars": len(chars),
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "repeat_4gram_ratio": round(rep4, 4),
    }


def main(dp_size: int, dp_rank: int) -> None:
    mode_tag = os.environ.get("EVAL_MODE_TAG", "w4a8")
    out_path = Path(os.environ.get("EVAL_OUT_JSON", f"./logs/side_by_side_{mode_tag}.json"))
    sync_dir = Path(f"/dev/shm/deepinfer_sbs_{mode_tag}")

    setup_common_env(
        model_name=DEFAULT_MODEL_NAME,
        sampler_force_topk=0,
        set_override_experts=True,
        enable_eplb=False,
    )
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "3"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"
    os.environ["DEEPINFER_DECODE_TOKEN_BLACKLIST"] = "0,2,129262..129264"
    os.environ["DEEPINFER_LOGGING_INTERVAL_STEP"] = "0"

    if dp_rank == 0:
        sync_dir.mkdir(parents=True, exist_ok=True)
        for p in sync_dir.iterdir():
            p.unlink(missing_ok=True)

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
    encoder = load_encoder(DEFAULT_MODEL_NAME)

    # -------------------------------------------------------------------------
    # PART 1: WikiText-2 PPL (16,384 tokens) on the ACTUAL fused Mega-MoE kernel
    # -------------------------------------------------------------------------
    wt_text = (DATA_DIR / "wikitext2_test.txt").read_text()
    wt_ids = tokenizer.encode(wt_text)
    chunk_len = 1024
    num_chunks = 16
    wt_chunks = [wt_ids[i * chunk_len : (i + 1) * chunk_len] for i in range(num_chunks)]
    my_wt_idx = list(range(dp_rank, num_chunks, dp_size))
    my_wt_chunks = [wt_chunks[i] for i in my_wt_idx]

    t0 = time.perf_counter()
    sps = [
        SamplingParams(temperature=1.0, max_tokens=1, ignore_eos=True, prompt_logprobs=True, top_logprobs=0, eos_id=eos_id)
        for _ in my_wt_chunks
    ]
    wt_outs = llm.generate(prompts=None, prompt_token_ids=my_wt_chunks, sampling_params=sps, use_tqdm=False)
    wt_dt = time.perf_counter() - t0
    rank_lps = {str(idx): [extract_lp(v) for v in (out[0].prompt_logprobs or [])[1:]] for idx, out in zip(my_wt_idx, wt_outs)}
    (sync_dir / f"wt2_r{dp_rank}.json").write_text(json.dumps(rank_lps))
    file_barrier(sync_dir, "wt2_done", dp_rank, dp_size)

    # -------------------------------------------------------------------------
    # PART 2: Benchmark Sanity on ACTUAL fused Mega-MoE (AIME-30 + GSM8K-40 + GPQA-40)
    # -------------------------------------------------------------------------
    gsm_rows = load_jsonl(DATA_DIR / "gsm8k_200.jsonl")[:40]
    gpqa_rows = load_jsonl(DATA_DIR / "gpqa_diamond.jsonl")[:40]
    aime_rows = load_jsonl(DATA_DIR / "aime_2026.jsonl")[:30]

    bench_tasks = []
    for r in gsm_rows:
        prompt = encoder.encode_messages(
            [{"role": "user", "content": f"Solve the following math problem step by step and put your final numerical answer in \\boxed{{}}.\n\n{r['question']}"}],
            thinking_mode="thinking", reasoning_effort=50,
        )
        bench_tasks.append({"bench": "gsm8k", "task_id": r["task_id"], "answer": r["answer"], "prompt": prompt, "max_tokens": 2048})
    for r in gpqa_rows:
        q = _strip_trailing_instruction(r["question"])
        prompt = encoder.encode_messages(
            [{"role": "user", "content": GPQA_PROMPT.format(question=q)}],
            thinking_mode="thinking", reasoning_effort=50,
        )
        bench_tasks.append({"bench": "gpqa", "task_id": r["task_id"], "answer": r["answer"], "prompt": prompt, "max_tokens": 4096})
    for r in aime_rows:
        prompt = encoder.encode_messages(
            [{"role": "user", "content": AIME_PROMPT.format(question=r["question"].strip())}],
            thinking_mode="thinking", reasoning_effort=50,
        )
        bench_tasks.append({"bench": "aime", "task_id": r["task_id"], "answer": r["answer"], "prompt": prompt, "max_tokens": 8192})

    my_bench_idx = list(range(dp_rank, len(bench_tasks), dp_size))
    my_bench = [bench_tasks[i] for i in my_bench_idx]
    t0 = time.perf_counter()
    b_outs = llm.generate(
        prompts=[t["prompt"] for t in my_bench],
        sampling_params=[SamplingParams(temperature=0.0, max_tokens=t["max_tokens"], seq_seed=42, eos_id=eos_id) for t in my_bench],
        use_tqdm=False,
    )
    bench_dt = time.perf_counter() - t0
    rank_bench_res = []
    for task, out in zip(my_bench, b_outs):
        tok_ids = [x.token_id for x in out]
        text = tokenizer.decode(tok_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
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
        rank_bench_res.append({
            "bench": task["bench"],
            "task_id": task["task_id"],
            "gold": task["answer"],
            "pred": pred,
            "correct": bool(ok),
            "out_tokens": len(out),
            "finish_reason": str(out[-1].finish_reason) if out else "empty",
            "n_draft": n_draft,
            "n_acc": n_acc,
        })
    (sync_dir / f"bench_r{dp_rank}.json").write_text(json.dumps(rank_bench_res))
    file_barrier(sync_dir, "bench_done", dp_rank, dp_size)

    # -------------------------------------------------------------------------
    # PART 3: 12 Divergent / Open-Ended Prompts (Greedy temp=0.0 AND Creative temp=0.8)
    # -------------------------------------------------------------------------
    div_jobs = []
    for regime, temp, top_p in [("greedy", 0.0, 1.0), ("creative_t08", 0.8, 0.95)]:
        for item in DIVERGENT_PROMPTS:
            enc_kwargs = {"thinking_mode": item["thinking_mode"]}
            if item["thinking_mode"] == "thinking":
                enc_kwargs["reasoning_effort"] = item.get("reasoning_effort", 30)
            encoded = encoder.encode_messages([{"role": "user", "content": item["prompt"]}], **enc_kwargs)
            div_jobs.append({
                "regime": regime,
                "temperature": temp,
                "top_p": top_p,
                "id": item["id"],
                "category": item["category"],
                "thinking_mode": item["thinking_mode"],
                "raw_prompt": item["prompt"],
                "encoded_prompt": encoded,
                "max_tokens": item["max_tokens"],
            })

    my_div_idx = list(range(dp_rank, len(div_jobs), dp_size))
    my_div = [div_jobs[i] for i in my_div_idx]
    t0 = time.perf_counter()
    d_outs = llm.generate(
        prompts=[j["encoded_prompt"] for j in my_div],
        sampling_params=[
            SamplingParams(
                temperature=j["temperature"],
                top_p=j["top_p"],
                max_tokens=j["max_tokens"],
                seq_seed=42,
                eos_id=eos_id,
            )
            for j in my_div
        ],
        use_tqdm=False,
    )
    div_dt = time.perf_counter() - t0
    rank_div_res = []
    for job, out in zip(my_div, d_outs):
        tok_ids = [x.token_id for x in out]
        text = tokenizer.decode(tok_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        clean_text = tokenizer.decode(tok_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        n_target = sum(1 for x in out if x.draft_tok > 0)
        n_draft = sum(x.draft_tok for x in out) - n_target
        n_acc = sum(x.accept_tok for x in out) - n_target
        qm = text_quality_metrics(clean_text, tok_ids)
        qm["mtp_acc_rate"] = round(n_acc / max(1, n_draft), 4)
        qm["finish_reason"] = str(out[-1].finish_reason) if out else "empty"
        rank_div_res.append({
            "regime": job["regime"],
            "id": job["id"],
            "category": job["category"],
            "thinking_mode": job["thinking_mode"],
            "raw_prompt": job["raw_prompt"],
            "text_raw": text,
            "text_clean": clean_text,
            "token_ids_head": tok_ids[:64],
            "metrics": qm,
        })
    (sync_dir / f"div_r{dp_rank}.json").write_text(json.dumps(rank_div_res, ensure_ascii=False))
    file_barrier(sync_dir, "div_done", dp_rank, dp_size)

    if dp_rank == 0:
        # Aggregate WikiText-2
        merged_wt = {}
        for r in range(dp_size):
            merged_wt.update(json.loads((sync_dir / f"wt2_r{r}.json").read_text()))
        flat_lps = [lp for i in range(num_chunks) for lp in merged_wt[str(i)] if lp is not None]
        ppl = math.exp(-sum(flat_lps) / len(flat_lps))

        # Aggregate benchmarks
        all_b = []
        for r in range(dp_size):
            all_b.extend(json.loads((sync_dir / f"bench_r{r}.json").read_text()))
        bench_summary = {}
        for bname in ("gsm8k", "gpqa", "aime"):
            rows = [x for x in all_b if x["bench"] == bname]
            n_ok = sum(1 for x in rows if x["correct"])
            n_trunc = sum(1 for x in rows if "length" in x["finish_reason"].lower())
            tot_d = sum(x["n_draft"] for x in rows)
            tot_a = sum(x["n_acc"] for x in rows)
            bench_summary[bname] = {
                "correct": n_ok,
                "total": len(rows),
                "acc_pct": round(100.0 * n_ok / len(rows), 2),
                "truncated": n_trunc,
                "avg_tokens": round(sum(x["out_tokens"] for x in rows) / len(rows), 1),
                "mtp_acc_pct": round(100.0 * tot_a / max(1, tot_d), 2),
            }
        tot_ok = sum(v["correct"] for v in bench_summary.values())
        tot_n = sum(v["total"] for v in bench_summary.values())
        bench_summary["overall"] = {"correct": tot_ok, "total": tot_n, "acc_pct": round(100.0 * tot_ok / tot_n, 2)}

        # Aggregate divergent outputs
        all_d = []
        for r in range(dp_size):
            all_d.extend(json.loads((sync_dir / f"div_r{r}.json").read_text()))
        all_d.sort(key=lambda x: (x["regime"], x["id"]))

        payload = {
            "mode": mode_tag,
            "deepinfer_moe_w4a4": os.environ.get("DEEPINFER_MOE_W4A4", "0"),
            "wikitext2": {
                "n_tokens": len(flat_lps),
                "ppl": round(ppl, 4),
                "lps": flat_lps,
                "elapsed_s": round(wt_dt, 2),
            },
            "benchmarks": bench_summary,
            "benchmark_rows": all_b,
            "bench_elapsed_s": round(bench_dt, 2),
            "divergent_outputs": all_d,
            "div_elapsed_s": round(div_dt, 2),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(
            f"=== DONE mode={mode_tag} | WT2 PPL={ppl:.4f} | "
            f"Bench={tot_ok}/{tot_n} ({100*tot_ok/tot_n:.2f}%) "
            f"[GSM8K {bench_summary['gsm8k']['correct']}/{bench_summary['gsm8k']['total']}, "
            f"GPQA {bench_summary['gpqa']['correct']}/{bench_summary['gpqa']['total']}, "
            f"AIME {bench_summary['aime']['correct']}/{bench_summary['aime']['total']}] | "
            f"Divergent={len(all_d)} outputs in {div_dt:.1f}s ===",
            flush=True,
        )

    file_barrier(sync_dir, "all_done", dp_rank, dp_size)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP_SIZE)
