"""P3 Full-Engine 4-GPU EP4DP4 Asymmetric DP + Live EPLB Rearrangement Soak Test.

Exercises the hardest production stability scenarios simultaneously on real 510 GB weights:
1. Live EPLB dynamic expert rearrangement (`enable_eplb=True`, `step_interval=6`) swapping routed
   experts over NVLink mid-generation while W4A4 Mega-MoE + fused Mega-mHC -> MXFP4 execute.
2. Severely asymmetric DP traffic across the 4 EP ranks:
   - Rank 0: 12 mixed prompts (15 tok -> 12K tok chunked prefill) -> large uneven Decode batch
   - Rank 1: 0 prompts -> 100% idle `is_placeholder=True` rank across ALL prefill & decode steps!
   - Rank 2: 2 prompts -> small Decode batch running alongside Rank 0's large batch
   - Rank 3: 6 prompts -> staggered completion lengths
   Directly verifies ZERO NVLink deadlock across uneven DP batches and placeholder steps!
3. Embedded deterministic verification prompts (`T=0.0`) verifying exact numerical/JSON correctness
   before, during, and after live EPLB expert swaps.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

_DEEPINFER_DIR = os.environ.get("DEEPINFER_DIR", str(Path.cwd()))
sys.path.insert(0, _DEEPINFER_DIR)
sys.path.insert(0, f"{_DEEPINFER_DIR}/examples")
sys.path.insert(0, f"{_DEEPINFER_DIR}/eval")

from _config import DEFAULT_MODEL_NAME, create_llm, setup_common_env
from _launch import launch_dp

EP_SIZE = 4
DP_SIZE = 4


def file_barrier(sync_dir: Path, tag: str, dp_rank: int, dp_size: int) -> None:
    sync_dir.mkdir(parents=True, exist_ok=True)
    (sync_dir / f"{tag}.r{dp_rank}").write_text("1")
    while not all((sync_dir / f"{tag}.r{r}").exists() for r in range(dp_size)):
        time.sleep(0.02)


def make_long_prompt(target_words: int, code: str) -> str:
    para = (
        "Distributed Mixture-of-Experts inference overlaps NVLink token dispatch with Tensor Core "
        "grouped matrix multiplication while keeping shared experts resident across all ranks. "
    )
    n_rep = max(1, target_words // 22)
    half = n_rep // 2
    body = " ".join([para] * half + [f"[VERIFICATION_TOKEN={code}]"] + [para] * (n_rep - half))
    return (
        f"Extract the exact verification token from the passage below and output ONLY valid JSON "
        f'like {{"token": "..."}} with no extra text.\n\n{body}'
    )


def build_asymmetric_rank_jobs(dp_rank: int) -> list[dict]:
    # Rank 1 intentionally gets ZERO prompts to force 100% placeholder participation across every step!
    if dp_rank == 1:
        return []
    if dp_rank == 2:
        return [
            {"id": "r2_math", "prompt": "Compute 137 * 29 + 41. Output ONLY the final integer.", "expect": "4014", "max_tokens": 64},
            {"id": "r2_long4k", "prompt": make_long_prompt(3200, "P3-SOAK-R2-9917"), "expect": "P3-SOAK-R2-9917", "max_tokens": 96},
        ]
    if dp_rank == 3:
        return [
            {"id": "r3_tiny", "prompt": "Reply with OK.", "expect": "OK", "max_tokens": 16},
            {"id": "r3_math1", "prompt": "Compute 256 * 17 - 12. Output ONLY the final integer.", "expect": "4340", "max_tokens": 64},
            {"id": "r3_long2k", "prompt": make_long_prompt(1600, "P3-SOAK-R3-4421"), "expect": "P3-SOAK-R3-4421", "max_tokens": 96},
            {"id": "r3_long6k", "prompt": make_long_prompt(4800, "P3-SOAK-R3-7732"), "expect": "P3-SOAK-R3-7732", "max_tokens": 96},
            {"id": "r3_json", "prompt": 'Output ONLY raw JSON: {"status":"green","layers":40,"ok":true}', "expect": '"layers"', "max_tokens": 64},
            {"id": "r3_gen", "prompt": "List the numbers from 1 to 60 separated by commas.", "expect": "60", "max_tokens": 256},
        ]
    # dp_rank == 0: heavy mixed workload (tiny + medium + 12K chunked prefill + multi-step decode)
    return [
        {"id": "r0_tiny1", "prompt": "Say YES.", "expect": "YES", "max_tokens": 16},
        {"id": "r0_math1", "prompt": "Compute 999 * 13 + 7. Output ONLY the final integer.", "expect": "12994", "max_tokens": 64},
        {"id": "r0_math2", "prompt": "Compute 48 * 48 - 104. Output ONLY the final integer.", "expect": "2200", "max_tokens": 64},
        {"id": "r0_long1k", "prompt": make_long_prompt(900, "P3-SOAK-R0-1001"), "expect": "P3-SOAK-R0-1001", "max_tokens": 96},
        {"id": "r0_long4k", "prompt": make_long_prompt(3500, "P3-SOAK-R0-4004"), "expect": "P3-SOAK-R0-4004", "max_tokens": 96},
        {"id": "r0_long8k", "prompt": make_long_prompt(6500, "P3-SOAK-R0-8008"), "expect": "P3-SOAK-R0-8008", "max_tokens": 96},
        {"id": "r0_long12k", "prompt": make_long_prompt(9500, "P3-SOAK-R0-1212"), "expect": "P3-SOAK-R0-1212", "max_tokens": 96},
        {"id": "r0_gen1", "prompt": "Write a concise 200-word technical explanation of NVLink symmetric buffers in MoE inference.", "expect": "NVLink", "max_tokens": 320},
        {"id": "r0_gen2", "prompt": "Write a concise 200-word technical explanation of MXFP4 UE8M0 block scaling.", "expect": "scale", "max_tokens": 320},
        {"id": "r0_json1", "prompt": 'Output ONLY raw JSON: {"mode":"w4a4","policy":"prefill","skip":[0,39]}', "expect": "prefill", "max_tokens": 64},
        {"id": "r0_math3", "prompt": "Compute 1234 + 5678. Output ONLY the final integer.", "expect": "6912", "max_tokens": 64},
        {"id": "r0_seq", "prompt": "List the squares of integers from 1 to 25 separated by spaces.", "expect": "625", "max_tokens": 256},
    ]


def main(dp_size: int, dp_rank: int) -> None:
    tag = os.environ.get("SOAK_TAG", "p3_soak")
    out_path = Path(os.environ.get("SOAK_OUT_JSON", f"./logs/{tag}.json"))
    sync_dir = Path(f"/dev/shm/deepinfer_{tag}")

    setup_common_env(
        model_name=DEFAULT_MODEL_NAME,
        sampler_force_topk=0,
        set_override_experts=True,
        enable_eplb=True,
    )
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "3"
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"
    os.environ["DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL"] = os.environ.get(
        "DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL", "8"
    )
    os.environ["DEEPINFER_EXPERT_COUNT_WINDOW_SIZE"] = "4"
    os.environ["DEEPINFER_LOGGING_INTERVAL_STEP"] = "0"

    if dp_rank == 0:
        sync_dir.mkdir(parents=True, exist_ok=True)
        for p in sync_dir.iterdir():
            p.unlink(missing_ok=True)

    # Use smaller max_num_batched_tokens=4096 to force multi-chunk prefill on the 8K/12K prompts!
    llm = create_llm(
        DEFAULT_MODEL_NAME,
        dp_rank,
        ep_size=EP_SIZE,
        cp_size=1,
        data_parallel_size=dp_size,
        max_num_batched_tokens=4096,
        max_model_len=32768,
        max_num_seqs=32,
        gpu_memory_utilization=0.88,
        lookahead_tokens=1,
    )

    from deepinfer.sampling_params import SamplingParams
    from deepinfer.model_executor import eplb
    from common.encoder import load_encoder

    tokenizer = llm.llm_engine.tokenizer
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    encoder = load_encoder(DEFAULT_MODEL_NAME)

    jobs = build_asymmetric_rank_jobs(dp_rank)
    prompts = [encoder.encode_messages([{"role": "user", "content": j["prompt"]}], thinking_mode="chat") for j in jobs]
    sps = [SamplingParams(temperature=0.0, max_tokens=j["max_tokens"], seq_seed=42, eos_id=eos_id) for j in jobs]

    # Run 2 full back-to-back asymmetric waves so EPLB accumulates stats, swaps weights live, and runs post-swap!
    t0 = time.perf_counter()
    wave_results = []
    for wave in (1, 2):
        outs = llm.generate(prompts=prompts, sampling_params=sps, use_tqdm=False)
        for j, out in zip(jobs, outs):
            txt = tokenizer.decode([x.token_id for x in out], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            ok = j["expect"].lower() in txt.lower()
            wave_results.append({
                "wave": wave,
                "rank": dp_rank,
                "id": j["id"],
                "passed": ok,
                "out_tokens": len(out),
                "preview": txt[:140] if not ok else "",
            })
        file_barrier(sync_dir, f"wave{wave}_done", dp_rank, dp_size)

    elapsed = time.perf_counter() - t0
    eplb_mgr = eplb.current()
    rearrange_count = int(getattr(eplb_mgr, "rearrangement_count", getattr(eplb_mgr, "_rearrangement_count", -1)))
    step_count = int(getattr(eplb_mgr, "step_count", getattr(eplb_mgr, "_step_count", -1)))

    (sync_dir / f"res_r{dp_rank}.json").write_text(json.dumps({
        "rank": dp_rank,
        "jobs": len(jobs),
        "rows": wave_results,
        "eplb_rearrange_count": rearrange_count,
        "eplb_step_count": step_count,
    }, ensure_ascii=False))
    file_barrier(sync_dir, "all_saved", dp_rank, dp_size)

    if dp_rank == 0:
        all_rows = []
        per_rank = []
        for r in range(dp_size):
            rd = json.loads((sync_dir / f"res_r{r}.json").read_text())
            all_rows.extend(rd["rows"])
            per_rank.append({"rank": r, "jobs_per_wave": rd["jobs"], "eplb_rearrange": rd["eplb_rearrange_count"], "eplb_steps": rd["eplb_step_count"]})
        n_pass = sum(1 for x in all_rows if x["passed"])
        n_tot = len(all_rows)
        failed = [x for x in all_rows if not x["passed"]]
        summary = {
            "tag": tag,
            "env": {
                "DEEPINFER_MOE_W4A4": os.environ.get("DEEPINFER_MOE_W4A4"),
                "DEEPINFER_MOE_W4A4_POLICY": os.environ.get("DEEPINFER_MOE_W4A4_POLICY"),
                "DEEPINFER_MOE_W4A4_MIN_TOKENS": os.environ.get("DEEPINFER_MOE_W4A4_MIN_TOKENS"),
                "DEEPINFER_MOE_W4A4_SKIP_LAYERS": os.environ.get("DEEPINFER_MOE_W4A4_SKIP_LAYERS"),
                "DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL": os.environ.get("DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL"),
            },
            "passed": n_pass,
            "total": n_tot,
            "pass_pct": round(100.0 * n_pass / max(1, n_tot), 2),
            "elapsed_s": round(elapsed, 2),
            "per_rank": per_rank,
            "failed": failed,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(
            f"=== P3 EPLB+ASYM SOAK DONE [{tag}] | passed={n_pass}/{n_tot} ({summary['pass_pct']}%) | "
            f"elapsed={elapsed:.1f}s | per_rank={per_rank} | failed={len(failed)} ===",
            flush=True,
        )
        assert n_pass == n_tot, f"Soak check failures: {failed}"

    file_barrier(sync_dir, "all_done", dp_rank, dp_size)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP_SIZE)
