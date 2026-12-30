from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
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


# =============================================================================
# GATE 1: 128K Long-Context Multi-Needle Retrieval (8K, 32K, 64K, 120K)
# =============================================================================
_FILLER_PARAGRAPHS = [
    "In large-scale distributed inference systems, memory hierarchy bandwidth and inter-node network fabrics jointly determine steady-state throughput. Engineers routinely balance batch sizing, KV cache paging granularity, and tensor parallelism to keep utilization high without violating tail latency targets.",
    "Modern maritime logistics depend on synchronized port scheduling, automated crane telemetry, and continuous weather routing across transoceanic corridors. Small delays at choke points can cascade into multi-week inventory imbalances across downstream manufacturing hubs.",
    "Geophysical surveys of deep ocean ridges reveal hydrothermal vent ecosystems that derive metabolic energy from chemosynthesis rather than sunlight. Mineral precipitates around these chimneys record century-scale shifts in crustal fluid chemistry and tectonic activity.",
    "Historical archives of nineteenth-century horology show how incremental refinements in temperature-compensated balance springs transformed celestial navigation. Reliable marine chronometers reduced longitudinal uncertainty from hundreds of miles to mere fractions of a nautical mile.",
    "Urban hydrology models simulate storm runoff across permeable pavements, retention basins, and aging underground culverts. Accurate calibration requires dense rain-gauge networks paired with radar-derived precipitation estimates during intense convective storms.",
    "Compiler optimization passes transform high-level intermediate representations through loop tiling, register allocation, instruction scheduling, and dead-code elimination. Hardware-specific lowering bridges abstract vector operations to target tensor instructions.",
    "Acoustic monitoring arrays deployed in alpine glaciers track subglacial water pressure pulses and basal slip events throughout the melt season. High-frequency tremors often precede sudden drainage of supraglacial lakes through newly fractured moulins.",
    "Agricultural soil microbiomes cycle nitrogen, phosphorus, and organic carbon through tightly coupled fungal and bacterial networks. Crop rotation and reduced tillage preserve mycorrhizal structure and improve drought resilience over multi-year cycles.",
]


def build_niah_tasks(tokenizer) -> list[dict]:
    rng = random.Random(20261229)
    # Pre-measure average tokens per filler paragraph including paragraph separator
    para_toks = [len(tokenizer.encode(p + "\n\n")) for p in _FILLER_PARAGRAPHS]
    avg_para_tok = sum(para_toks) / len(para_toks)

    tasks = []
    target_lengths = [8192, 32768, 65536, 120000]
    trials_per_len = 4
    depths = [0.15, 0.50, 0.85]
    code_prefixes = ["ALPHA", "ORBIT", "DELTA", "SIGMA", "NEXUS", "POLAR", "VORTEX", "QUARTZ"]

    for ctx_len in target_lengths:
        n_paras = max(20, int((ctx_len - 400) / avg_para_tok))
        for trial in range(trials_per_len):
            paras = [_FILLER_PARAGRAPHS[(trial * 7 + i * 3 + rng.randint(0, 2)) % len(_FILLER_PARAGRAPHS)] for i in range(n_paras)]
            needles = []
            for d_idx, depth in enumerate(depths):
                tag = f"{code_prefixes[(trial * 3 + d_idx) % len(code_prefixes)]}-{ctx_len // 1000}K-{trial}"
                val = f"{rng.randint(1000000, 9999999)}"
                needle_sent = f"[ARCHIVE RECORD] The verified authorization code for station {tag} is {val}. Record this exact 7-digit number."
                pos = min(len(paras) - 1, max(1, int(len(paras) * depth)))
                paras.insert(pos, needle_sent)
                needles.append((tag, val, depth))
            doc = "\n\n".join(paras)
            # Ask for all 3 needles in strict JSON to test multi-needle recall across beginning/middle/end
            q_tags = ", ".join(t for t, _, _ in needles)
            prompt = (
                "Read the archival document carefully and extract the exact 7-digit authorization codes for the following stations: "
                f"{q_tags}.\n"
                "Output ONLY a valid JSON object mapping each station name to its 7-digit string code. Do not add explanation.\n\n"
                f"--- DOCUMENT START ---\n{doc}\n--- DOCUMENT END ---\n\n"
                f"Return JSON for stations ({q_tags}):"
            )
            tasks.append({
                "id": f"niah_{ctx_len // 1000}k_t{trial}",
                "ctx_len": ctx_len,
                "needles": {t: v for t, v, _ in needles},
                "prompt": prompt,
                "max_tokens": 256,
            })
    return tasks


def score_niah(text: str, needles: dict[str, str]) -> dict:
    hits = 0
    for tag, val in needles.items():
        if val in text:
            hits += 1
    # Also check strict JSON parse
    cleaned = text.strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    json_ok = False
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and all(str(obj.get(k, "")).strip() == v for k, v in needles.items()):
                json_ok = True
        except Exception:
            pass
    return {"hits": hits, "total": len(needles), "exact_all": hits == len(needles), "json_exact": json_ok}


# =============================================================================
# GATE 2: Strict JSON Schema & Multi-Tool Function Calling (40 tasks)
# =============================================================================
_TOOL_CATALOG = """Available tools:
1. search_flights(origin: str [3-letter IATA], destination: str [3-letter IATA], date: str [YYYY-MM-DD], passengers: int, cabin: enum["economy","business","first"])
2. query_metrics(service: str, metric: enum["latency_p99","error_rate","qps","gpu_util"], start_time: str [ISO8601], end_time: str [ISO8601], aggregation: enum["avg","max","p95"])
3. create_incident(title: str, severity: enum["P0","P1","P2","P3"], affected_services: list[str], notify_oncall: bool)
4. transfer_funds(from_account: str, to_account: str, amount: float, currency: enum["USD","EUR","CNY","JPY"], memo: str)
5. run_sql_export(database: str, table: str, columns: list[str], limit: int, format: enum["csv","parquet","json"])"""


def build_tool_tasks() -> list[dict]:
    cases = [
        # Single-tool strict extraction (16 cases)
        ("Book two business-class seats from Shanghai Pudong (PVG) to Tokyo Haneda (HND) departing 2027-03-18.",
         [{"name": "search_flights", "args": {"origin": "PVG", "destination": "HND", "date": "2027-03-18", "passengers": 2, "cabin": "business"}}]),
        ("Check the max latency_p99 for service 'checkout-api' between 2026-12-29T01:00:00Z and 2026-12-29T02:30:00Z.",
         [{"name": "query_metrics", "args": {"service": "checkout-api", "metric": "latency_p99", "start_time": "2026-12-29T01:00:00Z", "end_time": "2026-12-29T02:30:00Z", "aggregation": "max"}}]),
        ("Open a P0 incident titled 'RoCE packet drops on b300-cluster' affecting services ['prefill-pool', 'kv-router'] and page oncall.",
         [{"name": "create_incident", "args": {"title": "RoCE packet drops on b300-cluster", "severity": "P0", "affected_services": ["prefill-pool", "kv-router"], "notify_oncall": True}}]),
        ("Wire 14500.50 EUR from account ACCT-9012 to ACCT-4481 with memo 'Q4 GPU Colocation'.",
         [{"name": "transfer_funds", "args": {"from_account": "ACCT-9012", "to_account": "ACCT-4481", "amount": 14500.5, "currency": "EUR", "memo": "Q4 GPU Colocation"}}]),
        ("Export top 5000 rows of columns ['req_id', 'ttft_ms', 'tpot_ms'] from database 'telemetry' table 'infer_logs' as parquet.",
         [{"name": "run_sql_export", "args": {"database": "telemetry", "table": "infer_logs", "columns": ["req_id", "ttft_ms", "tpot_ms"], "limit": 5000, "format": "parquet"}}]),
        ("Find 1 first-class flight from SFO to LHR on 2027-07-04.",
         [{"name": "search_flights", "args": {"origin": "SFO", "destination": "LHR", "date": "2027-07-04", "passengers": 1, "cabin": "first"}}]),
        ("Get average gpu_util for 'moe-worker-eu' from 2026-12-28T00:00:00Z to 2026-12-28T12:00:00Z.",
         [{"name": "query_metrics", "args": {"service": "moe-worker-eu", "metric": "gpu_util", "start_time": "2026-12-28T00:00:00Z", "end_time": "2026-12-28T12:00:00Z", "aggregation": "avg"}}]),
        ("Log a low-priority P3 incident titled 'Disk watermark 82% on archive-04' affecting ['log-sink'] without paging oncall.",
         [{"name": "create_incident", "args": {"title": "Disk watermark 82% on archive-04", "severity": "P3", "affected_services": ["log-sink"], "notify_oncall": False}}]),
        ("Send 88000 CNY from CORP-SH-01 to VENDOR-BJ-09, memo 'Server racks deposit'.",
         [{"name": "transfer_funds", "args": {"from_account": "CORP-SH-01", "to_account": "VENDOR-BJ-09", "amount": 88000.0, "currency": "CNY", "memo": "Server racks deposit"}}]),
        ("Dump 250 rows of ['user_id', 'plan'] from 'billing' table 'subscriptions' in csv format.",
         [{"name": "run_sql_export", "args": {"database": "billing", "table": "subscriptions", "columns": ["user_id", "plan"], "limit": 250, "format": "csv"}}]),
        ("Search 4 economy tickets from PEK to SIN on 2027-01-22.",
         [{"name": "search_flights", "args": {"origin": "PEK", "destination": "SIN", "date": "2027-01-22", "passengers": 4, "cabin": "economy"}}]),
        ("Query p95 error_rate of 'auth-gateway' from 2026-12-29T08:00:00Z to 2026-12-29T09:00:00Z.",
         [{"name": "query_metrics", "args": {"service": "auth-gateway", "metric": "error_rate", "start_time": "2026-12-29T08:00:00Z", "end_time": "2026-12-29T09:00:00Z", "aggregation": "p95"}}]),
        ("Create P1 incident 'KV cache OOM spike' for ['decode-pool-us', 'scheduler'] and notify oncall.",
         [{"name": "create_incident", "args": {"title": "KV cache OOM spike", "severity": "P1", "affected_services": ["decode-pool-us", "scheduler"], "notify_oncall": True}}]),
        ("Transfer 250000 JPY from JP-OPS-2 to JP-DC-7 with memo 'Power PDU replacement'.",
         [{"name": "transfer_funds", "args": {"from_account": "JP-OPS-2", "to_account": "JP-DC-7", "amount": 250000.0, "currency": "JPY", "memo": "Power PDU replacement"}}]),
        ("Export 100 rows of ['trace_id', 'status', 'region'] from 'prod_obs' table 'alerts' as json.",
         [{"name": "run_sql_export", "args": {"database": "prod_obs", "table": "alerts", "columns": ["trace_id", "status", "region"], "limit": 100, "format": "json"}}]),
        ("Check avg qps for 'embedding-svc' from 2026-12-29T10:00:00Z to 2026-12-29T11:00:00Z.",
         [{"name": "query_metrics", "args": {"service": "embedding-svc", "metric": "qps", "start_time": "2026-12-29T10:00:00Z", "end_time": "2026-12-29T11:00:00Z", "aggregation": "avg"}}]),
        # Multi-tool chained calls (12 cases)
        ("First query max error_rate for 'router-v4' from 2026-12-29T03:00:00Z to 2026-12-29T04:00:00Z, then open a P1 incident titled 'Router v4 5xx surge' affecting ['router-v4'] and page oncall.",
         [{"name": "query_metrics", "args": {"service": "router-v4", "metric": "error_rate", "start_time": "2026-12-29T03:00:00Z", "end_time": "2026-12-29T04:00:00Z", "aggregation": "max"}},
          {"name": "create_incident", "args": {"title": "Router v4 5xx surge", "severity": "P1", "affected_services": ["router-v4"], "notify_oncall": True}}]),
        ("Search 2 economy flights from LAX to NRT on 2027-05-01 and 2 economy return flights from NRT to LAX on 2027-05-10.",
         [{"name": "search_flights", "args": {"origin": "LAX", "destination": "NRT", "date": "2027-05-01", "passengers": 2, "cabin": "economy"}},
          {"name": "search_flights", "args": {"origin": "NRT", "destination": "LAX", "date": "2027-05-10", "passengers": 2, "cabin": "economy"}}]),
        ("Transfer 1200.00 USD from OPS-1 to CLOUD-A (memo 'May compute') and export 1000 rows of ['tx_id', 'amount'] from 'finance' table 'ledger' as csv.",
         [{"name": "transfer_funds", "args": {"from_account": "OPS-1", "to_account": "CLOUD-A", "amount": 1200.0, "currency": "USD", "memo": "May compute"}},
          {"name": "run_sql_export", "args": {"database": "finance", "table": "ledger", "columns": ["tx_id", "amount"], "limit": 1000, "format": "csv"}}]),
        ("Check p95 latency_p99 for 'prefill-01' and avg gpu_util for 'prefill-01' both from 2026-12-29T12:00:00Z to 2026-12-29T13:00:00Z.",
         [{"name": "query_metrics", "args": {"service": "prefill-01", "metric": "latency_p99", "start_time": "2026-12-29T12:00:00Z", "end_time": "2026-12-29T13:00:00Z", "aggregation": "p95"}},
          {"name": "query_metrics", "args": {"service": "prefill-01", "metric": "gpu_util", "start_time": "2026-12-29T12:00:00Z", "end_time": "2026-12-29T13:00:00Z", "aggregation": "avg"}}]),
        ("Create P2 incident 'Slow Engram RDMA' on ['engram-host', 'decode-02'] without paging oncall, and export 500 rows of ['ts', 'rdma_us'] from 'perf' table 'rdma_stats' as parquet.",
         [{"name": "create_incident", "args": {"title": "Slow Engram RDMA", "severity": "P2", "affected_services": ["engram-host", "decode-02"], "notify_oncall": False}},
          {"name": "run_sql_export", "args": {"database": "perf", "table": "rdma_stats", "columns": ["ts", "rdma_us"], "limit": 500, "format": "parquet"}}]),
        ("Wire 5000 USD from TREASURY to LAB-US (memo 'Test batch 1') and 3500 EUR from TREASURY to LAB-EU (memo 'Test batch 2').",
         [{"name": "transfer_funds", "args": {"from_account": "TREASURY", "to_account": "LAB-US", "amount": 5000.0, "currency": "USD", "memo": "Test batch 1"}},
          {"name": "transfer_funds", "args": {"from_account": "TREASURY", "to_account": "LAB-EU", "amount": 3500.0, "currency": "EUR", "memo": "Test batch 2"}}]),
        # Chinese user requests mapped to exact English tool schemas (12 cases)
        ("帮我查一下 2027-04-12 从北京首都(PEK)飞伦敦希思罗(LHR)的 3 张商务舱机票。",
         [{"name": "search_flights", "args": {"origin": "PEK", "destination": "LHR", "date": "2027-04-12", "passengers": 3, "cabin": "business"}}]),
        ("拉一下服务 'deepinfer-decode' 在 2026-12-29T14:00:00Z 到 2026-12-29T15:00:00Z 的平均(avg) qps 指标。",
         [{"name": "query_metrics", "args": {"service": "deepinfer-decode", "metric": "qps", "start_time": "2026-12-29T14:00:00Z", "end_time": "2026-12-29T15:00:00Z", "aggregation": "avg"}}]),
        ("新建一个 P0 故障单，标题必须是 'NVLink link flap on node-07'，影响服务 ['mega-moe', 'ep-comm']，需要呼叫值班(oncall)。",
         [{"name": "create_incident", "args": {"title": "NVLink link flap on node-07", "severity": "P0", "affected_services": ["mega-moe", "ep-comm"], "notify_oncall": True}}]),
        ("从账户 CN-MAIN-01 向 SUPPLIER-88 转账 62500.75 CNY，备注写 'HBM3e maintenance'。",
         [{"name": "transfer_funds", "args": {"from_account": "CN-MAIN-01", "to_account": "SUPPLIER-88", "amount": 62500.75, "currency": "CNY", "memo": "HBM3e maintenance"}}]),
        ("从数据库 'ml_eval' 的表 'benchmark_runs' 导出前 200 条记录的 ['run_id', 'ppl', 'acc'] 列，格式用 json。",
         [{"name": "run_sql_export", "args": {"database": "ml_eval", "table": "benchmark_runs", "columns": ["run_id", "ppl", "acc"], "limit": 200, "format": "json"}}]),
        ("先查 'prefill-pool' 在 2026-12-29T18:00:00Z 到 2026-12-29T19:00:00Z 的最大(max) gpu_util，再建一个 P2 工单标题 'Prefill saturation'，影响 ['prefill-pool']，不通知值班。",
         [{"name": "query_metrics", "args": {"service": "prefill-pool", "metric": "gpu_util", "start_time": "2026-12-29T18:00:00Z", "end_time": "2026-12-29T19:00:00Z", "aggregation": "max"}},
          {"name": "create_incident", "args": {"title": "Prefill saturation", "severity": "P2", "affected_services": ["prefill-pool"], "notify_oncall": False}}]),
    ]
    tasks = []
    for idx, (user_req, expected) in enumerate(cases):
        prompt = (
            f"{_TOOL_CATALOG}\n\n"
            "Convert the user request into an exact JSON object with a single key \"tool_calls\" whose value is a JSON list of objects, "
            "each having keys \"name\" (string) and \"args\" (object with exact parameter names and JSON types matching the tool definition). "
            "Output ONLY raw valid JSON with NO markdown code fences and NO extra text.\n\n"
            f"User request: {user_req}"
        )
        tasks.append({"id": f"tool_{idx:02d}", "expected": expected, "prompt": prompt, "max_tokens": 512})
    return tasks


def score_tool(text: str, expected: list[dict]) -> dict:
    raw = text.strip()
    strict_raw_json = False
    parsed = None
    try:
        parsed = json.loads(raw)
        strict_raw_json = True
    except Exception:
        # Fallback check if wrapped in ```json ... ```
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                pass
    if not isinstance(parsed, dict) or not isinstance(parsed.get("tool_calls"), list):
        return {"strict_raw_json": False, "valid_json": False, "exact_match": False}
    calls = parsed["tool_calls"]
    if len(calls) != len(expected):
        return {"strict_raw_json": strict_raw_json, "valid_json": True, "exact_match": False}
    ok = True
    for got, exp in zip(calls, expected):
        if not isinstance(got, dict) or got.get("name") != exp["name"] or not isinstance(got.get("args"), dict):
            ok = False
            break
        g_args, e_args = got["args"], exp["args"]
        if set(g_args.keys()) != set(e_args.keys()):
            ok = False
            break
        for k, ev in e_args.items():
            gv = g_args[k]
            if isinstance(ev, bool):
                if type(gv) is not bool or gv != ev:
                    ok = False
                    break
            elif isinstance(ev, float):
                if not isinstance(gv, (int, float)) or type(gv) is bool or abs(float(gv) - ev) > 1e-4:
                    ok = False
                    break
            elif isinstance(ev, int):
                if type(gv) is not int or gv != ev:
                    ok = False
                    break
            else:
                if gv != ev:
                    ok = False
                    break
    return {"strict_raw_json": strict_raw_json, "valid_json": True, "exact_match": ok}


# =============================================================================
# GATE 3: Executable Python Code Generation (24 algorithmic & systems problems)
# =============================================================================
_CODE_PROBLEMS = [
    ("lru_cache", "Implement class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (return -1 if missing), and `put(self, key: int, value: int) -> None` in O(1) time.",
     "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4; c.put(3,30); c.put(5,5); assert c.get(4)==-1 and c.get(3)==30"),
    ("merge_intervals", "Implement `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` returning sorted non-overlapping merged closed intervals.",
     "assert merge_intervals([])==[]; assert merge_intervals([(1,3),(2,6),(8,10),(15,18)])==[(1,6),(8,10),(15,18)]; assert merge_intervals([(5,7),(1,4),(4,5)])==[(1,7)]; assert merge_intervals([(2,3),(2,3)])==[(2,3)]"),
    ("eval_expr", "Implement `eval_expr(s: str) -> int` evaluating an integer arithmetic expression supporting `+`, `-`, `*`, `/` (truncating toward zero), parentheses `(...)`, unary minus, and spaces.",
     "assert eval_expr('3+2*2')==7; assert eval_expr(' 3/2 ')==1; assert eval_expr('-(2 + 3) * (4 - 1)')==-15; assert eval_expr('-7 / 2')==-3; assert eval_expr('((10 - 2) * (3 + 4)) / 7')==8"),
    ("topo_sort", "Implement `topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological ordering of nodes `0..num_nodes-1` (edge `(u,v)` means `u` before `v`), or `[]` if a cycle exists.",
     "assert topo_sort(4,[(1,0),(2,0),(3,1),(3,2)])==[3,1,2,0]; assert topo_sort(3,[(0,1),(1,2),(2,0)])==[]; assert topo_sort(4,[(2,3)])==[0,1,2,3]"),
    ("dijkstra", "Implement `shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` for a directed weighted graph with non-negative weights (`(u,v,w)`), returning list of shortest distances from `src` (`-1` if unreachable).",
     "assert shortest_paths(4,[(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)],0)==[0,3,1,4]; assert shortest_paths(3,[(0,1,5)],0)==[0,5,-1]"),
    ("edit_distance", "Implement `edit_distance(a: str, b: str) -> int` returning Levenshtein distance (insert, delete, substitute each cost 1).",
     "assert edit_distance('horse','ros')==3; assert edit_distance('intention','execution')==5; assert edit_distance('','abc')==3; assert edit_distance('same','same')==0"),
    ("longest_increasing_subseq", "Implement `lis_length(nums: list[int]) -> int` returning length of the longest strictly increasing subsequence in O(n log n).",
     "assert lis_length([])==0; assert lis_length([10,9,2,5,3,7,101,18])==4; assert lis_length([7,7,7])==1; assert lis_length(list(range(2000)))==2000"),
    ("regex_match", "Implement `is_match(s: str, p: str) -> bool` supporting `.` (any single char) and `*` (zero or more of preceding element) matching the entire string `s`.",
     "assert not is_match('aa','a'); assert is_match('aa','a*'); assert is_match('ab','.*'); assert is_match('aab','c*a*b'); assert not is_match('mississippi','mis*is*p*.')"),
    ("sliding_window_max", "Implement `max_sliding_window(nums: list[int], k: int) -> list[int]` in O(n) time.",
     "assert max_sliding_window([1,3,-1,-3,5,3,6,7],3)==[3,3,5,5,6,7]; assert max_sliding_window([1],1)==[1]; assert max_sliding_window([9,8,7,6],2)==[9,8,7]"),
    ("trie_autocomplete", "Implement class `Trie` with `insert(self, word: str)`, `search(self, word: str) -> bool`, and `words_with_prefix(self, prefix: str) -> list[str]` returning sorted matching words.",
     "t=Trie(); [t.insert(w) for w in ['app','apple','apply','bat','ball']]; assert t.search('app') and not t.search('ap'); assert t.words_with_prefix('app')==['app','apple','apply']; assert t.words_with_prefix('z')==[]"),
    ("median_two_sorted", "Implement `find_median(a: list[int], b: list[int]) -> float` returning the median of two sorted arrays in O(log(min(m,n))).",
     "assert find_median([1,3],[2])==2.0; assert find_median([1,2],[3,4])==2.5; assert find_median([],[1])==1.0; assert find_median([1,5,9],[2,3,4,6,7,8])==5.0"),
    ("token_bucket", "Implement class `TokenBucket(capacity: float, refill_rate: float)` (starts full at `t=0.0`) with `allow(self, now: float, tokens: float = 1.0) -> bool` that refills `(now - last_t) * refill_rate` capped at `capacity` and consumes `tokens` iff available.",
     "b=TokenBucket(5.0, 2.0); assert b.allow(0.0,3.0) and b.allow(0.0,2.0) and not b.allow(0.0,1.0); assert not b.allow(0.4,1.0); assert b.allow(0.5,1.0); assert b.allow(10.0,5.0) and not b.allow(10.0,0.1)"),
    ("json_path", "Implement `json_get(obj, path: str, default=None)` supporting dot keys and integer bracket indices like `'users[1].scores[0]'`, returning `default` if any step is missing or out of bounds.",
     "d={'users':[{'name':'a','scores':[10,20]},{'name':'b','scores':[30]}]}; assert json_get(d,'users[1].scores[0]')==30; assert json_get(d,'users[0].name')=='a'; assert json_get(d,'users[2].name','NA')=='NA'; assert json_get(d,'users[1].scores[5]') is None"),
    ("k_way_merge", "Implement `merge_k_sorted(lists: list[list[int]]) -> list[int]` merging k sorted lists in O(N log k) time.",
     "assert merge_k_sorted([[1,4,5],[1,3,4],[2,6]])==[1,1,2,3,4,4,5,6]; assert merge_k_sorted([[],[1],[]])==[1]; assert merge_k_sorted([])==[]"),
    ("min_window_substr", "Implement `min_window(s: str, t: str) -> str` returning the minimum substring of `s` containing every char of `t` with multiplicity (or `''` if impossible).",
     "assert min_window('ADOBECODEBANC','ABC')=='BANC'; assert min_window('a','a')=='a'; assert min_window('a','aa')==''; assert min_window('ab','b')=='b'"),
    ("union_find_components", "Implement `count_components(n: int, edges: list[tuple[int, int]]) -> int` counting connected components in an undirected graph on `0..n-1`.",
     "assert count_components(5,[(0,1),(1,2),(3,4)])==2; assert count_components(5,[(0,1),(1,2),(2,3),(3,4)])==1; assert count_components(4,[])==4"),
    ("rle_codec", "Implement `rle_encode(s: str) -> str` and `rle_decode(s: str) -> str` where runs of letters (a-zA-Z) are encoded as `<count><char>` (e.g. `'aaabbc'` -> `'3a2b1c'`).",
     "assert rle_encode('aaabbc')=='3a2b1c'; assert rle_decode('3a2b1c')=='aaabbc'; assert rle_decode(rle_encode('a'*12+'b'+'c'*3))=='a'*12+'b'+'c'*3; assert rle_encode('')=='' and rle_decode('')==''"),
    ("word_break", "Implement `word_break(s: str, word_dict: list[str]) -> bool` returning True iff `s` can be segmented into space-separated dictionary words.",
     "assert word_break('leetcode',['leet','code']); assert word_break('applepenapple',['apple','pen']); assert not word_break('catsandog',['cats','dog','sand','and','cat'])"),
    ("matrix_rotate", "Implement `rotate_90_cw(mat: list[list[int]]) -> list[list[int]]` returning a new N×N matrix rotated 90 degrees clockwise.",
     "assert rotate_90_cw([[1,2,3],[4,5,6],[7,8,9]])==[[7,4,1],[8,5,2],[9,6,3]]; assert rotate_90_cw([[1]])==[[1]]"),
    ("roman_convert", "Implement `int_to_roman(n: int) -> str` and `roman_to_int(s: str) -> int` for `1 <= n <= 3999`.",
     "for x in [1,4,9,42,58,99,444,999,1994,2026,3999]: assert roman_to_int(int_to_roman(x))==x; assert int_to_roman(1994)=='MCMXCIV'"),
    ("coin_change", "Implement `min_coins(coins: list[int], amount: int) -> int` returning fewest coins to make `amount`, or `-1` if impossible.",
     "assert min_coins([1,2,5],11)==3; assert min_coins([2],3)==-1; assert min_coins([1],0)==0; assert min_coins([1,3,4],6)==2"),
    ("flatten_dict", "Implement `flatten_dict(d: dict, sep: str = '.') -> dict` recursively flattening nested dicts (preserve non-dict values including empty dicts as `{}`).",
     "assert flatten_dict({'a':1,'b':{'c':2,'d':{'e':3}}})=={'a':1,'b.c':2,'b.d.e':3}; assert flatten_dict({'a':{}})=={'a':{}}"),
    ("valid_sudoku", "Implement `is_valid_sudoku(board: list[list[str]]) -> bool` validating a 9×9 Sudoku board (digits `'1'-'9'` or `'.'`).",
     "b=[['5','3','.','.','7','.','.','.','.'],['6','.','.','1','9','5','.','.','.'],['.','9','8','.','.','.','.','6','.'],['8','.','.','.','6','.','.','.','3'],['4','.','.','8','.','3','.','.','1'],['7','.','.','.','2','.','.','.','6'],['.','6','.','.','.','.','2','8','.'],['.','.','.','4','1','9','.','.','5'],['.','.','.','.','8','.','.','7','9']]; assert is_valid_sudoku(b); b[0][0]='8'; assert not is_valid_sudoku(b)"),
    ("kv_store_snap", "Implement `SnapshotStore` with `set(k, v)`, `snapshot() -> int` (returns 0-indexed snap_id), and `get(k, snap_id)` returning value at `snap_id` (or `None` if unset) using binary search per key.",
     "s=SnapshotStore(); s.set('x',1); id0=s.snapshot(); s.set('x',2); s.set('y',9); id1=s.snapshot(); s.set('x',3); assert s.get('x',id0)==1 and s.get('y',id0) is None and s.get('x',id1)==2 and s.get('y',id1)==9"),
]


def extract_python_code(text: str) -> str:
    _, has_think, body = text.rpartition("</think>")
    src = body if has_think else text
    m = re.findall(r"```(?:python)?\s*\n([\s\S]*?)```", src)
    if m:
        return m[-1].strip()
    return src.strip()


def run_code_test(code: str, test_expr: str) -> tuple[bool, str]:
    full = f"{code}\n\n{test_expr}\nprint('PASS_OK')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        fname = tf.name
    try:
        proc = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=3.0)
        if proc.returncode == 0 and "PASS_OK" in proc.stdout:
            return True, "pass"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1][:120] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(fname).unlink(missing_ok=True)


# =============================================================================
# GATE 4: High-Temperature (T=0.8) Multi-Turn / Roleplay EOS Stability (48 runs)
# =============================================================================
_EOS_PROMPTS = [
    ("eos_01_noodle_shop", 150, "你是一位在深夜老面馆工作了 20 年的老板，说话克制、带一点烟火气、绝不说教也不用鸡汤。一位刚被裁员的 35 岁工程师凌晨一点点了一碗阳春面，低声说：“我好像把最好的十年都写进了一个没人记得的系统里。”写出你们 4–5 轮自然真实的对话。"),
    ("eos_02_taxi_rain", 150, "暴雨夜的出租车上，司机是个干了 18 年的老江湖，乘客是刚结束项目答辩却落选的年轻建筑师。写一段 5 轮克制、有画面感的车内对话，不要鸡汤。"),
    ("eos_03_bookshop", 150, "一家即将结业的老旧二手书店里，店主和一位找了十年绝版书的熟客做最后一次聊天。写 5 轮真实克制的对话，带一点物件细节。"),
    ("eos_04_hospital_corridor", 150, "凌晨两点医院住院部走廊的长椅上，两位素不相识的家属各自守着家人，聊了 4–5 轮关于时间与等待的简短对话。克制、真实、不煽情。"),
    ("eos_05_watchmaker", 150, "一位修表匠和带着祖父停走怀表来的年轻人之间的 5 轮对话，修表匠边拆机芯边说话，语气冷峻但温柔。"),
    ("eos_06_code_review", 180, "写一段真实而克制的 5 轮技术 Code Review 对话：资深架构师向一名自信的初级工程师指出一段高并发代码里的隐蔽竞态条件，既不居高临下也不含糊。"),
    ("eos_07_train_sleeper", 150, "绿皮火车硬卧车厢熄灯前，下铺的中年地质队员和上铺刚辞职去西北的毕业生聊了 5 轮对话，节奏缓慢、有生活质感。"),
    ("eos_08_barber", 150, "老城区理发店里，老师傅和一位回乡奔丧后准备返城的程序员聊了 4–5 轮家常，克制、留白但不中断。"),
    ("eos_09_en_diner", 150, "Write a restrained, realistic 5-turn dialogue at a 2 AM diner between a weary night-shift waitress and a burned-out distributed systems engineer who just survived a 14-hour outage. No cliches."),
    ("eos_10_en_lighthouse", 150, "Write a quiet 5-turn conversation between an outgoing lighthouse keeper and the young technician arriving to automate the station in 1994. Keep it grounded and complete."),
    ("eos_11_scifi_brief", 220, "写一篇 450 字左右的科幻微小说：月球背面一座即将断电的中继站里，值守 AI 与最后一名人类通信员的告别。要求细节扎实、结尾克制完整。"),
    ("eos_12_essay_brief", 260, "写一段 500 字左右的技术随笔，探讨为什么“简单但可观测的系统”往往比“理论上最优的复杂系统”活得更久，举 2 个具体例子。"),
]


def rep4_and_d2(tok_ids: list[int]) -> tuple[float, float]:
    n = len(tok_ids)
    bg = list(zip(tok_ids, tok_ids[1:]))
    d2 = len(set(bg)) / max(1, len(bg))
    fg = list(zip(tok_ids, tok_ids[1:], tok_ids[2:], tok_ids[3:]))
    fc = Counter(fg)
    rep4 = sum(c - 1 for c in fc.values() if c > 1) / max(1, len(fg))
    return round(d2, 4), round(rep4, 4)


def main(dp_size: int, dp_rank: int) -> None:
    mode_tag = os.environ.get("EVAL_MODE_TAG", "w4a8")
    out_path = Path(os.environ.get("EVAL_OUT_JSON", f"./logs/p2_gates_{mode_tag}.json"))
    sync_dir = Path(f"/dev/shm/deepinfer_p2_{mode_tag}")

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
        max_model_len=131072,
        max_num_seqs=64,
        gpu_memory_utilization=0.90,
        lookahead_tokens=1,
    )

    from deepinfer.sampling_params import SamplingParams
    from common.encoder import load_encoder

    tokenizer = llm.llm_engine.tokenizer
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    encoder = load_encoder(DEFAULT_MODEL_NAME)

    # ---- GATE 1: 128K Multi-Needle Retrieval ----
    niah_tasks = build_niah_tasks(tokenizer)
    my_niah = [niah_tasks[i] for i in range(dp_rank, len(niah_tasks), dp_size)]
    t0 = time.perf_counter()
    niah_prompts = [encoder.encode_messages([{"role": "user", "content": t["prompt"]}], thinking_mode="chat") for t in my_niah]
    niah_outs = llm.generate(
        prompts=niah_prompts,
        sampling_params=[SamplingParams(temperature=0.0, max_tokens=t["max_tokens"], seq_seed=42, eos_id=eos_id) for t in my_niah],
        use_tqdm=False,
    )
    niah_dt = time.perf_counter() - t0
    rank_niah = []
    for t, p_enc, out in zip(my_niah, niah_prompts, niah_outs):
        txt = tokenizer.decode([x.token_id for x in out], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        sc = score_niah(txt, t["needles"])
        n_target = sum(1 for x in out if x.draft_tok > 0)
        n_draft = sum(x.draft_tok for x in out) - n_target
        n_acc = sum(x.accept_tok for x in out) - n_target
        rank_niah.append({
            "id": t["id"],
            "ctx_len": t["ctx_len"],
            "prompt_tokens": len(tokenizer.encode(p_enc)) if isinstance(p_enc, str) else len(p_enc),
            **sc,
            "out_tokens": len(out),
            "n_draft": n_draft,
            "n_acc": n_acc,
            "out_preview": txt[:180],
        })
    (sync_dir / f"niah_r{dp_rank}.json").write_text(json.dumps(rank_niah))
    file_barrier(sync_dir, "niah_done", dp_rank, dp_size)

    # ---- GATE 2: Strict JSON & Tool Calling ----
    tool_tasks = build_tool_tasks()
    my_tool = [tool_tasks[i] for i in range(dp_rank, len(tool_tasks), dp_size)]
    t0 = time.perf_counter()
    tool_prompts = [encoder.encode_messages([{"role": "user", "content": t["prompt"]}], thinking_mode="chat") for t in my_tool]
    tool_outs = llm.generate(
        prompts=tool_prompts,
        sampling_params=[SamplingParams(temperature=0.0, max_tokens=t["max_tokens"], seq_seed=42, eos_id=eos_id) for t in my_tool],
        use_tqdm=False,
    )
    tool_dt = time.perf_counter() - t0
    rank_tool = []
    for t, out in zip(my_tool, tool_outs):
        txt = tokenizer.decode([x.token_id for x in out], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        sc = score_tool(txt, t["expected"])
        rank_tool.append({"id": t["id"], **sc, "out_tokens": len(out), "out_preview": txt[:200] if not sc["exact_match"] else ""})
    (sync_dir / f"tool_r{dp_rank}.json").write_text(json.dumps(rank_tool))
    file_barrier(sync_dir, "tool_done", dp_rank, dp_size)

    # ---- GATE 3: Executable Python Code Generation ----
    my_code = [_CODE_PROBLEMS[i] for i in range(dp_rank, len(_CODE_PROBLEMS), dp_size)]
    t0 = time.perf_counter()
    code_prompts = [
        encoder.encode_messages(
            [{"role": "user", "content": f"Write clean, self-contained Python 3 code solving the following task. Output ONLY a single ```python ... ``` code block with no extra prose.\n\n{desc}"}],
            thinking_mode="chat",
        )
        for _, desc, _ in my_code
    ]
    code_outs = llm.generate(
        prompts=code_prompts,
        sampling_params=[SamplingParams(temperature=0.0, max_tokens=1024, seq_seed=42, eos_id=eos_id) for _ in my_code],
        use_tqdm=False,
    )
    code_dt = time.perf_counter() - t0
    rank_code = []
    for (cid, _, test_expr), out in zip(my_code, code_outs):
        txt = tokenizer.decode([x.token_id for x in out], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        code = extract_python_code(txt)
        passed, reason = run_code_test(code, test_expr)
        rank_code.append({"id": cid, "passed": passed, "reason": reason, "out_tokens": len(out)})
    (sync_dir / f"code_r{dp_rank}.json").write_text(json.dumps(rank_code))
    file_barrier(sync_dir, "code_done", dp_rank, dp_size)

    # ---- GATE 4: High-Temp (T=0.8) Multi-Turn EOS Stability (48 runs) ----
    eos_jobs = []
    for pid, min_tok, prompt in _EOS_PROMPTS:
        enc = encoder.encode_messages([{"role": "user", "content": prompt}], thinking_mode="chat")
        for seed in (42, 101, 2026, 7777):
            eos_jobs.append({"id": f"{pid}_s{seed}", "pid": pid, "seed": seed, "min_tok": min_tok, "prompt": enc})
    my_eos = [eos_jobs[i] for i in range(dp_rank, len(eos_jobs), dp_size)]
    t0 = time.perf_counter()
    eos_outs = llm.generate(
        prompts=[j["prompt"] for j in my_eos],
        sampling_params=[SamplingParams(temperature=0.8, top_p=0.95, max_tokens=1024, seq_seed=j["seed"], eos_id=eos_id) for j in my_eos],
        use_tqdm=False,
    )
    eos_dt = time.perf_counter() - t0
    rank_eos = []
    for j, out in zip(my_eos, eos_outs):
        tok_ids = [x.token_id for x in out]
        txt = tokenizer.decode(tok_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        d2, rep4 = rep4_and_d2(tok_ids)
        n_target = sum(1 for x in out if x.draft_tok > 0)
        n_draft = sum(x.draft_tok for x in out) - n_target
        n_acc = sum(x.accept_tok for x in out) - n_target
        premature = len(tok_ids) < j["min_tok"]
        rank_eos.append({
            "id": j["id"],
            "pid": j["pid"],
            "seed": j["seed"],
            "out_tokens": len(tok_ids),
            "min_tok": j["min_tok"],
            "premature_eos": premature,
            "loop_collapse": rep4 > 0.15,
            "d2": d2,
            "rep4": rep4,
            "n_draft": n_draft,
            "n_acc": n_acc,
            "finish_reason": str(out[-1].finish_reason) if out else "empty",
            "preview": txt[:140] if premature else "",
        })
    (sync_dir / f"eos_r{dp_rank}.json").write_text(json.dumps(rank_eos, ensure_ascii=False))
    file_barrier(sync_dir, "eos_done", dp_rank, dp_size)

    if dp_rank == 0:
        all_niah = [x for r in range(dp_size) for x in json.loads((sync_dir / f"niah_r{r}.json").read_text())]
        all_tool = [x for r in range(dp_size) for x in json.loads((sync_dir / f"tool_r{r}.json").read_text())]
        all_code = [x for r in range(dp_size) for x in json.loads((sync_dir / f"code_r{r}.json").read_text())]
        all_eos = [x for r in range(dp_size) for x in json.loads((sync_dir / f"eos_r{r}.json").read_text())]

        niah_by_len = {}
        for L in sorted({x["ctx_len"] for x in all_niah}):
            sub = [x for x in all_niah if x["ctx_len"] == L]
            hits = sum(x["hits"] for x in sub)
            tot = sum(x["total"] for x in sub)
            niah_by_len[f"{L // 1000}K"] = {
                "needle_hits": hits,
                "needle_total": tot,
                "recall_pct": round(100.0 * hits / tot, 2),
                "json_exact": sum(1 for x in sub if x["json_exact"]),
                "docs": len(sub),
            }
        tot_nh = sum(x["hits"] for x in all_niah)
        tot_nt = sum(x["total"] for x in all_niah)

        tool_summary = {
            "total": len(all_tool),
            "strict_raw_json": sum(1 for x in all_tool if x["strict_raw_json"]),
            "valid_json": sum(1 for x in all_tool if x["valid_json"]),
            "exact_match": sum(1 for x in all_tool if x["exact_match"]),
            "exact_pct": round(100.0 * sum(1 for x in all_tool if x["exact_match"]) / len(all_tool), 2),
        }
        code_summary = {
            "total": len(all_code),
            "passed": sum(1 for x in all_code if x["passed"]),
            "pass_pct": round(100.0 * sum(1 for x in all_code if x["passed"]) / len(all_code), 2),
            "failed_ids": [(x["id"], x["reason"]) for x in all_code if not x["passed"]],
        }
        eos_summary = {
            "total": len(all_eos),
            "premature_eos": sum(1 for x in all_eos if x["premature_eos"]),
            "premature_pct": round(100.0 * sum(1 for x in all_eos if x["premature_eos"]) / len(all_eos), 2),
            "loop_collapse": sum(1 for x in all_eos if x["loop_collapse"]),
            "avg_tokens": round(sum(x["out_tokens"] for x in all_eos) / len(all_eos), 1),
            "avg_d2": round(sum(x["d2"] for x in all_eos) / len(all_eos), 4),
            "avg_rep4": round(sum(x["rep4"] for x in all_eos) / len(all_eos), 4),
            "mtp_acc_pct": round(100.0 * sum(x["n_acc"] for x in all_eos) / max(1, sum(x["n_draft"] for x in all_eos)), 2),
            "premature_ids": [(x["id"], x["out_tokens"], x["preview"]) for x in all_eos if x["premature_eos"]],
        }

        payload = {
            "mode": mode_tag,
            "env": {
                "DEEPINFER_MOE_W4A4": os.environ.get("DEEPINFER_MOE_W4A4", "0"),
                "DEEPINFER_MOE_W4A4_MIN_TOKENS": os.environ.get("DEEPINFER_MOE_W4A4_MIN_TOKENS", "0"),
                "DEEPINFER_MOE_W4A4_SKIP_LAYERS": os.environ.get("DEEPINFER_MOE_W4A4_SKIP_LAYERS", ""),
            },
            "gate1_niah": {"overall_hits": tot_nh, "overall_total": tot_nt, "overall_pct": round(100.0 * tot_nh / tot_nt, 2), "by_len": niah_by_len, "elapsed_s": round(niah_dt, 1), "rows": all_niah},
            "gate2_tool": {**tool_summary, "elapsed_s": round(tool_dt, 1), "rows": all_tool},
            "gate3_code": {**code_summary, "elapsed_s": round(code_dt, 1), "rows": all_code},
            "gate4_eos": {**eos_summary, "elapsed_s": round(eos_dt, 1), "rows": all_eos},
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(
            f"=== P2 GATES DONE [{mode_tag}] | "
            f"NIAH(8K-120K)={tot_nh}/{tot_nt} ({100*tot_nh/tot_nt:.1f}%, 120K={niah_by_len.get('120K',{}).get('recall_pct')}%) | "
            f"Tool={tool_summary['exact_match']}/{tool_summary['total']} ({tool_summary['exact_pct']}%) | "
            f"Code={code_summary['passed']}/{code_summary['total']} ({code_summary['pass_pct']}%) | "
            f"EOS_premature={eos_summary['premature_eos']}/{eos_summary['total']} ({eos_summary['premature_pct']}%, loops={eos_summary['loop_collapse']}) ===",
            flush=True,
        )

    file_barrier(sync_dir, "all_done", dp_rank, dp_size)
    llm.close()


if __name__ == "__main__":
    launch_dp(main, DP_SIZE)
