# A100 Adaptation Notes

This fork adapts AccelOpt's FlashInfer-Bench experiment (`experiments/flb_full_complete_local`) from H100 (paper default) to NVIDIA A100 80GB SXM4.

## Environment

Conda env: `accelopt` (Python 3.11, torch 2.11.0+cu128, triton 3.6.0)

```
conda activate accelopt
export ACCELOPT_BASE_DIR=/home/azrsadmin/multiagent/frameworks/AccelOpt
```

3 vLLM (Qwen3-8B) instances on GPU 0/1/2 ports 8000/8001/8002 (planner/executor/summarizer).
Kernel benchmarking uses GPU 3-7.

## Files modified (tracked diffs)

- **`experiments/flb_full_complete_local/configs/executor_config.json`** — `fib_chat/executor.py` reads `model_config['executor']['url']` AND `model_config['fixer']['url']` (nested), unlike planner/summarizer which read flat `model_config['url']`. Original flat config caused `KeyError: 'executor'`. Restructured to:
  ```json
  { "executor": {"url":..., "model":..., "api_key":...},
    "fixer":    {"url":..., "model":..., "api_key":...} }
  ```
- **`experiments/flb_optimize/profile_baselines.py`** — added `--platform A100/H100` (default H100 = original behavior). A100 uses local paths and GPU 3. Wrapped loop in try/except so one bad kernel doesn't kill the run.
- **`experiments/flb_optimize/definitions/mla_paged/mla_paged_decode_h16_ckv512_kpe64_ps1.json`** — reference returned `{"output":..., "lse":...}` (dict) but flashinfer-bench runner expects tuple. Changed to `return output, lse`.
- **`experiments/flb_full_complete_local/create_folders.py`** — added `--platform A100/H100`, switched template path from `flb/complete_local/` to `fib/complete_local_prompts/` (paper-recommended, has fixer + auto `CUDA_VISIBLE_DEVICES`), added `FIXER_STEPS=3` and `GPU_POOL=[3,4,5,6,7]`, exports `PROMPT_BASE_DIR` to generated scripts.
- **`prompts/fib/{planner,executor,fixer}_prompts/base_prompt.txt`** — A100 versions: prepended hardware spec header (108 SMs / 40MB L2 / 164KB SMEM / 2.04 TB/s HBM2e), removed entire TMA / `tl.make_tensor_descriptor` section, removed `float8_e5m2` from `tl.dot` dtype list. Original H100 versions backed up to `base_prompt_h100.txt` next to each.

## Files added

- **`experiments/flb_optimize/partial_selected_traces_triton_a100.csv`** — A100-friendly subset (8 kernels, fp8 MoE excluded), local paths.
- **`experiments/flb_optimize/traces_a100/`** — fresh A100-measured baseline traces (8 .json files in op_type subdirs).
- **`experiments/flb_optimize/traces_h100/`** — original H100 traces moved here (was `traces/`).
- **`experiments/flb_full_complete_local/profile_results_h100.csv`** — original CSV with paths fixed (`/home/ubuntu/AccelOpt` → local) and trace_path → `traces_h100/`.
- **`experiments/flb_full_complete_local/profile_results_a100_full.csv`** — 8-kernel A100 CSV (everything except moe_fp8).
- **`experiments/flb_full_complete_local/profile_results_a100.csv`** — 5-kernel selection actually used for runs (one per A100 GPU 3-7), covers gemm / gqa_paged_decode / gqa_ragged / mla_paged_decode / rmsnorm.

## Why these changes

| Change | Reason |
|---|---|
| Skip `moe_fp8` kernel | A100 has no FP8 tensor cores (sm_89+); fallback path uninteresting to optimize. |
| Re-profile baselines on A100 | Original `traces/*.json` recorded H100 latencies; agent compares candidates against `latency_ms` field, so wrong baseline = wrong selection. |
| Fix `mla_paged_decode` reference return type | flashinfer-bench runner expects tuple, dict triggered "Single value returned but 2 outputs expected" → all candidates fail. |
| Switch to `fib/complete_local_prompts/` template | Paper FlashInfer-Bench experiments used this variant. Has fixer step (paper's main contribution) + auto-pins CUDA_VISIBLE_DEVICES. |
| Reduce 8 → 5 kernels | Only 5 free GPUs (vLLM occupies 0-2). Sharing GPU corrupts latency measurement → bad agent selection signal. |
| Strip TMA / fp8 from prompts | Original prompts taught these as generic Triton APIs; agent would write code that fails to compile on sm_80. |

## Re-profile baselines (8 selected kernels, A100, GPU 3, ~5 min)

```
cd experiments/flb_optimize
python profile_baselines.py --platform A100 --exp_date_base $(date +%m-%d-%H-%M)
# output: ../checkpoints/{date}/traces/{op_type}/...
# updated csv: ../checkpoints/{date}/profiled_baselines_{date}.csv
```

After this, copy the new traces into `flb_optimize/traces_a100/` (rename to `<solution>_<def>_<wl>.json` to match H100 layout) and update `profile_results_a100*.csv` `trace_path` column.

## Generate per-kernel run scripts

```
cd experiments/flb_full_complete_local
python create_folders.py \
    --platform A100 \
    --project_name <anything> --org_name <anything> \
    --exp_date_base $(date +%m-%d-%H-%M) \
    --traceset_root $ACCELOPT_BASE_DIR/experiments/flb_interface/checkpoints
# output: ../checkpoints/{date}/{kernel}/  + run_single_loop_{kernel}.sh per kernel
```

`--platform H100` = original behavior + uses `profile_results_h100.csv`.

## Launch agent loops

Each generated `.sh` already exports `CUDA_VISIBLE_DEVICES=$GPU_ID` (GPU pool cycles `[3,4,5,6,7]`). One tmux session per kernel:

```
DATE=...
cd experiments/checkpoints/$DATE
for s in run_single_loop_*.sh; do
  tmux new -d -s "${s%.sh}" "bash -lc 'source /home/azrsadmin/miniconda3/etc/profile.d/conda.sh && conda activate accelopt && export ACCELOPT_BASE_DIR=/home/azrsadmin/multiagent/frameworks/AccelOpt && bash $s; exec bash'"
done
```

Kill with `tmux kill-server` (nukes all) or per-session `tmux kill-session -t <name>`.

## Reverting to H100 mode

All 3 entry scripts (`profile_baselines.py`, `create_folders.py`, the generated `.sh`) accept `--platform H100`. Plus `prompts/fib/*/base_prompt_h100.txt` are intact — restore via `cp base_prompt_h100.txt base_prompt.txt` if needed.
