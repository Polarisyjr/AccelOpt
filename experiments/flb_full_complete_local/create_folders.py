import pandas as pd
import os
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo
LA = ZoneInfo("America/Los_Angeles")
from flashinfer_bench import Solution, Trace
from flashinfer_bench.data import load_json_file
from accelopt.flb_wrapper import get_unique_trace_name

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--project_name", type=str, required=True)
parser.add_argument("--org_name", type=str, required=True)
parser.add_argument("--exp_date_base", type=str, required=True)
parser.add_argument("--traceset_root", type=str, required=True)
parser.add_argument("--platform", choices=["A100", "H100"], default="H100",
                    help="Hardware preset: selects profile_results_{platform}.csv. Default H100 = original profile_results.csv")
args = parser.parse_args()
project_name = args.project_name
org_name = args.org_name
exp_date_base = args.exp_date_base

ITERS=15
BREADTH=4
TOPK_CANDIDATES=2
NUM_SAMPLES=2
MAX_THRESHOLD=1.04
MIN_THRESHOLD=1.15
TOPK=8
EXP_N=16
FIXER_STEPS=3
GPU_POOL = [3, 4, 5, 6, 7]  # GPUs free for kernel benchmarking (0-2 used by vLLM)

config_dirs=[
    "./configs",
]

PLATFORM_CSV = {"H100": "profile_results.csv", "A100": "profile_results_a100.csv"}
proxy_profile_results_file = PLATFORM_CSV[args.platform]
if args.platform == "H100" and not os.path.exists(proxy_profile_results_file):
    proxy_profile_results_file = "profile_results_h100.csv"  # renamed copy
proxy_profile_results_df = pd.read_csv(proxy_profile_results_file)
print(f"[create_folders] platform={args.platform} csv={proxy_profile_results_file} rows={len(proxy_profile_results_df)}")


exp_base_dir = f"../checkpoints/{exp_date_base}"
exp_base_dir = os.path.abspath(exp_base_dir)
ACCELOPT_BASE_DIR = os.getenv("ACCELOPT_BASE_DIR")
single_loop_exec = os.path.join(ACCELOPT_BASE_DIR, "templates", "fib", "complete_local_prompts", "run_single_loop.sh")
# fib template wraps prompts; need PROMPT_BASE_DIR to point to prompts/fib (set as env in generated .sh)
PROMPT_BASE_DIR = os.path.join(ACCELOPT_BASE_DIR, "prompts", "fib")

first_exp_date = datetime.now(LA).strftime("%m-%d-%H-%M")
for index, row in proxy_profile_results_df.iterrows():
    service_name = get_unique_trace_name(
        load_json_file(Solution, row["solution_path"]),
        load_json_file(Trace, row["workload_path"])
    )
    
    new_exp_base_dir = os.path.join(exp_base_dir, service_name)
    os.makedirs(new_exp_base_dir, exist_ok=False)
    new_exp_config_dir = os.path.join(new_exp_base_dir, "configs")
    shutil.copytree(config_dirs[index % len(config_dirs)], new_exp_config_dir, dirs_exist_ok=True)
    eval_prefix = f"eval-{index}-{exp_date_base}"
    eval_first_exp_date = f"{eval_prefix}-{first_exp_date}"
    new_exp_candidates_dir = os.path.join(new_exp_base_dir, eval_first_exp_date, "candidates")
    os.makedirs(new_exp_candidates_dir, exist_ok=False)

    profile_results_df = proxy_profile_results_df[proxy_profile_results_df["solution_path"] == row["solution_path"]] # Intent: workload_paths are unique in the same worker (Unsure if this is good)
    profile_results_df.to_csv(os.path.join(new_exp_candidates_dir, "profile_results.csv"), index=False)

    cur_single_loop_exec_path = os.path.join(exp_base_dir, f"run_single_loop_{service_name}.sh")
    gpu_id = GPU_POOL[index % len(GPU_POOL)]

    with open(single_loop_exec, "r") as f:
        content = f.read()
    # fib template positional args:
    # $1=EXP_BASE_DIR $2=INIT_EXP_DATE $3=EXP_DATE_PREFIX $4=ITERS $5=BREADTH
    # $6=TRACESET_ROOT $7=FIXER_STEPS $8=GPU_ID $10..$15 unchanged
    content = content.replace("$10", str(TOPK_CANDIDATES))
    content = content.replace("$11", str(NUM_SAMPLES))
    content = content.replace("$12", str(MAX_THRESHOLD))
    content = content.replace("$13", str(MIN_THRESHOLD))
    content = content.replace("$14", str(TOPK))
    content = content.replace("$15", str(EXP_N))
    content = content.replace("$1", f"\"{new_exp_base_dir}\"")
    content = content.replace("$2", f"\"{eval_first_exp_date}\"")
    content = content.replace("$3", f"\"{eval_prefix}\"")
    content = content.replace("$4", str(ITERS))
    content = content.replace("$5", str(BREADTH))
    content = content.replace("$6", f"\"{args.traceset_root}\"")
    content = content.replace("$7", str(FIXER_STEPS))
    content = content.replace("$8", str(gpu_id))
    # PROMPT_BASE_DIR is referenced inside run_first.sh / run_body.sh — export at top of generated script
    header = f"export PROMPT_BASE_DIR=\"{PROMPT_BASE_DIR}\"\n"
    content = header + content
    with open(cur_single_loop_exec_path, "w") as f:
        f.write(content)
    os.chmod(cur_single_loop_exec_path, 0o755)