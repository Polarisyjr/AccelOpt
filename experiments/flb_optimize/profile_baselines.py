from accelopt.flb_wrapper import FlashInferKernel, get_unique_trace_name
from flashinfer_bench import Definition, Solution, Trace
from flashinfer_bench.data import save_json_file, load_json_file
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import os
import argparse

PLATFORM_CONFIG = {
    "H100": {
        "csv_path": "/home/ubuntu/AccelOpt/experiments/flb_optimize/partial_selected_traces_triton.csv",
        "traceset_path": "/home/ubuntu/AccelOpt/experiments/flb_interface/checkpoints",
        "default_gpu": 0,
    },
    "A100": {
        "csv_path": "/home/azrsadmin/multiagent/frameworks/AccelOpt/experiments/flb_optimize/partial_selected_traces_triton_a100.csv",
        "traceset_path": "/home/azrsadmin/multiagent/frameworks/AccelOpt/experiments/flb_interface/checkpoints",
        "default_gpu": 3,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_date_base", type=str, required=True)
    parser.add_argument("--platform", choices=["A100", "H100"], default="H100",
                        help="Hardware preset: H100 (original paths) or A100 (local paths, GPU 3, 8 kernels w/o moe_fp8)")
    parser.add_argument("--gpu", type=int, default=None,
                        help="Override default GPU id for the platform")
    args = parser.parse_args()

    cfg = PLATFORM_CONFIG[args.platform]
    gpu_id = args.gpu if args.gpu is not None else cfg["default_gpu"]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    selected_traces_df = pd.read_csv(cfg["csv_path"])
    traceset_path = cfg["traceset_path"]
    output_base_path = Path(f"../checkpoints/{args.exp_date_base}")
    print(f"[profile_baselines] platform={args.platform} gpu={gpu_id} "
          f"csv={cfg['csv_path']} rows={len(selected_traces_df)} out={output_base_path}")
    output_rows = []
    failures = []
    for index, row in tqdm(selected_traces_df.iterrows()):
        def_path = row["definition_path"]
        solution_path = row["solution_path"]
        workload_path = row["workload_path"]
        try:
            kernel = FlashInferKernel(traceset_path, def_path)
            trace, res = kernel.profile(
                solution_path,
                workload_path=workload_path,
                timeout_seconds=300,
                profile_baseline=True,
                use_isolated_runner=True
            )
            definition = load_json_file(Definition, def_path)
            solution = load_json_file(Solution, solution_path)
            workload = load_json_file(Trace, workload_path)
            output_trace_path = output_base_path / "traces" / definition.op_type / (get_unique_trace_name(solution, workload) + ".json")
            save_json_file(trace, output_trace_path)
            output_rows.append({
                **row,
                "trace_path": output_trace_path
            })
        except Exception as e:
            failures.append((def_path, repr(e)))
            print(f"[FAIL] {def_path}: {e!r}")

    output_df = pd.DataFrame(output_rows)
    output_df.to_csv(output_base_path / f"profiled_baselines_{args.exp_date_base}.csv", index=False)
    print(f"[profile_baselines] success={len(output_rows)}/{len(selected_traces_df)} failures={len(failures)}")
    for d, e in failures:
        print(f"  FAIL {d}: {e}")


if __name__ == "__main__":
    main()