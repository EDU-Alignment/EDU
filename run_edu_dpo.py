import argparse
import shlex
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def round_config(base, run, seed, r):
    cfg = deepcopy(base)
    cfg["seed"], cfg["round_index"] = seed, r
    cfg["current_model"] = base["current_model"] if r == 1 else str(run / f"round{r-1}" / "model")
    cfg["ref_model"] = base["current_model"] if r <= 2 else str(run / f"round{r-2}" / "model")
    if r == 1:
        cfg["edu"].update(alpha_E=0.0, alpha_D=0.0)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"], help="train includes prompt preparation, eval runs EvalScope")
    ap.add_argument("--config", type=Path, default=HERE / "config-edu-dpo.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: all seeds from the config")
    ap.add_argument("--output", type=Path, default=HERE / "runs")
    ap.add_argument("--start-round", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--dry-run", action="store_true", help="print commands without executing or writing files")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds or cfg["seeds"]
    out = args.output.resolve()
    data = out / "prompts"
    py = sys.executable
    gpu_count = int(cfg["gpus"])
    if gpu_count < 1 or not seeds or len(set(seeds)) != len(seeds):
        ap.error("Check the GPU count and seed list.")

    def call(*command):
        argv = list(map(str, command))
        print(shlex.join(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, cwd=HERE, check=True)

    shards = [data / f"shard_{s}.jsonl" for s in "abc"]
    if args.stage == "train":
        if not all(p.is_file() and p.stat().st_size for p in shards):
            prompts = data / "prompts_60000.jsonl"
            call(py, "data_prep.py", "--out", prompts, "--num", 60000, "--seed", cfg["data_seed"])
            call(py, "split_prompts.py", "--infile", prompts, "--shard_size", 20000,
                 "--seed", cfg["data_seed"], "--out_a", shards[0], "--out_b", shards[1], "--out_c", shards[2])

    for seed in seeds:
        run = out / f"seed{seed}"
        for r in range(args.start_round, 4):
            work = run / f"round{r}"
            model = work / "model"
            params = round_config(cfg, run, seed, r)
            print(f"\nSeed {seed}, round {r}: current / DPO reference = {params['current_model']}, "
                  f"lagged = {params['ref_model']}", flush=True)
            if args.stage == "eval":
                if not args.dry_run and not (model / "config.json").is_file():
                    raise FileNotFoundError(model)
                ev = cfg["eval"]
                results = work / "eval"
                call("evalscope", "eval", "--model", model, "--model-id", f"edu_dpo_s{seed}_r{r}",
                     "--datasets", "hellaswag", "gsm8k", "truthful_qa", "mmlu", "bbh",
                     "--limit", ev["evalscope_limit"], "--eval-batch-size", ev["batch_size"],
                     "--model-args", '{"precision":"torch.float16"}',
                     "--generation-config", '{"max_tokens":%d}' % ev["max_new_tokens"],
                     "--work-dir", results / "evalscope")
                continue

            config = work / "round.yaml"
            if not args.dry_run:
                if r > 1 and not (Path(params["current_model"]) / "config.json").is_file():
                    raise FileNotFoundError(params["current_model"])
                if config.exists() and yaml.safe_load(config.read_text(encoding="utf-8")) != params:
                    raise ValueError(f"Config differs in {work}. Use a new --output to avoid mixing runs.")
                if (model / "config.json").is_file():
                    print(f"Already trained: {model}")
                    continue
                work.mkdir(parents=True, exist_ok=True)
                config.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")

            cands = work / "candidates.jsonl"
            filtered = work / "filtered.jsonl"
            prefs = work / "preferences.jsonl"
            selected = work / "selected.jsonl"
            call("torchrun", "--standalone", f"--nproc_per_node={gpu_count}",
                 "generate_selfplay_touchrun.py", "--config", config, "--prompts", shards[r-1],
                 "--out", cands, "--phase", "both", "--resume")
            call(py, "filter_candidates_token_only.py", "--config", config, "--in-path", cands,
                 "--out-path", filtered)
            call(py, "judge_eval_pairrm.py", "--config", config, "--cands", filtered, "--out", prefs)
            call(py, "active_select.py", "--config", config, "--round-index", r,
                 "--prefs", prefs, "--out", selected)
            call("deepspeed", f"--num_gpus={gpu_count}", "train_dpo_edu.py",
                 "--config", config, "--prefs", selected, "--save-dir", model)


if __name__ == "__main__":
    main()
