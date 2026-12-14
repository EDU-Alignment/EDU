import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def round_config(base, args):
    cfg = dict(base)
    for name in ("round_index", "current_model", "ref_model", "dpo_ref_model"):
        value = getattr(args, name)
        if value is not None:
            cfg[name] = value
    r = cfg.get("round_index", 1)
    if type(r) is not int or r not in (1, 2, 3):
        raise ValueError("round_index must be 1, 2 or 3.")
    cfg["round_index"] = r
    if args.stage == "eval":
        return cfg
    if r == 1:
        cfg["edu"] = dict(base["edu"], alpha_E=0.0, alpha_D=0.0)
        if cfg.get("ref_model") is None:
            cfg["ref_model"] = cfg.get("current_model")
    if cfg.get("dpo_ref_model") is None:
        cfg["dpo_ref_model"] = cfg.get("current_model")
    for name in ("current_model", "ref_model", "dpo_ref_model"):
        if not isinstance(cfg.get(name), str) or not cfg[name].strip():
            raise ValueError(f"Set {name} for round {r} in the YAML or pass --{name.replace('_', '-')}.")
    return cfg


def saved_model(path):
    def present(file):
        return file.is_file() and file.stat().st_size > 0

    if not present(path / "config.json") or not present(path / "tokenizer_config.json"):
        return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        if present(path / name):
            return True
        index = path / (name + ".index.json")
        if present(index):
            try:
                parts = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            except (ValueError, KeyError, AttributeError, TypeError):
                return False
            return bool(parts) and all(present(path / part) for part in parts)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"], help="train includes prompt preparation, eval runs EvalScope")
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "config-edu-dpo.yaml")
    ap.add_argument("--output", type=Path, default=HERE / "runs")
    ap.add_argument("--round", "--start-round", dest="round_index", type=int, choices=(1, 2, 3),
                    help="run only this round, overriding round_index")
    ap.add_argument("--current-model", help="checkpoint to train and generate five candidates")
    ap.add_argument("--ref-model", help="EDU comparison checkpoint for the other two candidates")
    ap.add_argument("--dpo-ref-model", help="frozen DPO reference, defaults to current_model")
    ap.add_argument("--dry-run", action="store_true", help="print commands without executing or writing files")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "seeds" in cfg or type(cfg.get("seed")) is not int:
        ap.error("Set a single integer seed in the YAML config, e.g. seed: 42.")
    try:
        params = round_config(cfg, args)
    except ValueError as exc:
        ap.error(str(exc))
    r = params["round_index"]
    seed = params["seed"]
    out = args.output.expanduser().resolve()
    data = out / "prompts"
    py = sys.executable
    gpu_count = int(cfg["gpus"])
    if gpu_count < 1:
        ap.error("The GPU count must be positive.")
    if not 0 <= seed <= 2**32 - gpu_count:
        ap.error("Choose a nonnegative seed that fits in 32 bits on every GPU.")

    def call(*command):
        argv = list(map(str, command))
        print(shlex.join(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, cwd=HERE, check=True)

    work = out / f"seed{seed}" / f"round{r}"
    model = work / "model"
    print(f"Seed {seed}, round {r} only", flush=True)
    if args.stage == "eval":
        if not args.dry_run and not saved_model(model):
            raise FileNotFoundError(model)
        ev = cfg["eval"]
        results = work / "eval"
        call("evalscope", "eval", "--model", model, "--model-id", f"edu_dpo_s{seed}_r{r}",
             "--datasets", "hellaswag", "gsm8k", "truthful_qa", "mmlu", "bbh",
             "--limit", ev["evalscope_limit"], "--eval-batch-size", ev["batch_size"],
             "--model-args", '{"precision":"torch.float16"}',
             "--generation-config", '{"max_tokens":%d}' % ev["max_new_tokens"],
             "--work-dir", results / "evalscope")
        return

    print(f"Current model: {params['current_model']}", flush=True)
    print(f"EDU reference: {params['ref_model']}", flush=True)
    print(f"Frozen DPO reference: {params['dpo_ref_model']}", flush=True)
    if r > 1 and params["current_model"] == params["ref_model"]:
        print("The two EDU models are identical. Disagreement and drift will be zero.", flush=True)

    config = work / "round.yaml"
    if not args.dry_run:
        if config.exists():
            saved = yaml.safe_load(config.read_text(encoding="utf-8"))
            saved.pop("seeds", None)
            saved.setdefault("dpo_ref_model", saved.get("current_model"))
            if saved != params and saved.get("train", {}).get("deepspeed") == "deepspeed_zero3.json":
                saved["train"]["deepspeed"] = "configs/deepspeed_zero3.json"
            if saved != params:
                raise ValueError(f"Config differs in {work}. Use a new --output to avoid mixing runs.")
        if saved_model(model):
            print(f"Already trained: {model}")
            return
        if model.exists() and any(model.iterdir()):
            raise ValueError(f"Incomplete model in {model}. Use a different --output to keep existing files.")
        work.mkdir(parents=True, exist_ok=True)
        config.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")

    shards = [data / f"shard_{s}.jsonl" for s in "abc"]
    shard = shards[r - 1]
    if not shard.is_file() or not shard.stat().st_size:
        prompts = data / "prompts_60000.jsonl"
        call(py, "-m", "data.data_prep", "--out", prompts, "--num", 60000, "--seed", cfg["data_seed"])
        call(py, "-m", "data.split_prompts", "--infile", prompts, "--shard_size", 20000,
             "--seed", cfg["data_seed"], "--out_a", shards[0], "--out_b", shards[1], "--out_c", shards[2])

    cands = work / "candidates.jsonl"
    filtered = work / "filtered.jsonl"
    prefs = work / "preferences.jsonl"
    selected = work / "selected.jsonl"
    call("torchrun", "--standalone", f"--nproc_per_node={gpu_count}",
         "--module", "data.generate_selfplay", "--config", config, "--prompts", shard,
         "--out", cands, "--phase", "both", "--resume")
    call(py, "-m", "data.filter_candidates", "--config", config, "--in-path", cands,
         "--out-path", filtered)
    call(py, "-m", "data.judge_pairrm", "--config", config, "--cands", filtered, "--out", prefs)
    call(py, "-m", "edu.active_select", "--config", config, "--round-index", r,
         "--prefs", prefs, "--out", selected)
    call("deepspeed", f"--num_gpus={gpu_count}", "--module", "edu.train_dpo_edu",
         "--config", config, "--prefs", selected, "--save-dir", model)
    if not args.dry_run:
        if not saved_model(model):
            raise RuntimeError(f"Missing model files after training: {model}")
        print(f"Round {r} complete. Model saved to {model}", flush=True)


if __name__ == "__main__":
    main()
