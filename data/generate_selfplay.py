import argparse, yaml, torch, os, json
from datetime import timedelta
from tqdm import tqdm
from edu.utils import set_seed, read_jsonl, load_lm, batched_generate


def _gen_all(tok, model, prompts, K, gen_cfg, bs, max_inp, desc, chat_tpl):
    return batched_generate(
        tok,
        model,
        prompts,
        K=K,
        gen_cfg=gen_cfg,
        batch_size=bs,
        max_input_length=max_inp,
        desc=desc,
        chat_template=chat_tpl,
    )


def _sanitize_sampling_kwargs(cfg: dict) -> dict:

    out = dict(cfg or {})
    if not out.get("do_sample", False):
        for k in (
            "temperature",
            "top_p",
            "top_k",
            "typical_p",
            "epsilon_cutoff",
            "eta_cutoff",
        ):
            out.pop(k, None)
    return out


def _merge_cfg(base: dict, override: dict) -> dict:

    out = dict(base or {})
    out.update(override or {})
    return _sanitize_sampling_kwargs(out)


def _init_dist():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    is_dist = world_size > 1
    if is_dist and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(
            backend=backend, timeout=timedelta(hours=12)
        )
    return rank, world_size, local_rank, (rank == 0), is_dist


def _split_indices_contiguous(n_total: int, rank: int, world_size: int):
    if world_size <= 1:
        return list(range(n_total))
    per = (n_total + world_size - 1) // world_size
    start = rank * per
    end = min(n_total, start + per)
    return list(range(start, end))


def _append_jsonl(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_done_ids(path):
    done = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    done.add(int(obj["id"]))
                except Exception:
                    pass
    return done


def _iter_remaining_ids(global_ids, done_ids):
    for gid in global_ids:
        if gid not in done_ids:
            yield gid


def _load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-cands", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--phase",
        choices=["both", "cur", "ref", "merge"],
        default="both",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
    )
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=None,
    )
    ap.add_argument(
        "--only-prof",
        type=int,
        default=None,
    )
    args = ap.parse_args()

    rank, world_size, local_rank, is_main, is_dist = _init_dist()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        local_device = torch.device("cuda", local_rank)
    else:
        local_device = torch.device("cpu")

    cfg = _load_cfg(args.config)
    set_seed(int(cfg.get("seed", 42)) + rank)

    all_rows = read_jsonl(args.prompts)
    all_prompts = [r["prompt"] for r in all_rows]
    if args.limit is not None:
        all_prompts = all_prompts[: args.limit]
    n_total = len(all_prompts)

    my_indices = _split_indices_contiguous(n_total, rank, world_size)
    my_prompts = [all_prompts[i] for i in my_indices]
    my_gids = my_indices

    gen_cfg = cfg["gen"]
    chat_tpl = cfg.get("prompt", {})
    use_ref = bool(gen_cfg.get("use_ref_vs_cur", True))
    bs = int(args.batch_size or gen_cfg.get("batch_size", 16))
    max_inp = int(gen_cfg.get("max_input_length", 2048))


    cur_profiles = gen_cfg.get("cur_profiles") or []
    ref_profiles = gen_cfg.get("ref_profiles") or []


    if not cur_profiles:
        virtual_K = int(args.num_cands or 1)
        cur_profiles = [{"__virtual__": True, "index": k} for k in range(virtual_K)]

    if not ref_profiles:
        ref_profiles = [{"__ref_single__": True}]

    base_out = args.out


    def cur_part_path(pidx):
        return f"{base_out}.cur.p{pidx:02d}.part{rank:02d}"

    def ref_part_path(pidx):
        return f"{base_out}.ref.p{pidx:02d}.part{rank:02d}"

    chunk_size = int(args.chunk_size or (bs * 8))
    if chunk_size <= 0:
        chunk_size = bs

    if use_ref and args.phase in ("both", "cur"):
        if is_main:
            print(
                f"[CUR] world_size={world_size}, bs={bs}, chunk={chunk_size}, "
                f"profiles={len(cur_profiles)}",
                flush=True,
            )

        cur_tok, cur_model = load_lm(
            cfg["current_model"], device=local_device, prefer_device_map=False
        )

        p_indices = (
            range(len(cur_profiles))
            if args.only_prof is None
            else [args.only_prof]
        )
        for pidx in p_indices:
            prof = cur_profiles[pidx]
            if "__virtual__" in prof:
                prof_cfg = _sanitize_sampling_kwargs(gen_cfg)
            else:
                prof_cfg = _merge_cfg(gen_cfg, prof)

            part_path = cur_part_path(pidx)
            done_ids = _read_done_ids(part_path) if args.resume else set()
            remaining_ids = list(_iter_remaining_ids(my_gids, done_ids))
            if is_main:
                print(
                    f"[CUR:p{pidx}] rank{rank}: need {len(remaining_ids)}/{len(my_gids)} "
                    f"(resume={args.resume})",
                    flush=True,
                )

            for s in tqdm(
                range(0, len(remaining_ids), chunk_size),
                desc=f"cur-p{pidx}-r{rank}",
                dynamic_ncols=True,
            ):
                e = min(len(remaining_ids), s + chunk_size)
                gids_chunk = remaining_ids[s:e]
                prompts_chunk = [all_prompts[i] for i in gids_chunk]

                outs = _gen_all(
                    cur_tok,
                    cur_model,
                    prompts_chunk,
                    K=1,
                    gen_cfg=prof_cfg,
                    bs=bs,
                    max_inp=max_inp,
                    desc=f"gen[cur:p{pidx}]-r{rank}",
                    chat_tpl=chat_tpl,
                )
                rows_to_write = []
                for i, ptxt in enumerate(prompts_chunk):
                    gid = gids_chunk[i]
                    text = outs[i][0]
                    rows_to_write.append(
                        {
                            "id": gid,
                            "prompt": ptxt,
                            "agent": "current",
                            "prof": pidx,
                            "text": text,
                        }
                    )
                _append_jsonl(part_path, rows_to_write)

        del cur_model
        del cur_tok
        torch.cuda.empty_cache()

    if use_ref and args.phase in ("both", "ref"):
        ref_tok, ref_model = load_lm(
            cfg["ref_model"], device=local_device, prefer_device_map=False
        )

        if is_main:
            print(
                f"[REF] world_size={world_size}, bs={bs}, chunk={chunk_size}, "
                f"profiles={len(ref_profiles)}",
                flush=True,
            )

        p_indices = range(len(ref_profiles))
        for pidx in p_indices:
            prof = ref_profiles[pidx]
            ref_gen_cfg = _merge_cfg(gen_cfg, prof)

            part_path = ref_part_path(pidx)
            done_ids = _read_done_ids(part_path) if args.resume else set()
            remaining_ids = list(_iter_remaining_ids(my_gids, done_ids))
            if is_main:
                print(
                    f"[REF:p{pidx}] rank{rank}: need {len(remaining_ids)}/{len(my_gids)} "
                    f"(resume={args.resume})",
                    flush=True,
                )

            for s in tqdm(
                range(0, len(remaining_ids), chunk_size),
                desc=f"ref-p{pidx}-r{rank}",
                dynamic_ncols=True,
            ):
                e = min(len(remaining_ids), s + chunk_size)
                gids_chunk = remaining_ids[s:e]
                prompts_chunk = [all_prompts[i] for i in gids_chunk]

                outs = _gen_all(
                    ref_tok,
                    ref_model,
                    prompts_chunk,
                    K=1,
                    gen_cfg=ref_gen_cfg,
                    bs=bs,
                    max_inp=max_inp,
                    desc=f"gen[ref:p{pidx}]-r{rank}",
                    chat_tpl=chat_tpl,
                )
                rows_to_write = []
                for i, ptxt in enumerate(prompts_chunk):
                    gid = gids_chunk[i]
                    text = outs[i][0]
                    rows_to_write.append(
                        {
                            "id": gid,
                            "prompt": ptxt,
                            "agent": "ref",
                            "prof": pidx,
                            "text": text,
                        }
                    )
                _append_jsonl(part_path, rows_to_write)

        del ref_model
        del ref_tok
        torch.cuda.empty_cache()

    if torch.distributed.is_initialized():
        torch.distributed.barrier()


    if is_main and (args.phase in ("merge", "both")):
        cur_map = {}
        ref_map = {}


        for rr in range(world_size):
            for pidx in range(len(cur_profiles)):
                cp = f"{base_out}.cur.p{pidx:02d}.part{rr:02d}"
                if not os.path.exists(cp):
                    continue
                with open(cp, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            gid = int(obj["id"])
                            text = obj["text"]
                            prof = int(obj.get("prof", pidx))
                            cur_map.setdefault(gid, []).append((prof, text))
                        except Exception:
                            pass

        for rr in range(world_size):
            for pidx in range(len(ref_profiles)):
                rp = f"{base_out}.ref.p{pidx:02d}.part{rr:02d}"
                if not os.path.exists(rp):
                    continue
                with open(rp, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            gid = int(obj["id"])
                            text = obj["text"]
                            prof = int(obj.get("prof", pidx))
                            ref_map.setdefault(gid, []).append((prof, text))
                        except Exception:
                            pass

        kept = 0
        os.makedirs(os.path.dirname(base_out) or ".", exist_ok=True)
        with open(base_out, "w", encoding="utf-8") as fout:
            for gid in range(n_total):
                if gid not in cur_map:
                    continue

                cur_items = sorted(cur_map[gid], key=lambda x: x[0])
                cands = [
                    {"agent": "current", "prof": p, "text": t}
                    for (p, t) in cur_items
                ]

                if use_ref and gid in ref_map:
                    ref_items = sorted(ref_map[gid], key=lambda x: x[0])
                    cands += [
                        {"agent": "ref", "prof": p, "text": t}
                        for (p, t) in ref_items
                    ]

                prompt = all_prompts[gid]
                out_row = {
                    "id": gid,
                    "prompt": prompt,
                    "candidates": cands,
                }
                fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                kept += 1

        print(f"[MERGE] wrote {kept}/{n_total} rows to {base_out}", flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
