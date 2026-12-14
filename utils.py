import json, math, os, random
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _pick_attn_impl() -> str:
    try:
        import flash_attn
        return "flash_attention_2"
    except Exception:
        if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            return "sdpa"
        return "eager"


def _collect_eos_ids(tokenizer):
    ids = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.add(int(tokenizer.eos_token_id))
    try:
        eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot is not None and eot != tokenizer.unk_token_id:
            ids.add(int(eot))
    except Exception:
        pass
    return sorted(ids) if ids else None


def format_as_chat(
    tokenizer: AutoTokenizer,
    user_text: str,
    system_text: Optional[str] = None,
    add_generation_prompt: bool = True,
) -> str:
    try:
        msgs = []
        if system_text:
            msgs.append({"role": "system", "content": system_text})
        msgs.append({"role": "user", "content": user_text})
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    except Exception:
        prefix = ""
        if system_text:
            prefix += f"[SYSTEM]\n{system_text}\n\n"
        prefix += f"[USER]\n{user_text}\n\n[ASSISTANT]\n"
        return prefix if add_generation_prompt else prefix.rstrip("\n")


def maybe_apply_chat_template(
    tokenizer: AutoTokenizer,
    texts: List[str],
    chat_cfg: Optional[Dict[str, Any]] = None,
    add_generation_prompt: bool = True,
) -> List[str]:
    if not chat_cfg:
        return texts
    use_tpl = bool(chat_cfg.get("use_chat_template", False))
    sys_txt = chat_cfg.get("system_prompt", None)
    if not use_tpl:
        return texts
    return [format_as_chat(tokenizer, t, sys_txt, add_generation_prompt) for t in texts]


def _build_prefix_list(
    tokenizer: AutoTokenizer,
    prompts: List[str],
    chat_template: Optional[Dict[str, Any]],
) -> List[str]:
    if not chat_template or not chat_template.get("use_chat_template", False):
        return prompts
    sys_txt = chat_template.get("system_prompt", None)
    return [
        format_as_chat(tokenizer, p, sys_txt, add_generation_prompt=True)
        for p in prompts
    ]


def load_lm(
    name_or_path: str,
    quant_cfg: dict = None,
    device: str = None,
    prefer_device_map: bool = True,
):
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    try:
        tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=False)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb_cfg = None
    if quant_cfg and quant_cfg.get("load_in_4bit", False):
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
        )

    attn_impl = _pick_attn_impl()
    torch_dtype = (
        None if bnb_cfg else (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    )

    multi_gpu = torch.cuda.is_available() and torch.cuda.device_count() > 1
    use_device_map = prefer_device_map and (multi_gpu or (bnb_cfg is not None))

    common_kwargs = dict(
        torch_dtype=torch_dtype,
        device_map=("auto" if use_device_map else None),
        quantization_config=bnb_cfg,
        low_cpu_mem_usage=True,
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            name_or_path,
            attn_implementation=attn_impl,
            **common_kwargs,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name_or_path, **common_kwargs)

    if not use_device_map:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

    model.eval()
    try:
        model.config.use_cache = False
    except Exception:
        pass

    if getattr(model.generation_config, "pad_token_id", None) is None:
        model.generation_config.pad_token_id = tok.pad_token_id
    if (
        getattr(model.generation_config, "eos_token_id", None) is None
        and hasattr(tok, "eos_token_id")
    ):
        model.generation_config.eos_token_id = tok.eos_token_id
    return tok, model


@torch.no_grad()
def batched_generate(
    tokenizer,
    model,
    prompts: List[str],
    K: int = 1,
    gen_cfg: dict = None,
    batch_size: int = 16,
    max_input_length: int = 2048,
    desc: str = "generate",
    chat_template: Optional[Dict[str, Any]] = None,
) -> List[List[str]]:
    gen_cfg = gen_cfg or {}
    outputs: List[List[str]] = []
    total = len(prompts)
    pbar = tqdm(total=total, desc=desc, dynamic_ncols=True)
    s = 0
    cur_bs = max(1, int(batch_size))
    while s < total:
        this_bs = min(cur_bs, total - s)
        batch_prompts = prompts[s : s + this_bs]

        batch_prompts = maybe_apply_chat_template(
            tokenizer,
            batch_prompts,
            chat_cfg=chat_template,
            add_generation_prompt=True,
        )

        try:
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=not (chat_template or {}).get("use_chat_template", False),
                truncation=True,
                max_length=max_input_length,
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}
            seq_len = enc["input_ids"].shape[1]
            eos_ids = _collect_eos_ids(tokenizer)

            out = model.generate(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                max_new_tokens=gen_cfg.get("max_new_tokens", 256),
                temperature=gen_cfg.get("temperature", 0.7),
                top_p=gen_cfg.get("top_p", 0.9),
                do_sample=gen_cfg.get("do_sample", True),
                num_return_sequences=K,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
            for b in range(this_bs):
                one = []
                for r in range(K):
                    idx = b * K + r
                    gen_tokens = out[idx][seq_len:]
                    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                    one.append(text)
                outputs.append(one)
            s += this_bs
            pbar.update(this_bs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if this_bs == 1 and cur_bs == 1:
                pbar.close()
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"[WARN] OOM; reducing batch_size to {cur_bs} and retrying the same chunk...", flush=True)
    pbar.close()
    return outputs


@torch.no_grad()
def mean_completion_logprob_batch(
    tokenizer,
    model,
    prompts: List[str],
    completions: List[str],
    max_input_length: int = 2048,
    micro_batch: int = 8,
    time_chunk: int = 256,
    chat_template: Optional[Dict[str, Any]] = None,
    reduction: str = "sqrtlen",
) -> List[float]:

    assert len(prompts) == len(completions)
    N = len(prompts)
    device = model.device

    prefixes = _build_prefix_list(tokenizer, prompts, chat_template)

    lens = []
    for i in range(N):
        pc_text = prefixes[i] + completions[i]
        ids = tokenizer(
            pc_text,
            add_special_tokens=not (chat_template or {}).get("use_chat_template", False),
            return_tensors="pt",
            truncation=True,
            max_length=max_input_length,
        )["input_ids"][0]
        lens.append(int(ids.shape[0]))
    order = sorted(range(N), key=lambda i: lens[i], reverse=True)

    results = [0.0] * N
    mb = max(1, int(micro_batch))
    s = 0
    while s < N:
        e = min(N, s + mb)
        idxs = order[s:e]
        sub_pref = [prefixes[i] for i in idxs]
        sub_comp = [completions[i] for i in idxs]
        sub_pc = [a + b for a, b in zip(sub_pref, sub_comp)]
        try:
            enc_p = tokenizer(
                sub_pref,
                return_tensors="pt",
                padding=True,
                add_special_tokens=not (chat_template or {}).get("use_chat_template", False),
                truncation=True,
                max_length=max_input_length,
            )
            enc_pc = tokenizer(
                sub_pc,
                return_tensors="pt",
                padding=True,
                add_special_tokens=not (chat_template or {}).get("use_chat_template", False),
                truncation=True,
                max_length=max_input_length,
            )

            input_ids = enc_pc["input_ids"].to(device, non_blocking=True)
            attn_mask = enc_pc["attention_mask"].to(device, non_blocking=True)

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                use_cache=False,
            )
            logits = out.logits
            labels = input_ids[:, 1:]

            starts, ends = [], []
            for b in range(len(idxs)):
                Lp = int(enc_p["attention_mask"][b].sum().item())
                Lpc = int(enc_pc["attention_mask"][b].sum().item())
                offset = input_ids.size(1) - Lpc if tokenizer.padding_side == "left" else 0
                st = max(0, offset + Lp - 1)
                ed = min(max(0, offset + Lpc - 1), labels.size(1))
                starts.append(st)
                ends.append(ed)

            step = max(1, int(time_chunk))
            red = str(reduction).lower().strip()

            for b in range(len(idxs)):
                st, ed = starts[b], ends[b]
                if ed <= st:
                    raise ValueError("No completion tokens remain. Check the prompt and max_input_length.")

                tot = 0.0
                cnt = 0
                t = st
                while t < ed:
                    u = min(ed, t + step)
                    lp = F.log_softmax(logits[b, t:u, :].float(), dim=-1)
                    tok = lp.gather(-1, labels[b, t:u].unsqueeze(-1)).squeeze(-1)
                    tot += tok.sum().item()
                    cnt += (u - t)
                    t = u

                if red == "sum":
                    results[idxs[b]] = float(tot)
                elif red == "sqrtlen":
                    results[idxs[b]] = float(tot / (math.sqrt(cnt)))
                else:
                    results[idxs[b]] = float(tot / max(1, cnt))

            s = e
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if mb == 1 and time_chunk <= 32:
                raise
            if mb > 1:
                mb = max(1, mb // 2)
                print(f"[WARN] OOM: reduce micro_batch → {mb}")
            elif time_chunk > 32:
                time_chunk = max(32, time_chunk // 2)
                print(f"[WARN] OOM: reduce time_chunk → {time_chunk}")

    return results


@torch.no_grad()
def batch_approx_drift_scores(
    tokenizer_cur, cur_model, tokenizer_ref, ref_model, pairs,
    max_input_length=4096, batch_size=128, micro_batch=8, time_chunk=256,
    chat_template=None, *, return_scores=False,
):
    drift, current, lagged = [], [], []

    def score(tokenizer, model, prompts, replies):
        return mean_completion_logprob_batch(
            tokenizer, model, prompts, replies,
            max_input_length=max_input_length, micro_batch=micro_batch,
            time_chunk=time_chunk, chat_template=chat_template,
            reduction="sqrtlen",
        )

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        prompts = [x for x, _ in batch]
        replies = [y for _, y in batch]
        if cur_model is ref_model:
            a = score(tokenizer_cur, cur_model, prompts, replies)
            b = a
        elif cur_model.device != ref_model.device:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f = pool.submit(score, tokenizer_cur, cur_model, prompts, replies)
                g = pool.submit(score, tokenizer_ref, ref_model, prompts, replies)
                a, b = f.result(), g.result()
        else:
            a = score(tokenizer_cur, cur_model, prompts, replies)
            b = score(tokenizer_ref, ref_model, prompts, replies)
        drift.extend((x - y) ** 2 for x, y in zip(a, b))
        if return_scores:
            current.extend(a)
            lagged.extend(b)
    return (drift, current, lagged) if return_scores else drift
