import argparse, yaml, os
from dataclasses import dataclass
from typing import Dict, Any, List, Sequence, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)

from edu.utils import set_seed, read_jsonl

def build_pairs_for_trl(rows: List[Dict[str, Any]], min_pref: float = 0.0) -> Dataset:

    data = []
    lo, hi = (1.0 - min_pref, min_pref) if 0.5 < min_pref < 1.0 else (0.0, 1.0)
    for r in rows:
        p = float(r.get("p_ij", 0.5))

        if 0.5 < min_pref < 1.0 and (lo < p < hi):
            continue

        yi, yj = r["yi"], r["yj"]

        if p >= 0.5:
            chosen, rejected = yi, yj
            p_chosen = p
        else:
            chosen, rejected = yj, yi
            p_chosen = 1.0 - p

        one = {
            "prompt": r["prompt"],
            "chosen": chosen,
            "rejected": rejected,
            "p_chosen": float(max(0.5, min(1.0, p_chosen))),
            "EIG_n": float(r.get("EIG_n", r.get("EIG", 0.0))),
            "D_n": float(r.get("D_n", r.get("D", 0.0))),
            "U": float(r.get("U", 0.0)),
            "weight": float(r.get("weight", 1.0)),
        }
        data.append(one)

    return Dataset.from_list(data)


@dataclass
class PairCollator:
    tokenizer: AutoTokenizer
    max_length: int = 2048
    system_prompt: Optional[str] = None

    def _encode_pair(self, prompt: str, reply: str):
        t = self.tokenizer

        try:
            prefix = t.apply_chat_template(
                (
                    [{"role": "system", "content": self.system_prompt}]
                    if self.system_prompt
                    else []
                )
                + [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prefix = (
                (f"[SYSTEM]\n{self.system_prompt}\n\n" if self.system_prompt else "")
                + f"[USER]\n{prompt}\n\n[ASSISTANT]\n"
            )
        full = prefix + reply
        ids_full = t(full, add_special_tokens=False)["input_ids"]
        ids_prefix = t(prefix, add_special_tokens=False)["input_ids"]
        labels = [-100] * len(ids_prefix) + ids_full[len(ids_prefix):]
        attn = [1] * len(ids_full)
        return ids_full, attn, labels

    def _pad_to_len(self, features: List[Dict[str, List[int]]], target_len: int):
        pad_id = self.tokenizer.pad_token_id
        input_ids, attn, labels = [], [], []
        for f in features:
            cur_len = len(f["input_ids"])
            pad_len = target_len - cur_len
            if pad_len < 0:
                f["input_ids"] = f["input_ids"][:target_len]
                f["attention_mask"] = f["attention_mask"][:target_len]
                f["labels"] = f["labels"][:target_len]
                pad_len = 0
            input_ids.append([pad_id] * pad_len + f["input_ids"])
            attn.append([0] * pad_len + f["attention_mask"])
            labels.append([-100] * pad_len + f["labels"])
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attn, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        chosen_feats, rejected_feats = [], []
        p_chosen, EIG_n, D_n, U, w = [], [], [], [], []
        for ex in batch:
            cid, cam, clb = self._encode_pair(ex["prompt"], ex["chosen"])
            rid, ram, rlb = self._encode_pair(ex["prompt"], ex["rejected"])
            chosen_feats.append({"input_ids": cid, "attention_mask": cam, "labels": clb})
            rejected_feats.append({"input_ids": rid, "attention_mask": ram, "labels": rlb})
            p_chosen.append(float(ex.get("p_chosen", 0.75)))
            EIG_n.append(float(ex.get("EIG_n", 0.0)))
            D_n.append(float(ex.get("D_n", 0.0)))
            U.append(float(ex.get("U", 0.0)))
            w.append(float(ex.get("weight", 1.0)))

        max_len_ch = max(len(f["input_ids"]) for f in chosen_feats)
        max_len_rj = max(len(f["input_ids"]) for f in rejected_feats)
        target_len = min(self.max_length, max(max_len_ch, max_len_rj))
        ch_ids, ch_am, ch_lb = self._pad_to_len(chosen_feats, target_len)
        rj_ids, rj_am, rj_lb = self._pad_to_len(rejected_feats, target_len)

        return {
            "input_ids_chosen": ch_ids,
            "attention_mask_chosen": ch_am,
            "labels_chosen": ch_lb,
            "input_ids_rejected": rj_ids,
            "attention_mask_rejected": rj_am,
            "labels_rejected": rj_lb,
            "p_chosen": torch.tensor(p_chosen, dtype=torch.float),
            "EIG_n": torch.tensor(EIG_n, dtype=torch.float),
            "D_n": torch.tensor(D_n, dtype=torch.float),
            "U": torch.tensor(U, dtype=torch.float),
            "pair_weight": torch.tensor(w, dtype=torch.float),
        }


def sum_logprobs_on_labels(logits: Tensor, input_ids: Tensor, labels: Tensor) -> Tensor:

    logits = logits[:, :-1, :]
    tgt = input_ids[:, 1:]
    mask = labels[:, 1:] != -100
    logp = torch.log_softmax(logits, dim=-1)
    gather = torch.gather(logp, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    gather = gather.masked_fill(~mask, 0.0)
    return gather.sum(dim=1)

class LossPrinter(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and state.is_local_process_zero:
            pairs = []
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    pairs.append(f"{k}={v:.6f}")
                else:
                    try:
                        if hasattr(v, "item"):
                            pairs.append(f"{k}={float(v):.6f}")
                    except Exception:
                        pass
            if pairs:
                print(f"[step {int(state.global_step)}] " + ", ".join(pairs), flush=True)

def _pick_attn_impl():
    try:
        import flash_attn
        return "flash_attention_2"
    except Exception:
        if hasattr(F, "scaled_dot_product_attention"):
            return "sdpa"
        return "eager"

def load_model_no_quant(name: str, move_to: Optional[torch.device] = None):
    attn_impl = _pick_attn_impl()
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    if move_to is not None:
        model.to(move_to)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model

class EDUDPOTrainer(Trainer):


    def __init__(
        self,
        *args,
        ref_model: Optional[AutoModelForCausalLM] = None,
        beta0: float = 0.1,
        edu_cfg: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.ref_model = ref_model
        self.beta0 = float(beta0)

        self.edu = {
            "alpha_E": 0.3,
            "alpha_U": 0.1,
            "alpha_D": 0.2,
            "w_min": 0.5,
            "w_max": 1.5,
            "use_pair_weight": False,
        }
        if edu_cfg:
            self.edu.update(edu_cfg)

        self.global_E_mean: Optional[float] = None
        self.global_D_mean: Optional[float] = None
        self.global_U_mean: Optional[float] = None
        self.global_E_std: Optional[float] = None
        self.global_D_std: Optional[float] = None
        self.global_U_std: Optional[float] = None
        self._init_global_means_and_stds()

        self.global_w_edu_mean: Optional[float] = None
        self._init_global_w_edu_mean()

        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
        except Exception:
            pass

        if self.ref_model is not None:
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

    def _init_global_means_and_stds(self):
        ds = getattr(self, "train_dataset", None)
        if ds is None:
            return

        try:
            cols = ds.column_names
        except Exception:
            return

        def _get_col(name_main: str, name_fallback: Optional[str] = None):
            if name_main in cols:
                return ds[name_main]
            if name_fallback and name_fallback in cols:
                return ds[name_fallback]
            return None

        def _mean_std(vals):
            t = torch.tensor(vals, dtype=torch.float32)
            mean = float(t.mean().item())
            std = float(t.std(unbiased=False).item())
            return mean, std

        E_vals = _get_col("EIG_n", "EIG")
        D_vals = _get_col("D_n", "D")
        U_vals = _get_col("U", "U_n")

        if E_vals is not None and len(E_vals) > 0:
            self.global_E_mean, self.global_E_std = _mean_std(E_vals)
        if D_vals is not None and len(D_vals) > 0:
            self.global_D_mean, self.global_D_std = _mean_std(D_vals)
        if U_vals is not None and len(U_vals) > 0:
            self.global_U_mean, self.global_U_std = _mean_std(U_vals)

        if self.is_local_process_zero():
            def _fmt(x):
                return "nan" if x is None else f"{x:.6f}"
            print(
                f"[EDU] global stats -> "
                f"E_mean={_fmt(self.global_E_mean)}, E_std={_fmt(self.global_E_std)}, "
                f"D_mean={_fmt(self.global_D_mean)}, D_std={_fmt(self.global_D_std)}, "
                f"U_mean={_fmt(self.global_U_mean)}, U_std={_fmt(self.global_U_std)}",
                flush=True,
            )

    def _init_global_w_edu_mean(self):

        ds = getattr(self, "train_dataset", None)
        if ds is None:
            return

        try:
            cols = ds.column_names
        except Exception:
            return

        def _get_col(name_main: str, name_fallback: Optional[str] = None):
            if name_main in cols:
                return ds[name_main]
            if name_fallback and name_fallback in cols:
                return ds[name_fallback]
            return None

        if (self.global_E_mean is None) or (self.global_D_mean is None) or (self.global_U_mean is None):
            return
        if (self.global_E_std is None) or (self.global_D_std is None) or (self.global_U_std is None):
            return

        E_vals = _get_col("EIG_n", "EIG")
        D_vals = _get_col("D_n", "D")
        U_vals = _get_col("U", "U_n")
        if (E_vals is None) or (D_vals is None) or (U_vals is None) or len(E_vals) == 0:
            return

        aE = float(self.edu.get("alpha_E", 0.3))
        aU = float(self.edu.get("alpha_U", 0.1))
        aD = float(self.edu.get("alpha_D", 0.2))
        w_min = float(self.edu.get("w_min", 0.5))
        w_max = float(self.edu.get("w_max", 1.5))

        eps = 1e-6

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            import torch.distributed as dist

            rank = dist.get_rank()
            backend = dist.get_backend()

            if backend == "nccl":
                dev = torch.device("cuda", torch.cuda.current_device())
            else:
                dev = torch.device("cpu")

            if rank == 0:

                E_t = torch.tensor(E_vals, dtype=torch.float32)
                D_t = torch.tensor(D_vals, dtype=torch.float32)
                U_t = torch.tensor(U_vals, dtype=torch.float32)

                E_mean = torch.tensor(self.global_E_mean, dtype=torch.float32)
                D_mean = torch.tensor(self.global_D_mean, dtype=torch.float32)
                U_mean = torch.tensor(self.global_U_mean, dtype=torch.float32)
                E_std  = torch.tensor(self.global_E_std, dtype=torch.float32).clamp_min(eps)
                D_std  = torch.tensor(self.global_D_std, dtype=torch.float32).clamp_min(eps)
                U_std  = torch.tensor(self.global_U_std, dtype=torch.float32).clamp_min(eps)

                zE = (E_t - E_mean) / (E_std + eps)
                zD = (D_t - D_mean) / (D_std + eps)
                zU = (U_t - U_mean) / (U_std + eps)

                w_raw = 1.0 + aE * zE - aU * zU - aD * zD
                w_edu = torch.clamp(w_raw, w_min, w_max)
                w_mean_val = float(w_edu.mean().clamp_min(1e-8).item())

                w_mean = torch.tensor(w_mean_val, device=dev, dtype=torch.float32)
            else:
                w_mean = torch.zeros((), device=dev, dtype=torch.float32)

            dist.broadcast(w_mean, src=0)
            self.global_w_edu_mean = float(w_mean.item())
        else:
            E_t = torch.tensor(E_vals, dtype=torch.float32)
            D_t = torch.tensor(D_vals, dtype=torch.float32)
            U_t = torch.tensor(U_vals, dtype=torch.float32)

            E_mean = torch.tensor(self.global_E_mean, dtype=torch.float32)
            D_mean = torch.tensor(self.global_D_mean, dtype=torch.float32)
            U_mean = torch.tensor(self.global_U_mean, dtype=torch.float32)
            E_std  = torch.tensor(self.global_E_std, dtype=torch.float32).clamp_min(eps)
            D_std  = torch.tensor(self.global_D_std, dtype=torch.float32).clamp_min(eps)
            U_std  = torch.tensor(self.global_U_std, dtype=torch.float32).clamp_min(eps)

            zE = (E_t - E_mean) / (E_std + eps)
            zD = (D_t - D_mean) / (D_std + eps)
            zU = (U_t - U_mean) / (U_std + eps)

            w_raw = 1.0 + aE * zE - aU * zU - aD * zD
            w_edu = torch.clamp(w_raw, w_min, w_max)
            w_mean = w_edu.mean().clamp_min(1e-8)
            self.global_w_edu_mean = float(w_mean.item())

        if self.is_local_process_zero() and (self.global_w_edu_mean is not None):
            print(f"[EDU] global w_edu_mean={self.global_w_edu_mean:.6f} (for normalization)", flush=True)

    @staticmethod
    def _to_float(x) -> float:
        if isinstance(x, (int, float)):
            return float(x)
        if torch.is_tensor(x):
            return float(x.detach().mean().item())
        return float(x)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
        **kwargs,
    ):

        ch_ids: Tensor = inputs["input_ids_chosen"]
        ch_am: Tensor = inputs["attention_mask_chosen"]
        ch_lb: Tensor = inputs["labels_chosen"]

        rj_ids: Tensor = inputs["input_ids_rejected"]
        rj_am: Tensor = inputs["attention_mask_rejected"]
        rj_lb: Tensor = inputs["labels_rejected"]

        E: Tensor = inputs["EIG_n"]
        D: Tensor = inputs["D_n"]
        U: Tensor = inputs["U"]
        w_raw_in: Tensor = inputs.get("pair_weight", torch.ones_like(E))


        cat_ids = torch.cat([ch_ids, rj_ids], dim=0)
        cat_am = torch.cat([ch_am, rj_am], dim=0)

        out = model(input_ids=cat_ids, attention_mask=cat_am, use_cache=False)
        B = ch_ids.size(0)
        logits_ch = out.logits[:B]
        logits_rj = out.logits[B:]

        lp_c = sum_logprobs_on_labels(logits_ch, ch_ids, ch_lb)
        lp_r = sum_logprobs_on_labels(logits_rj, rj_ids, rj_lb)
        margin_theta = lp_c - lp_r

        with torch.no_grad():
            ref_out = self.ref_model(input_ids=cat_ids, attention_mask=cat_am, use_cache=False)
            ref_logits_ch = ref_out.logits[:B]
            ref_logits_rj = ref_out.logits[B:]
            lp_ref_c = sum_logprobs_on_labels(ref_logits_ch, ch_ids, ch_lb)
            lp_ref_r = sum_logprobs_on_labels(ref_logits_rj, rj_ids, rj_lb)
            margin_ref = lp_ref_c - lp_ref_r

        margin_dpo = margin_theta - margin_ref


        logits_main = self.beta0 * margin_dpo
        loss_pref_i = F.binary_cross_entropy_with_logits(
            logits_main, torch.ones_like(logits_main), reduction="none"
        )

        eps = 1e-6
        if self.global_E_mean is not None:
            E_mean = torch.as_tensor(self.global_E_mean, device=E.device, dtype=E.dtype)
        else:
            E_mean = E.mean()
        if self.global_D_mean is not None:
            D_mean = torch.as_tensor(self.global_D_mean, device=D.device, dtype=D.dtype)
        else:
            D_mean = D.mean()
        if self.global_U_mean is not None:
            U_mean = torch.as_tensor(self.global_U_mean, device=U.device, dtype=U.dtype)
        else:
            U_mean = U.mean()


        if self.global_E_std is not None:
            E_std = torch.as_tensor(self.global_E_std, device=E.device, dtype=E.dtype).clamp_min(eps)
        else:
            E_std = E.std(unbiased=False).clamp_min(eps)
        if self.global_D_std is not None:
            D_std = torch.as_tensor(self.global_D_std, device=D.device, dtype=D.dtype).clamp_min(eps)
        else:
            D_std = D.std(unbiased=False).clamp_min(eps)
        if self.global_U_std is not None:
            U_std = torch.as_tensor(self.global_U_std, device=U.device, dtype=U.dtype).clamp_min(eps)
        else:
            U_std = U.std(unbiased=False).clamp_min(eps)

        zE = (E - E_mean) / (E_std + eps)
        zD = (D - D_mean) / (D_std + eps)
        zU = (U - U_mean) / (U_std + eps)

        aE = float(self.edu.get("alpha_E", 0.3))
        aU = float(self.edu.get("alpha_U", 0.1))
        aD = float(self.edu.get("alpha_D", 0.2))
        w_min = float(self.edu.get("w_min", 0.5))
        w_max = float(self.edu.get("w_max", 1.5))

        w_raw = 1.0 + aE * zE - aU * zU - aD * zD
        w_edu = torch.clamp(w_raw, w_min, w_max)

        if self.global_w_edu_mean is not None:
            w_mean = torch.as_tensor(self.global_w_edu_mean, device=w_edu.device, dtype=w_edu.dtype).clamp_min(1e-8)
        else:
            w_mean = w_edu.mean().clamp_min(1e-8)
        w_edu = w_edu / w_mean

        if bool(self.edu.get("use_pair_weight", False)):
            mean_wr = w_raw_in.mean().clamp_min(1e-8)
            w_total = w_edu * (w_raw_in / mean_wr)
        else:
            w_total = w_edu

        loss_pref = (w_total * loss_pref_i).mean()
        loss = loss_pref

        with torch.no_grad():
            p_model = torch.sigmoid(logits_main)
            gstep = 0 if (self.state is None or self.state.global_step is None) else int(self.state.global_step)
            w_edu_mean = w_edu.mean()


            global_w_mean = float(self.global_w_edu_mean) if (self.global_w_edu_mean is not None) else float("nan")

            logs = {
                "loss/pref": self._to_float(loss_pref),
                "loss/total": self._to_float(loss),
                "stats/margin_theta": self._to_float(margin_theta.mean()),
                "stats/margin_ref": self._to_float(margin_ref.mean()),
                "stats/margin_dpo": self._to_float(margin_dpo.mean()),
                "stats/p_model": self._to_float(p_model.mean()),
                "stats/w_edu_mean": self._to_float(w_edu_mean),

                "stats/global_w_edu_mean": global_w_mean,
            }
            self.log(logs)

            if self.is_local_process_zero():
                print(
                    f"[EDU] step {gstep} w_edu_mean={float(w_edu_mean):.6f}, "
                    f"global_w_edu_mean={global_w_mean:.6f}",
                    flush=True,
                )

        if return_outputs:
            return loss, {
                "loss_pref": loss_pref,
                "loss_total": loss,
            }
        return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prefs", required=True)
    ap.add_argument("--save-dir", required=False)
    ap.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(cfg.get("seed", 42))

    save_dir = args.save_dir or cfg["train"].get("output_dir", "ckpts/round1_EDU_DPO")
    os.makedirs(save_dir, exist_ok=True)

    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    if torch.cuda.is_available():
        local_rank = max(0, local_rank)
        torch.cuda.set_device(local_rank)
        local_device = torch.device("cuda", local_rank)
    else:
        local_device = torch.device("cpu")

    tok = AutoTokenizer.from_pretrained(cfg["current_model"], use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = load_model_no_quant(cfg["current_model"], move_to=None)

    kl_ref_path = cfg.get("dpo_ref_model") or cfg["current_model"]
    ref_model = load_model_no_quant(kl_ref_path, move_to=local_device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)


    rows = read_jsonl(args.prefs)
    min_pref = float(cfg["active"]["min_pref"])
    if not rows:
        raise ValueError("No pairs retained for training.")
    ds = build_pairs_for_trl(rows, min_pref=min_pref)
    print(f"[EDU-DPO] loaded {len(ds)} pairs from {args.prefs}")

    want_bf16 = bool(cfg["train"].get("bf16", True))
    use_bf16 = want_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = (not use_bf16) and torch.cuda.is_available()

    lr = float(cfg["train"].get("learning_rate", 5e-6))
    logging_steps = int(cfg["train"].get("logging_steps", 20))
    save_steps = int(cfg["train"].get("save_steps", 400))
    save_strategy = cfg["train"].get("save_strategy", "steps")
    save_total_limit = int(cfg["train"].get("save_total_limit", 5))

    targs = TrainingArguments(
        output_dir=save_dir,
        seed=int(cfg.get("seed", 42)),
        data_seed=int(cfg.get("seed", 42)),
        per_device_train_batch_size=cfg["train"].get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=cfg["train"].get("gradient_accumulation_steps", 16),
        learning_rate=lr,
        num_train_epochs=cfg["train"].get("num_train_epochs", 1),
        max_steps=cfg["train"].get("max_steps", 1600),
        logging_steps=logging_steps,
        save_strategy=save_strategy,
        save_steps=save_steps if save_strategy == "steps" else None,
        save_total_limit=save_total_limit,
        bf16=use_bf16,
        fp16=use_fp16,
        remove_unused_columns=False,
        deepspeed=cfg["train"].get("deepspeed", None),
        report_to=cfg["train"].get("report_to", ["tensorboard"]),
        logging_dir=os.path.join(save_dir, "tb"),
        optim=cfg["train"].get("optim", "adamw_torch_fused"),
        logging_strategy="steps",
        logging_first_step=True,
        disable_tqdm=False,
        gradient_checkpointing=True,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        save_safetensors=True,
        max_grad_norm=1.0,
    )

    max_len = int(cfg["train"].get("max_length", 3072))
    prompt_cfg = cfg.get("prompt", {})
    collator = PairCollator(
        tokenizer=tok,
        max_length=max_len,
        system_prompt=prompt_cfg.get("system_prompt"),
    )

    edu_cfg = cfg.get("edu", {}) or {}
    beta0 = float(cfg["train"].get("dpo_beta", 0.1))

    trainer = EDUDPOTrainer(
        model=model,
        args=targs,
        data_collator=collator,
        train_dataset=ds,
        processing_class=tok,
        ref_model=ref_model,
        beta0=beta0,
        edu_cfg=edu_cfg,
        callbacks=[LossPrinter()],
    )

    trainer.train()
    trainer.save_model(save_dir)
    if trainer.is_world_process_zero():
        tok.save_pretrained(save_dir)

    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            print(f"[EDU-DPO] saved model to {save_dir}")
    else:
        print(f"[EDU-DPO] saved model to {save_dir}")

if __name__ == "__main__":
    main()
