import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, yaml, itertools, json, math
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
from collections import defaultdict
import torch

_USE_LLM_BLENDER = True
try:
    from llm_blender.pair_ranker.pairrm import DebertaV2PairRM
except Exception:
    DebertaV2PairRM = None
    _USE_LLM_BLENDER = False

from transformers import AutoTokenizer, AutoModelForSequenceClassification

SOURCE_PREFIX = "<|source|>"
CAND1_PREFIX = "<|candidate1|>"
CAND2_PREFIX = "<|candidate2|>"


def read_jsonl(p: str):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def write_jsonl(p: str, rows):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_text(x: str) -> str:

    if not isinstance(x, str):
        return ""
    return x.strip()


def is_ref_candidate(cand: Dict[str, Any]) -> bool:

    return str(cand.get("agent", "")).lower() == "ref"


def stat_key_from_meta(cand_meta: Dict[str, Any]) -> str:
    agent = str(cand_meta.get("agent", "unknown"))
    prof = cand_meta.get("prof", None)
    if prof is None:
        return agent
    try:

        prof_int = int(prof)
        return f"{agent}_p{prof_int}"
    except Exception:
        return f"{agent}_p{prof}"


class PairRMRunner:
    def __init__(
        self,
        model_name_or_path: str,
        device: str = "auto",
        total_max_length: int = 2048,
        source_max_length: int = 1224,
        dtype: str = "auto",
        use_amp: bool = True,
    ):
        self.model_path = model_name_or_path
        self.total_max_length = total_max_length
        self.source_max_length = source_max_length
        self.use_amp = use_amp and torch.cuda.is_available()

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if dtype == "auto":
            if torch.cuda.is_available():
                self.torch_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
            else:
                self.torch_dtype = torch.float32
        else:
            self.torch_dtype = getattr(torch, dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, use_fast=True, trust_remote_code=True
        )

        if _USE_LLM_BLENDER and DebertaV2PairRM is not None:
            self.model = DebertaV2PairRM.from_pretrained(self.model_path).eval()
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path, trust_remote_code=True
            ).eval()

        torch.backends.cuda.matmul.allow_tf32 = True
        if self.device.startswith("cuda"):
            self.model.to(self.device, dtype=self.torch_dtype)
        else:
            self.model.to(self.device)

    def _tokenize_pairs(
        self, sources: List[str], candA: List[str], candB: List[str]
    ):
        assert len(sources) == len(candA) == len(candB)
        ids = []
        max_len = self.total_max_length
        S_MAX = self.source_max_length
        enc = self.tokenizer

        for s, a, b in zip(sources, candA, candB):
            s_ids = enc.encode(SOURCE_PREFIX + s, max_length=S_MAX, truncation=True)
            cand_max = max((max_len - len(s_ids)) // 2, 8)
            a_ids = enc.encode(CAND1_PREFIX + a, max_length=cand_max, truncation=True)
            b_ids = enc.encode(CAND2_PREFIX + b, max_length=cand_max, truncation=True)
            ids.append(s_ids + a_ids + b_ids)

        batch = enc.pad(
            {"input_ids": ids},
            return_tensors="pt",
            padding="max_length",
            max_length=max_len,
        )
        return {k: v.to(self.model.device) for k, v in batch.items()}

    @torch.no_grad()
    def prob_pref_batch(
        self,
        prompts: List[str],
        yi_list: List[str],
        yj_list: List[str],
        micro_bs: int = 8,
    ) -> Tuple[List[float], List[float]]:
        ps_all, Hs_all = [], []
        n = len(prompts)

        if self.use_amp and self.model.device.type == "cuda":
            amp_ctx = torch.cuda.amp.autocast()
        else:
            amp_ctx = torch.autocast("cpu", enabled=False)

        with amp_ctx:
            for st in tqdm(range(0, n, micro_bs), desc="pairrm"):
                ed = min(n, st + micro_bs)
                inputs = self._tokenize_pairs(
                    prompts[st:ed], yi_list[st:ed], yj_list[st:ed]
                )
                outputs = self.model(**inputs)
                logits = outputs.logits
                if logits.dim() == 2 and logits.size(-1) == 2:
                    p = torch.softmax(logits.float(), dim=-1)[:, 1]
                else:
                    p = torch.sigmoid(logits.reshape(-1).float())
                p = p.clamp(1e-7, 1 - 1e-7)
                H = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
                ps_all.extend(p.tolist())
                Hs_all.extend(H.tolist())
        return ps_all, Hs_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    jcfg = cfg["judge"]

    model_path = jcfg["pairrm_model"]
    device = jcfg.get("pairrm_device", "auto")
    total_max_len = int(jcfg.get("pairrm_max_length", 2048))
    source_max_len = int(jcfg.get("pairrm_source_max_length", 1224))
    micro_bs = args.micro_batch or int(jcfg.get("pairrm_micro_batch", 8))
    bs = args.batch_size or int(jcfg.get("batch_size", 512))
    trunc_chars = int(jcfg.get("answer_trunc_chars", 1800))

    print(f"[PairRM] model: {model_path}")
    print(
        f"[PairRM] device: {device}, total_max_len={total_max_len}, "
        f"source_max_len={source_max_len}, micro_bs={micro_bs}"
    )

    pairrm = PairRMRunner(
        model_name_or_path=model_path,
        device=device,
        total_max_length=total_max_len,
        source_max_length=source_max_len,
        dtype="auto",
        use_amp=True,
    )

    data = read_jsonl(args.cands)


    stats: Dict[Any, Dict[str, Any]] = {}

    batch_prompts, batch_yi, batch_yj, meta = [], [], [], []

    for item in tqdm(data, desc="prep-pairs", dynamic_ncols=True):
        prompt = item["prompt"]
        cands = item["candidates"]


        for (i, ci), (j, cj) in itertools.combinations(enumerate(cands), 2):
            yi = clean_text(ci["text"])[:trunc_chars]
            yj = clean_text(cj["text"])[:trunc_chars]
            if not yi or not yj:
                continue

            batch_prompts.append(prompt)
            batch_yi.append(yi)
            batch_yj.append(yj)

            meta.append((item["id"], prompt, i, j, yi, yj, ci, cj))

            if len(batch_prompts) >= bs:
                ps, Hs = pairrm.prob_pref_batch(
                    batch_prompts, batch_yi, batch_yj, micro_bs=micro_bs
                )

                for k, p in enumerate(ps):
                    (
                        rid,
                        pr,
                        i_idx,
                        j_idx,
                        yi_s,
                        yj_s,
                        ci_meta,
                        cj_meta,
                    ) = meta[k]

                    info = stats.setdefault(
                        rid,
                        {
                            "prompt": pr,
                            "scores": defaultdict(float),
                            "cands": {},
                            "meta": {},
                            "pairs": [],
                        },
                    )


                    if i_idx not in info["cands"]:
                        info["cands"][i_idx] = yi_s
                        info["meta"][i_idx] = ci_meta
                    if j_idx not in info["cands"]:
                        info["cands"][j_idx] = yj_s
                        info["meta"][j_idx] = cj_meta

                    info["pairs"].append(
                        {
                            "i": i_idx,
                            "j": j_idx,
                            "yi": yi_s,
                            "yj": yj_s,
                            "p_ij": float(p),
                            "entropy": float(Hs[k]),
                        }
                    )

                    s_ij = math.log(p / (1.0 - p))
                    info["scores"][i_idx] += s_ij
                    info["scores"][j_idx] -= s_ij

                batch_prompts, batch_yi, batch_yj, meta = [], [], [], []

    if batch_prompts:
        ps, Hs = pairrm.prob_pref_batch(
            batch_prompts, batch_yi, batch_yj, micro_bs=micro_bs
        )
        for k, p in enumerate(ps):
            (
                rid,
                pr,
                i_idx,
                j_idx,
                yi_s,
                yj_s,
                ci_meta,
                cj_meta,
            ) = meta[k]

            info = stats.setdefault(
                rid,
                {
                    "prompt": pr,
                    "scores": defaultdict(float),
                    "cands": {},
                    "meta": {},
                    "pairs": [],
                },
            )

            if i_idx not in info["cands"]:
                info["cands"][i_idx] = yi_s
                info["meta"][i_idx] = ci_meta
            if j_idx not in info["cands"]:
                info["cands"][j_idx] = yj_s
                info["meta"][j_idx] = cj_meta

            info["pairs"].append(
                {
                    "i": i_idx,
                    "j": j_idx,
                    "yi": yi_s,
                    "yj": yj_s,
                    "p_ij": float(p),
                    "entropy": float(Hs[k]),
                }
            )

            s_ij = math.log(p / (1.0 - p))
            info["scores"][i_idx] += s_ij
            info["scores"][j_idx] -= s_ij


    final_rows = []
    total_prompts = 0
    ref_win_prompts = 0
    conflict_dropped = 0
    same_text_dropped = 0


    agent_stats = defaultdict(lambda: {"win": 0, "lose": 0})
    profile_stats = defaultdict(lambda: {"win": 0, "lose": 0})

    EPS = 1e-6

    for rid, info in tqdm(stats.items(), desc="select-best-pair", dynamic_ncols=True):
        prompt = info["prompt"]
        cands = info["cands"]
        scores = info["scores"]
        pairs = info["pairs"]
        meta_map = info.get("meta", {})

        if len(cands) < 2:
            continue

        total_prompts += 1

        all_idx = sorted(cands.keys())
        for idx in all_idx:
            scores.setdefault(idx, 0.0)

        best_idx = max(all_idx, key=lambda x: scores[x])
        worst_idx = min(all_idx, key=lambda x: scores[x])


        winner_meta = meta_map.get(best_idx, {})
        loser_meta = meta_map.get(worst_idx, {})

        winner_is_ref = is_ref_candidate(winner_meta)
        if winner_is_ref:
            ref_win_prompts += 1


        chosen = None
        for pr in pairs:
            i_idx = pr["i"]
            j_idx = pr["j"]
            if i_idx == best_idx and j_idx == worst_idx:

                chosen = {
                    "i": best_idx,
                    "j": worst_idx,
                    "yi": pr["yi"],
                    "yj": pr["yj"],
                    "p_ij": pr["p_ij"],
                    "entropy": pr["entropy"],
                }
                break
            elif i_idx == worst_idx and j_idx == best_idx:

                chosen = {
                    "i": best_idx,
                    "j": worst_idx,
                    "yi": pr["yj"],
                    "yj": pr["yi"],
                    "p_ij": 1.0 - pr["p_ij"],
                    "entropy": pr["entropy"],
                }
                break

        if chosen is None:

            continue


        if chosen["yi"].strip() == chosen["yj"].strip():
            same_text_dropped += 1
            continue


        p_win = float(chosen["p_ij"])
        if p_win + EPS < 0.5:
            conflict_dropped += 1
            continue


        win_agent = str(winner_meta.get("agent", "unknown"))
        lose_agent = str(loser_meta.get("agent", "unknown"))

        agent_stats[win_agent]["win"] += 1
        agent_stats[lose_agent]["lose"] += 1

        win_profile_key = stat_key_from_meta(winner_meta)
        lose_profile_key = stat_key_from_meta(loser_meta)
        profile_stats[win_profile_key]["win"] += 1
        profile_stats[lose_profile_key]["lose"] += 1

        final_rows.append(
            {
                "id": rid,
                "prompt": prompt,
                "i": chosen["i"],
                "j": chosen["j"],
                "yi": chosen["yi"],
                "yj": chosen["yj"],
                "p_ij": float(chosen["p_ij"]),
                "entropy": float(chosen["entropy"]),

                "score_i": float(scores[best_idx]),
                "score_j": float(scores[worst_idx]),
                "winner_is_ref": bool(winner_is_ref),
                "winner_agent": winner_meta.get("agent", None),
            }
        )

    write_jsonl(args.out, final_rows)
    print(f"[PairRM] wrote {len(final_rows)} winner/loser pairs to {args.out}")


    print(f"[PairRM] prompts with at least 2 candidates: {total_prompts}")
    print(
        f"[PairRM] prompts whose chosen winner comes from REF: "
        f"{ref_win_prompts} / {total_prompts} "
        f"({(ref_win_prompts / max(1, total_prompts)):.2%})"
    )

    print(
        f"[PairRM] prompts dropped because yi==yj (same text): "
        f"{same_text_dropped} / {total_prompts} "
        f"({(same_text_dropped / max(1, total_prompts)):.2%})"
    )

    print(
        f"[PairRM] prompts dropped because p(winner>loser) < 0.5: "
        f"{conflict_dropped} / {total_prompts} "
        f"({(conflict_dropped / max(1, total_prompts)):.2%})"
    )


    print("\n[PairRM] Agent-level win/lose stats:")
    for agent, st in agent_stats.items():
        print(f"  - {agent}: win={st['win']}, lose={st['lose']}")

    print("\n[PairRM] (agent, prof) level win/lose stats:")
    for key in sorted(profile_stats.keys()):
        st = profile_stats[key]
        print(f"  - {key}: win={st['win']}, lose={st['lose']}")


if __name__ == "__main__":
    main()
