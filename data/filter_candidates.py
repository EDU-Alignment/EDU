

import json
import os
import argparse
from typing import List, Dict, Any

import yaml
from transformers import AutoTokenizer


MAX_TOKENS = 510


def count_tokens(text: str, tokenizer: AutoTokenizer) -> int:

    if not text:
        return 0
    enc = tokenizer(text, add_special_tokens=False)
    return len(enc["input_ids"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config-edu-dpo.yaml",
    )
    parser.add_argument(
        "--in-path",
        type=str,
        default="runs/candidates_round3.jsonl",
    )
    parser.add_argument(
        "--out-path",
        type=str,
        default="runs/candidates_round3.filtered.jsonl",
    )
    args = parser.parse_args()


    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    model_path = cfg["current_model"]

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    in_path = args.in_path
    out_path = args.out_path


    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)


    row_stats = {
        "rows_total": 0,
        "rows_json_error": 0,
        "rows_no_cands_field": 0,
        "rows_dropped_over_maxtokens": 0,  
        "rows_dropped_no_valid": 0,      
        "rows_kept": 0,
    }

    cand_stats = {
        "cand_total": 0,            
        "cand_non_dict": 0,         
        "cand_non_str": 0,         
        "cand_empty": 0,            
        "cand_over_max_tokens": 0,  
        "cand_pass_basic": 0,       
        "cand_in_final_rows": 0,    
    }

    with open(in_path, "r", encoding="utf-8") as fin, open(
        out_path, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue

            row_stats["rows_total"] += 1

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                row_stats["rows_json_error"] += 1
                continue

            cands = obj.get("candidates", [])
            if not isinstance(cands, list):
                row_stats["rows_no_cands_field"] += 1
                continue

            cand_stats["cand_total"] += len(cands)

            row_has_over_max = False
            cleaned_cands: List[Dict[str, Any]] = []

            for c in cands:
                if not isinstance(c, dict):
                    cand_stats["cand_non_dict"] += 1
                    continue

                text = c.get("text", "")
                if not isinstance(text, str):
                    cand_stats["cand_non_str"] += 1
                    continue

                text = text.strip()
                if not text:
                    cand_stats["cand_empty"] += 1
                    continue

                cand_stats["cand_pass_basic"] += 1

                tok_len = count_tokens(text, tokenizer)
                if tok_len > MAX_TOKENS:
                    cand_stats["cand_over_max_tokens"] += 1
                    row_has_over_max = True

                    break

                new_c = dict(c)
                new_c["text"] = text
                cleaned_cands.append(new_c)
            if row_has_over_max:
                row_stats["rows_dropped_over_maxtokens"] += 1
                continue


            if not cleaned_cands:
                row_stats["rows_dropped_no_valid"] += 1
                continue

    
            row_stats["rows_kept"] += 1
            cand_stats["cand_in_final_rows"] += len(cleaned_cands)

            obj["candidates"] = cleaned_cands
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

   


if __name__ == "__main__":
    main()
