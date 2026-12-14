import argparse
import json
import os
import random

from datasets import load_dataset


def dump_jsonl(rows, path):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prompt_word_count(text: str) -> int:
    return len(text.strip().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num", type=int, default=60000)
    ap.add_argument("--source_limit", type=int, default=120000)
    ap.add_argument("--local_jsonl", nargs="*", default=[])
    args = ap.parse_args()

    max_words = 800
    rows = []

    ds = load_dataset("Open-Orca/OpenOrca", split=f"train[:{args.source_limit}]")
    for i, r in enumerate(ds):
        p = r.get("inputs") or r.get("question") or r.get("system_prompt")
        if p and len(p) > 6:
            p = p.strip()
            if prompt_word_count(p) < max_words:
                rows.append({"id": f"openorca_{i}", "prompt": p})

    for path in args.local_jsonl:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                p = obj.get("prompt")
                if p and len(p) > 6:
                    p = p.strip()
                    if prompt_word_count(p) < max_words:
                        rows.append(
                            {
                                "id": obj.get("id", f"local_{len(rows)}"),
                                "prompt": p,
                            }
                        )

    seen = set()
    uniq = []
    for r in rows:
        key = r["prompt"].strip()
        if key not in seen:
            seen.add(key)
            uniq.append(r)

    random.seed(args.seed)
    random.shuffle(uniq)

    if len(uniq) < args.num:
        raise ValueError(
            f"Only collected {len(uniq)} unique prompts, fewer than requested {args.num}. "
            f"Try increasing --source_limit or adding --local_jsonl."
        )

    uniq = uniq[: args.num]
    dump_jsonl(uniq, args.out)
    print(f"wrote {len(uniq)} prompts to {args.out}")


if __name__ == "__main__":
    main()
