import argparse
import json
import os
import random


def read_jsonl(path):
    return [json.loads(line) for line in open(path, "r", encoding="utf-8")]


def write_jsonl(path, rows):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--shard_size", type=int, default=20000)
    ap.add_argument("--test_size", type=int, default=0)
    ap.add_argument("--out_a", default="runs/prompts/shard_a.jsonl")
    ap.add_argument("--out_b", default="runs/prompts/shard_b.jsonl")
    ap.add_argument("--out_c", default="runs/prompts/shard_c.jsonl")
    ap.add_argument("--out_test", default="runs/prompts/test_prompts.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = read_jsonl(args.infile)
    random.seed(args.seed)
    random.shuffle(rows)

    need = args.test_size + args.shard_size * 3
    if len(rows) < need:
        raise ValueError(f"Need at least {need} rows, got {len(rows)}")

    test = rows[: args.test_size]
    a_start = args.test_size
    b_start = a_start + args.shard_size
    c_start = b_start + args.shard_size

    a = rows[a_start:b_start]
    b = rows[b_start:c_start]
    c = rows[c_start : c_start + args.shard_size]

    write_jsonl(args.out_a, [{"id": r["id"], "prompt": r["prompt"]} for r in a])
    write_jsonl(args.out_b, [{"id": r["id"], "prompt": r["prompt"]} for r in b])
    write_jsonl(args.out_c, [{"id": r["id"], "prompt": r["prompt"]} for r in c])

    if args.test_size > 0:
        write_jsonl(
            args.out_test, [{"id": r["id"], "prompt": r["prompt"]} for r in test]
        )

    print(f"Wrote test={len(test)}, A={len(a)}, B={len(b)}, C={len(c)}")
