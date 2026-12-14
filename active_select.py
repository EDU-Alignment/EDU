import argparse
import math

import numpy as np
import torch
import yaml
from tqdm import tqdm

from utils import batch_approx_drift_scores, load_lm, read_jsonl, set_seed, write_jsonl


def _entropy_from_prob(p):
    p = min(1.0 - 1e-8, max(1e-8, p))
    return -p * math.log(p) - (1.0 - p) * math.log(1.0 - p)


def pair_signals(chosen, rejected, tau, drift_lambda):
    d1, cur_i, lag_i = chosen
    d2, cur_j, lag_j = rejected

    def probability(margin):
        z = min(60.0, max(-60.0, margin / tau))
        return 1.0 / (1.0 + math.exp(-z))

    pc = probability(cur_i - cur_j)
    pl = probability(lag_i - lag_j)
    H = _entropy_from_prob
    E = H(0.5 * (pc + pl)) - 0.5 * (H(pc) + H(pl))
    D = max(d1, drift_lambda * d2)
    U = 0.5 * ((1.0 - abs(2.0 * pc - 1.0)) + (1.0 - abs(2.0 * pl - 1.0)))
    return E, D, U


def percentile_mask(signals, low=2, high=98):
    if not 0 <= low < high <= 100:
        raise ValueError("Expected 0 <= low < high <= 100.")
    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected finite E, D, U triples.")
    keep = np.ones(len(values), dtype=bool)
    for name, col in zip("EDU", values.T):
        if np.ptp(col) == 0:
            continue
        lo, hi = np.percentile(col, [low, high])
        keep &= (col >= lo) & (col <= hi)
        print(f"{name} [{low:g}%, {high:g}%] = [{lo:.6g}, {hi:.6g}]")
    return keep


def eligible_pairs(rows, threshold):
    for row in rows:
        p = float(row["p_ij"])
        if not 0 <= p <= 1:
            raise ValueError("Invalid PairRM probability")
        if max(p, 1 - p) < threshold or row["yi"].strip() == row["yj"].strip():
            continue
        row = {key: row[key] for key in ("id", "prompt", "yi", "yj")}
        if p < 0.5:
            row["yi"], row["yj"] = row["yj"], row["yi"]
            p = 1 - p
        yield dict(row, p_ij=p)


def select(cfg, rows, round_index, batch_size=None):
    active = cfg["active"]
    tau = float(active.get("pref_calib_tau", 1.5))
    drift_lambda = float(active.get("drift_lambda", 0.5))
    bs = int(batch_size or active.get("batch_size", 128))
    if not (tau > 0 and drift_lambda >= 0 and bs > 0):
        raise ValueError("Check the temperature, drift_lambda, and batch size.")
    current = cfg["current_model"]
    lagged = cfg.get("ref_model", current)
    if (round_index == 1) != (current == lagged):
        raise ValueError("Only round 1 should share the current and lagged checkpoint.")
    rows = list(eligible_pairs(rows, float(active["min_pref"])))
    if not rows:
        raise ValueError("No preference pairs passed the common filter.")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = load_lm(current, device=device, prefer_device_map=False)
    if round_index == 1:
        tok_lag, model_lag = tok, model
    else:
        lag_device = "cuda:1" if torch.cuda.device_count() >= 2 else device
        tok_lag, model_lag = load_lm(lagged, device=lag_device, prefer_device_map=False)

    signals = []
    for start in tqdm(range(0, len(rows), bs), desc="Scoring EDU"):
        chunk = rows[start:start + bs]
        completions = [(r["prompt"], r[key]) for r in chunk for key in ("yi", "yj")]
        d, cur, lag = batch_approx_drift_scores(
            tok, model, tok_lag, model_lag, completions,
            max_input_length=int(active["max_input_length"]), batch_size=bs,
            chat_template=cfg["prompt"], return_scores=True,
        )
        for i in range(0, len(completions), 2):
            signals.append(pair_signals(
                (d[i], cur[i], lag[i]), (d[i+1], cur[i+1], lag[i+1]), tau, drift_lambda
            ))

    mask = percentile_mask(
        signals, float(active.get("raw_clip_low_percentile", 2)),
        float(active.get("raw_clip_high_percentile", 98)),
    )
    kept = []
    for row, (E, D, U), keep in zip(rows, signals, mask):
        if keep:
            kept.append(dict(row, EIG=E, D=D, U=U))
    if not kept:
        raise ValueError("No preference pairs passed EDU filtering.")
    print(f"Round {round_index}: retained {len(kept)}/{len(rows)} pairs.")
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prefs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--round-index", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed", 42))
    round_index = args.round_index or cfg.get("round_index", 1)
    selected = select(cfg, read_jsonl(args.prefs), round_index, args.batch_size)
    write_jsonl(args.out, selected)


if __name__ == "__main__":
    main()
