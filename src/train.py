"""Training loop with fixed seeds, JSONL metric logging and checkpoint/resume.

Usage:  python -m src.train --config configs/main/g1_elementwise.yaml --seed 0 [--out runs] [--set key=value ...]
A run directory runs/<name>_s<seed>/ holds config.json, metrics.jsonl, ckpt.pt, final.json.
Re-running the same command resumes from ckpt.pt; a finished run (final.json present) is skipped.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from .config import load_config
from .model import GPT, ModelConfig


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_tokens(data_dir, split):
    return np.fromfile(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16)


BOS_ID = 0  # <|endoftext|>


def with_bos(x, y):
    """Prepend a BOS token: x' = [BOS, t0..t_{T-2}], y' = [t0..t_{T-1}] (same length T)."""
    bos = torch.full_like(x[:, :1], BOS_ID)
    return torch.cat([bos, x[:, :-1]], 1), torch.cat([x[:, :1], y[:, :-1]], 1)


def get_batch(data, step, batch_size, seq_len, data_seed, bos=False):
    """Deterministic batch for (data_seed, step): identical across model variants and resume-safe."""
    rng = np.random.default_rng([data_seed, step])
    ix = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i:i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + seq_len] for i in ix]).astype(np.int64)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    return with_bos(x, y) if bos else (x, y)


@torch.no_grad()
def evaluate(model, data, seq_len, batch_size=32, max_tokens=None, bos=False):
    """Mean next-token loss over non-overlapping windows of the split."""
    model.eval()
    n = (len(data) - 1) // seq_len
    if max_tokens:
        n = min(n, max_tokens // seq_len)
    tot, cnt = 0.0, 0
    for b in range(0, n, batch_size):
        idx = range(b, min(n, b + batch_size))
        x = torch.from_numpy(np.stack([data[i * seq_len:(i + 1) * seq_len] for i in idx]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[i * seq_len + 1:(i + 1) * seq_len + 1] for i in idx]).astype(np.int64))
        if bos:
            x, y = with_bos(x, y)
        _, loss = model(x, y)
        tot += loss.item() * len(idx)
        cnt += len(idx)
    model.train()
    return tot / cnt


def lr_at(step, cfg):
    t = cfg["train"]
    warm, total, lr, min_lr = t["warmup_steps"], t["max_steps"], t["lr"], t["lr"] * t["min_lr_ratio"]
    if step < warm:
        return lr * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * min(1.0, p)))


def build_optimizer(model, t):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=t["lr"], betas=(t["beta1"], t["beta2"]), eps=1e-8)


def save_ckpt(path, model, opt, step, extra):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "torch_rng": torch.get_rng_state(), **extra}, tmp)
    os.replace(tmp, path)  # atomic: a killed job never leaves a half-written checkpoint


def train(cfg, seed, out_root, time_budget_s=None):
    name = f"{cfg['name']}_s{seed}"
    run_dir = os.path.join(out_root, name)
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "final.json")):
        print(f"[{name}] already finished, skipping")
        return "done"
    torch.set_num_threads(cfg["train"].get("threads", 4))
    set_seed(seed)
    mcfg = ModelConfig(**cfg["model"])
    model = GPT(mcfg)
    opt = build_optimizer(model, cfg["train"])
    t = cfg["train"]
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    step, diverged = 0, False
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["torch_rng"])
        step = ck["step"]
        print(f"[{name}] resumed at step {step}")
        # drop any metric lines written after the checkpoint so the log stays consistent
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                lines = [l for l in f if json.loads(l)["step"] <= step]
            with open(metrics_path, "w") as f:
                f.writelines(lines)
    else:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**cfg, "seed": seed, "params_non_embedding": model.num_params(),
                       "params_total": model.num_params(False)}, f, indent=2)
        print(f"[{name}] params (non-emb) {model.num_params():,}  total {model.num_params(False):,}")

    data_dir = cfg["data"]["dir"]
    train_data, val_data = load_tokens(data_dir, "train"), load_tokens(data_dir, "valid")
    bs, T = t["batch_size"], mcfg.seq_len
    data_seed = cfg["data"].get("data_seed", 1234) + seed
    bos = cfg["data"].get("bos", False)
    t0, last_save = time.time(), time.time()
    logf = open(metrics_path, "a")
    model.train()
    while step < t["max_steps"]:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_data, step, bs, T, data_seed, bos)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"]).item()
        opt.step()
        step += 1
        lv = loss.item()
        rec = {"step": step, "loss": lv, "lr": lr, "gnorm": gnorm}
        if not math.isfinite(lv) or lv > t.get("diverge_loss", 12.0) and step > t["warmup_steps"]:
            diverged = True
        if step % t["eval_interval"] == 0 or step == t["max_steps"] or diverged:
            rec["val_loss"] = evaluate(model, val_data, T, max_tokens=t.get("eval_tokens"), bos=bos) if not diverged else float("nan")
            rec["elapsed"] = time.time() - t0
            print(f"[{name}] step {step} loss {lv:.4f} val {rec['val_loss']:.4f} lr {lr:.2e} ({rec['elapsed']:.0f}s)", flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        if diverged:
            print(f"[{name}] DIVERGED at step {step}")
            break
        if time.time() - last_save > t.get("ckpt_every_s", 300) or step == t["max_steps"]:
            save_ckpt(ckpt_path, model, opt, step, {})
            last_save = time.time()
        if time_budget_s and time.time() - t0 > time_budget_s:
            save_ckpt(ckpt_path, model, opt, step, {})
            print(f"[{name}] time budget reached at step {step}; checkpoint saved, re-run to resume")
            logf.close()
            return "paused"
    logf.close()
    final = {"name": name, "seed": seed, "steps": step, "diverged": diverged}
    if not diverged:
        final["val_loss"] = evaluate(model, val_data, T, bos=bos)
        final["test_loss"] = evaluate(model, load_tokens(data_dir, "test"), T, bos=bos)
        final["val_ppl"], final["test_ppl"] = math.exp(final["val_loss"]), math.exp(final["test_loss"])
        torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)  # optimizer state no longer needed
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{name}] finished: {final}")
    return "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--time_budget_min", type=float, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.lr=0.004")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    train(cfg, a.seed, a.out, a.time_budget_min * 60 if a.time_budget_min else None)


if __name__ == "__main__":
    main()
