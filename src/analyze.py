"""Post-hoc analysis of finished runs (no training).

For every run directory with model.pt this writes analysis.json containing
  * first_token_attn[layer]  - mean attention probability on position 0 (queries 1..T-1), i.e. the attention sink
  * max_act[layer]           - max |hidden state| at the output of each block (massive activations)
  * gate_mean, gate_hist     - mean gate score and a 20-bin histogram on [0, 1] (sigmoid gates only)
  * len_loss{T}              - validation loss when evaluated at context T (trained at 256, RoPE without scaling)
and, for the seed-0 main models, attention maps and text samples.
Usage:  python -m src.analyze --runs runs
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from .model import GPT, ModelConfig
from .train import evaluate, load_tokens, with_bos

MAIN = ["baseline_s0", "g1_elementwise_s0", "g1_headwise_s0", "bos_baseline_s0", "bos_g1_elementwise_s0", "bos_noqknorm_baseline_s0", "bos_noqknorm_g1_elementwise_s0"]
PROMPTS = [" = Valkyria Chronicles III = \n", " The town was founded in", " In 1914 , the"]


def load_run(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model = GPT(ModelConfig(**cfg["model"]))
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), weights_only=True))
    model.eval()
    return cfg, model


@torch.no_grad()
def analyze_run(run_dir, data_dir, n_windows=64, force=False):
    out_path = os.path.join(run_dir, "analysis.json")
    if os.path.exists(out_path) and not force:
        return json.load(open(out_path))
    cfg, model = load_run(run_dir)
    T = cfg["model"]["seq_len"]
    val = load_tokens(data_dir, "valid")
    # windows spread evenly over the validation split (deterministic)
    starts = np.linspace(0, len(val) - T - 1, n_windows).astype(int)
    x = torch.from_numpy(np.stack([val[s:s + T] for s in starts]).astype(np.int64))
    bos = cfg["data"].get("bos", False)
    if bos:
        x, _ = with_bos(x, x)
    first, first_head, maxact, gates = [], [], [], []
    for b in range(0, n_windows, 16):
        _, _, st = model(x[b:b + 16], return_stats=True)
        first.append([a[:, :, 1:, 0].mean().item() for a in st["attn"]])
        first_head.append([a[:, :, 1:, 0].mean((0, 2)).tolist() for a in st["attn"]])  # per layer, per head
        maxact.append([h.abs().max().item() for h in st["hidden"]])
        if model.cfg.gate_pos != "none" and model.cfg.gate_act == "sigmoid":
            gates.append(torch.cat([blk.attn.last_gate.flatten() for blk in model.blocks]))
    res = {"name": os.path.basename(run_dir),
           "first_token_attn": np.mean(first, 0).tolist(),
           "first_token_attn_per_head": np.mean(first_head, 0).tolist(),
           "first_token_attn_max_head": np.mean(first_head, 0).max(-1).tolist(),
           "max_act": np.max(maxact, 0).tolist()}
    if gates:
        g = torch.cat(gates)
        res["gate_mean"] = g.mean().item()
        res["gate_frac_below_0.1"] = (g < 0.1).float().mean().item()
        res["gate_hist"] = np.histogram(g.numpy(), bins=20, range=(0, 1))[0].tolist()
    res["len_loss"] = {str(L): evaluate(model, val, L, batch_size=8, max_tokens=65536, bos=bos) for L in (256, 512, 1024)}
    json.dump(res, open(out_path, "w"), indent=2)
    return res


@torch.no_grad()
def attention_maps(run_dir, data_dir, layers=(1, 3, 5), T=64):
    cfg, model = load_run(run_dir)
    val = load_tokens(data_dir, "valid")
    x = torch.from_numpy(val[1000:1000 + T].astype(np.int64))[None]
    if cfg["data"].get("bos", False):
        x, _ = with_bos(x, x)
    _, _, st = model(x, return_stats=True)
    maps = {str(l): st["attn"][l][0].mean(0).numpy().tolist() for l in layers}  # mean over heads
    json.dump(maps, open(os.path.join(run_dir, "attn_maps.json"), "w"))
    # the single head with the largest first-token share in each layer (where a sink would show up)
    top = {}
    for l in layers:
        a = st["attn"][l][0]
        h = int(a[:, 1:, 0].mean(-1).argmax())
        top[str(l)] = {"head": h, "map": a[h].numpy().tolist()}
    json.dump(top, open(os.path.join(run_dir, "attn_maps_tophead.json"), "w"))


@torch.no_grad()
def samples(run_dir, data_dir, n_tokens=60):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
    _, model = load_run(run_dir)
    outs = []
    for i, p in enumerate(PROMPTS):
        g = torch.Generator().manual_seed(i)
        ids = torch.tensor([tok.encode(p).ids])
        y = model.generate(ids, n_tokens, temperature=0.8, top_k=40, generator=g)
        outs.append({"prompt": p, "completion": tok.decode(y[0, ids.shape[1]:].tolist())})
    json.dump(outs, open(os.path.join(run_dir, "samples.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    for d in sorted(glob.glob(os.path.join(a.runs, "*"))):
        if not os.path.exists(os.path.join(d, "model.pt")):
            continue
        r = analyze_run(d, a.data, force=a.force)
        print(f"{r['name']:32s} sink(avg) {np.mean(r['first_token_attn']):.3f}  sink(top head) {max(r['first_token_attn_max_head']):.3f}  maxact {max(r['max_act']):.1f}"
              + (f"  gate_mean {r['gate_mean']:.3f}" if "gate_mean" in r else ""))
        if os.path.basename(d) in MAIN:
            attention_maps(d, a.data)
            samples(d, a.data)


if __name__ == "__main__":
    main()
