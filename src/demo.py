"""Live inference demo for the viva: run one or more trained models on new text.

For each model and each input text it shows, step by step:
  1. preprocessing: the BPE tokens and ids the text becomes
  2. scoring: per-token probability of the actual next token, loss and perplexity of the input
  3. prediction: the top-k most likely next tokens after the input, with probabilities
  4. for gated models: the mean G1 gate score per layer on this input
  5. generation: a sampled continuation (temperature + top-k, fixed seed so it is repeatable)

Needs a finished run folder with model.pt (train one with src.train first) and data/tokenizer.json.
Usage:
  python -m src.demo --runs runs_light/light_baseline_s0 runs_light/light_g1_elementwise_s0 \
                     --text "The castle was built in the 12th century by"
  python -m src.demo --runs runs/g1_elementwise_s0              # interactive: type text, empty line quits
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from .model import GPT, ModelConfig


def load_model(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model = GPT(ModelConfig(**cfg["model"]))
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), weights_only=True))
    model.eval()
    return cfg, model


def show_tokens(tok, text):
    enc = tok.encode(text)
    print(f"\n[1] Preprocessing: {len(text)} characters -> {len(enc.ids)} BPE tokens")
    # byte-level BPE marks a leading space with 'Ġ'; show it as '_' so it is readable
    print("    tokens:", " | ".join(t.replace("Ġ", "_").replace("Ċ", "\\n") for t in enc.tokens))
    print("    ids:   ", enc.ids)
    return enc.ids


@torch.no_grad()
def run_one(name, cfg, model, tok, ids, n_new, top_k, temperature, seed):
    print(f"\n=== model: {name}  (gate_pos={cfg['model']['gate_pos']}, gate_gran={cfg['model']['gate_gran']}, "
          f"{model.num_params():,} non-embedding params) ===")
    x = torch.tensor([ids[-cfg["model"]["seq_len"]:]])
    logits, _ = model(x)  # 1 x T x vocab
    probs = logits.float().softmax(-1)[0]

    if x.shape[1] > 1:
        tgt = x[0, 1:]
        p_tgt = probs[:-1].gather(1, tgt[:, None])[:, 0]
        loss = -p_tgt.log().mean().item()
        print(f"[2] Scoring the input: loss {loss:.3f} nats/token, perplexity {math.exp(loss):.1f}")
        for t, p in zip(tgt.tolist(), p_tgt.tolist()):
            print(f"    p({tok.id_to_token(t).replace('Ġ', '_')!r:>16}) = {p:.4f}")
        hardest = int(p_tgt.argmin())
        print(f"    least expected token: {tok.id_to_token(tgt[hardest].item()).replace('Ġ', '_')!r} (p={p_tgt[hardest]:.4f})")

    v, i = probs[-1].topk(top_k)
    print(f"[3] Top-{top_k} next-token predictions:")
    for p, t in zip(v.tolist(), i.tolist()):
        print(f"    {tok.decode([t])!r:>18}  {p:.3f}")

    if cfg["model"]["gate_pos"] != "none":
        g = [blk.attn.last_gate.float().mean().item() for blk in model.blocks]
        print("[4] Mean gate score per layer on this input:", " ".join(f"{s:.2f}" for s in g),
              "(1 = pass everything, 0 = block)")

    gen = torch.Generator().manual_seed(seed)
    out = model.generate(torch.tensor([ids]), n_new, temperature=temperature, top_k=40, generator=gen)
    print(f"[5] Generated continuation (T={temperature}, top-k 40, seed {seed}):")
    print("    " + tok.decode(ids) + " >>> " + tok.decode(out[0, len(ids):].tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one or more run folders containing model.pt")
    ap.add_argument("--data", default="data", help="folder with tokenizer.json")
    ap.add_argument("--text", default=None, help="input text; omit for interactive mode")
    ap.add_argument("--n_new", type=int, default=40)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from tokenizers import Tokenizer

    torch.set_num_threads(2)
    tok = Tokenizer.from_file(os.path.join(a.data, "tokenizer.json"))
    models = [(os.path.basename(os.path.normpath(r)), *load_model(r)) for r in a.runs]
    texts = [a.text] if a.text is not None else None
    while True:
        text = texts.pop() if texts else (None if a.text is not None else input("\ninput text (empty to quit)> "))
        if not text:
            break
        # WikiText is tokenised with a space before each word; match that so the model sees familiar tokens
        if not text.startswith(" "):
            text = " " + text
        ids = show_tokens(tok, text)
        for name, cfg, model in models:
            run_one(name, cfg, model, tok, ids, a.n_new, a.top_k, a.temperature, a.seed)


if __name__ == "__main__":
    main()
