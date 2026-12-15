# Gated Attention: a small-scale reproduction

This repo reproduces the main experiments of **Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free** (Qiu et al., NeurIPS 2025 Best Paper, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708), [official code](https://github.com/qiuzh20/gated_attention)) at CPU scale. It is an NLP course project.

The paper's main finding is that one change to softmax attention helps: a head-specific sigmoid gate on the output of scaled dot-product attention, `Y' = Y ⊙ σ(X W_θ)`, applied before the output projection. It is called gate position **G1**. The paper reports that it lowers perplexity, removes the attention sink, cuts massive activations and makes training at high learning rates more stable. We test those claims, plus the paper's ablations over gate position, granularity and activation, using 6.8M-parameter Qwen3-style models trained on WikiText-2.

**Results and analysis: [REPORT.md](REPORT.md).** In short, the G1 gate lowers perplexity by 5.4–5.6% over 3 seeds. The gate-position ordering, the efficiency of the headwise gate and the drop in massive activations all reproduce. The attention-sink effect reproduces only once a BOS token lets a sink form. The paper's non-linearity-only controls and learning-rate stability claim do not reproduce at this scale.

## Repository layout

```
src/data.py      download WikiText-2, train byte-level BPE (8192), write uint16 token files
src/model.py     Qwen3-style decoder (RMSNorm, RoPE, SwiGLU, QK-norm) + all gate variants G1-G5
src/train.py     training loop: fixed seeds, deterministic batches, JSONL metrics, checkpoint/resume
src/config.py    YAML configs with `base:` inheritance and `--set key=value` overrides
src/analyze.py   attention-sink share, max activations, gate statistics, length extrapolation, samples
src/demo.py      live inference demo: tokens, next-token probabilities, perplexity, gate scores, generation
src/plots.py     every figure in figures/ and figures/summary.json
scripts/run_queue.py   resumable experiment queue with N parallel workers and a time budget
configs/base.yaml      shared cloud settings;  configs/exp/*.yaml  one file per variant
configs/light/*.yaml   laptop settings (see below)
queues/all.yaml        the 29 cloud runs;  queues/light.yaml  the 3 laptop runs
runs/<name>_s<seed>/   config.json, metrics.jsonl (every step), final.json, analysis.json
```

## Reproducing the cloud experiments

Tested with Python 3.13 and PyTorch 2.x on CPU. The runs used a 4-vCPU, 15 GB machine.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.data --out data                      # ~11 MB download, ~1 min
python scripts/run_queue.py queues/all.yaml --workers 2 --threads 2 --budget_min 110
python -m src.analyze --runs runs
python -m src.plots --runs runs --out figures
```

Each run takes about 45 minutes with 2 threads. The queue has 29 runs and takes about 11 hours of machine time. `run_queue.py` stops cleanly when its time budget runs out, with every worker saving a checkpoint, so you can run the same command again to continue. Finished runs are skipped, and interrupted runs resume from `ckpt.pt`. Checkpoints are written atomically every 2 minutes. Resuming gives the same result as an uninterrupted run, because the batch for each step depends only on `(seed, step)`.

To run a single experiment:

```bash
python -m src.train --config configs/exp/g1_elementwise.yaml --seed 1
python -m src.train --config configs/exp/baseline.yaml --seed 0 --set train.lr=6e-3 name=baseline_lr6e-3
```

## Light config for a CPU-only laptop (Windows, 8 GB RAM)

The `configs/light/` models are 4 layers with d=128: 0.86M non-embedding parameters (1.9M total), context 128 and batch 16. Each run trains for 1,200 steps (2.5M tokens). We measured a peak of about 1.4 GB of RAM. On one busy cloud core, 600 steps took about 5.5 minutes, so expect roughly 10–15 minutes per run on a 4-core laptop, and about 30–45 minutes for all three runs (baseline, G1 elementwise, G1 headwise).

In Windows PowerShell:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy tokenizers pyyaml matplotlib
python -m src.data --out data
python scripts/run_queue.py queues/light.yaml --workers 1 --threads 4 --budget_min 600 --out runs_light
python -m src.analyze --runs runs_light
python -m src.plots --runs runs_light --out figures_light
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. If you have fewer cores, set `--threads` to match. You can stop the queue with Ctrl+C and rerun the same command to resume from the last checkpoint.

The light models are much weaker than the cloud models, but the G1 effect still shows. On our run (seed 0), validation PPL was 96.8 for the baseline, 85.6 with the G1 elementwise gate and 87.0 with the G1 headwise gate. Expect similar but not identical numbers on Windows, because CPU kernels differ slightly. Those logs are in `runs_light/`, and the curves are in `figures_light/training_curves.png`.

## Live inference demo

Model weights are not committed, so train first (the light runs above take a few minutes each). Then run any number of finished models side by side on new text:

```bash
python -m src.demo --runs runs_light/light_baseline_s0 runs_light/light_g1_elementwise_s0 --text "The new bridge across the river was opened in 1931 by"
python -m src.demo --runs runs_light/light_g1_elementwise_s0      # interactive: type text, empty line quits
```

For each model it prints the BPE tokens and ids, the probability of every actual next token with the input's loss and perplexity, the top-5 next-token predictions, the mean gate score per layer (gated models) and a sampled continuation with a fixed seed.

## Gate variants implemented (`model:` keys)

| config | paper | what is gated |
|---|---|---|
| `gate_pos: sdpa` | G1 | SDPA output per head, before `o_proj` (**the paper's recommended setting**) |
| `gate_pos: value` | G2 | output of `v_proj` |
| `gate_pos: key` | G3 | output of `k_proj` |
| `gate_pos: query` | G4 | output of `q_proj` |
| `gate_pos: dense` | G5 | output of `o_proj` |
| `gate_gran` | | `elementwise` (one score per channel), `headwise` (one scalar per head), `headshared` (shared across heads) |
| `gate_act`, `gate_mode` | | `sigmoid`/`silu`, `mult`/`additive` |
| `sdpa_norm: true` | Table 3 | RMSNorm on each head's SDPA output, with no gate (non-linearity control) |

The gate input `X` is the pre-normalised hidden state that feeds the attention block, as in the official `modeling_qwen3.py`.

## Differences from the paper

The paper trains 1.7B dense and 15B MoE models on 400B–3.5T private tokens with context 4096. We train 6.8M-parameter models on about 9.8M tokens of WikiText-2, which is about 3.7 epochs, with context 256. We use plain multi-head attention rather than GQA, and we report validation and test perplexity instead of downstream benchmarks. The cloud environment could not reach Hugging Face or the WikiText-103 host, so the data comes from the WikiText-2 copy in the PyTorch examples repository. REPORT.md discusses what these differences mean for the conclusions.
