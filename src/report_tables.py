"""Print the markdown result tables used in REPORT.md straight from runs/ (so the report never drifts from the logs).
Usage:  python -m src.report_tables --runs runs --light runs_light > figures/tables.md
"""
import argparse
import glob
import json
import math
import os

import numpy as np

from .plots import LABEL


def final(runs, name):
    p = os.path.join(runs, name, "final.json")
    return json.load(open(p)) if os.path.exists(p) else None


def analysis(runs, name):
    p = os.path.join(runs, name, "analysis.json")
    return json.load(open(p)) if os.path.exists(p) else None


def params(runs, name):
    return json.load(open(os.path.join(runs, name, "config.json")))["params_non_embedding"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--light", default="runs_light")
    a = ap.parse_args()
    R = a.runs
    base_p = params(R, "baseline_s0")

    print("### Main result (3 seeds, LR 2e-3)\n")
    print("| Model | Added params | Val PPL (mean ± std) | Test PPL (mean ± std) | Δ val PPL vs baseline |")
    print("|---|---|---|---|---|")
    bv = np.mean([final(R, f"baseline_s{s}")["val_ppl"] for s in range(3)])
    for v in ["baseline", "g1_elementwise", "g1_headwise"]:
        fs = [final(R, f"{v}_s{s}") for s in range(3)]
        val = np.array([f["val_ppl"] for f in fs]); te = np.array([f["test_ppl"] for f in fs])
        d = "" if v == "baseline" else f"{100 * (val.mean() - bv) / bv:+.1f}%"
        print(f"| {LABEL[v]} | {params(R, v + '_s0') - base_p:+,} | {val.mean():.2f} ± {val.std():.2f} | {te.mean():.2f} ± {te.std():.2f} | {d} |")

    print("\n### Ablations (seed 0, LR 2e-3)\n")
    print("| Variant | Paper row | Added params | Val PPL | Test PPL | Δ val vs baseline s0 | Paper Δ PPL (15B MoE) |")
    print("|---|---|---|---|---|---|---|")
    paper = {"baseline": ("1", "–"), "g1_elementwise": ("5", "−4.4%"), "g1_headwise": ("10", "−3.9%"),
             "g1_headshared": ("12", "−3.7%"), "g2_value_elementwise": ("6", "−3.4%"), "g2_value_headwise": ("11", "−3.6%"),
             "g3_key_elementwise": ("7", "−0.2%"), "g4_query_elementwise": ("8", "−0.7%"), "g5_dense_elementwise": ("9", "−0.1%"),
             "g1_silu_mult": ("15", "−3.4%"), "g1_silu_additive": ("14", "−3.4%"), "sdpa_rmsnorm": ("T3", "−3.0%"),
             "baseline_parammatched": ("2–4*", "−0.8% to −1.2%")}
    b0 = final(R, "baseline_s0")["val_ppl"]
    rows = []
    for v in paper:
        f = final(R, f"{v}_s0")
        if f:
            rows.append((f["val_ppl"], v, f))
    for ppl, v, f in sorted(rows):
        d = "" if v == "baseline" else f"{100 * (ppl - b0) / b0:+.1f}%"
        print(f"| {LABEL[v]} | {paper[v][0]} | {params(R, v + '_s0') - base_p:+,} | {ppl:.2f} | {f['test_ppl']:.2f} | {d} | {paper[v][1]} |")

    print("\n### Learning-rate sweep (seed 0)\n")
    print("| Peak LR | Baseline val PPL | G1 val PPL | Δ | Baseline max act. | G1 max act. | Diverged? |")
    print("|---|---|---|---|---|---|---|")
    for lr in ["2.0e-3", "6.0e-3", "1.2e-2", "2.4e-2"]:
        nb = "baseline_s0" if lr == "2.0e-3" else f"baseline_lr{lr}_s0"
        ng = "g1_elementwise_s0" if lr == "2.0e-3" else f"g1_elementwise_lr{lr}_s0"
        fb, fg = final(R, nb), final(R, ng)
        if not (fb and fg):
            continue
        ab, ag = analysis(R, nb), analysis(R, ng)
        dv = "no" if not (fb["diverged"] or fg["diverged"]) else f"baseline {fb['diverged']}, G1 {fg['diverged']}"
        print(f"| {float(lr):g} | {fb['val_ppl']:.2f} | {fg['val_ppl']:.2f} | {100 * (fg['val_ppl'] - fb['val_ppl']) / fb['val_ppl']:+.1f}% | "
              f"{max(ab['max_act']):.0f} | {max(ag['max_act']):.0f} | {dv} |")

    print("\n### Attention sink and activations\n")
    print("| Setting | Model | First-token attention (avg over heads & layers) | Most sink-like head | Max \\|hidden\\| | Mean gate score | Val PPL |")
    print("|---|---|---|---|---|---|---|")
    sets = [("Random windows, QK-norm (main runs, seed 0)", "baseline_s0", "g1_elementwise_s0"),
            ("BOS token, QK-norm", "bos_baseline_s0", "bos_g1_elementwise_s0"),
            ("BOS token, no QK-norm", "bos_noqknorm_baseline_s0", "bos_noqknorm_g1_elementwise_s0")]
    for title, nb, ng in sets:
        for n, lab in ((nb, "Baseline"), (ng, "G1 gate")):
            an, f = analysis(R, n), final(R, n)
            if not an:
                continue
            gm = f"{an['gate_mean']:.2f}" if "gate_mean" in an else "–"
            print(f"| {title} | {lab} | {100 * np.mean(an['first_token_attn']):.1f}% | {100 * max(an['first_token_attn_max_head']):.1f}% | "
                  f"{max(an['max_act']):.1f} | {gm} | {f['val_ppl']:.2f} |")
    # sparsity of the gate
    an = analysis(R, "g1_elementwise_s0")
    if an and "gate_frac_below_0.1" in an:
        print(f"\nG1 elementwise (seed 0): {100 * an['gate_frac_below_0.1']:.0f}% of gate scores are below 0.1.")

    print("\n### Length extrapolation (trained at 256, RoPE without scaling; mean of 3 seeds, first 64k val tokens)\n")
    print("| Model | PPL @256 | PPL @512 | PPL @1024 | Rise 256→1024 |")
    print("|---|---|---|---|---|")
    for v in ["baseline", "g1_elementwise", "g1_headwise"]:
        ans = [analysis(R, f"{v}_s{s}") for s in range(3)]
        p = {L: np.mean([math.exp(x["len_loss"][L]) for x in ans]) for L in ("256", "512", "1024")}
        print(f"| {LABEL[v]} | {p['256']:.2f} | {p['512']:.2f} | {p['1024']:.2f} | {100 * (p['1024'] - p['256']) / p['256']:+.1f}% |")

    if os.path.isdir(a.light):
        print("\n### Light (laptop) config, seed 0\n")
        print("| Model | Val PPL | Test PPL |")
        print("|---|---|---|")
        for v in ["baseline", "g1_elementwise", "g1_headwise"]:
            f = final(a.light, f"light_{v}_s0")
            if f:
                print(f"| {LABEL[v]} | {f['val_ppl']:.2f} | {f['test_ppl']:.2f} |")


if __name__ == "__main__":
    main()
