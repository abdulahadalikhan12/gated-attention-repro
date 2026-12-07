"""Make every figure and the results tables used in REPORT.md.
Usage:  python -m src.plots --runs runs --out figures
"""
import argparse
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# categorical slots from a colour-blind-validated palette, fixed per entity
C = {"baseline": "#257de0", "g1_elementwise": "#f47230", "g1_headwise": "#00b894"}
GRAY = "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "lines.linewidth": 2, "figure.dpi": 130, "savefig.bbox": "tight"})
LABEL = {"baseline": "Baseline", "g1_elementwise": "G1 SDPA gate (elementwise)",
         "g1_headwise": "G1 SDPA gate (headwise)", "g2_value_elementwise": "G2 value gate",
         "g3_key_elementwise": "G3 key gate", "g4_query_elementwise": "G4 query gate",
         "g5_dense_elementwise": "G5 dense-output gate", "g1_headshared": "G1 head-shared gate",
         "g2_value_headwise": "G2 value gate (headwise)", "g1_silu_mult": "G1 SiLU gate (mult.)",
         "g1_silu_additive": "G1 SiLU gate (additive)", "sdpa_rmsnorm": "RMSNorm after SDPA (no gate)",
         "baseline_parammatched": "Baseline, param-matched (wider FFN)"}


def load(runs):
    R = {}
    for d in sorted(glob.glob(os.path.join(runs, "*"))):
        name = os.path.basename(d).removeprefix("light_")  # light (laptop) runs share variant names
        r = {"metrics": []}
        mp = os.path.join(d, "metrics.jsonl")
        if os.path.exists(mp):
            r["metrics"] = [json.loads(l) for l in open(mp)]
        for k in ("final", "analysis", "config"):
            p = os.path.join(d, f"{k}.json")
            if os.path.exists(p):
                r[k] = json.load(open(p))
        p = os.path.join(d, "attn_maps.json")
        if os.path.exists(p):
            r["maps"] = json.load(open(p))
        p = os.path.join(d, "attn_maps_tophead.json")
        if os.path.exists(p):
            r["maps_top"] = json.load(open(p))
        p = os.path.join(d, "samples.json")
        if os.path.exists(p):
            r["samples"] = json.load(open(p))
        R[name] = r
    return R


def seeds(R, variant):
    return [R[k] for k in sorted(R) if k.rsplit("_s", 1)[0] == variant and "final" in R[k]]


def fig_curves(R, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for v in ["baseline", "g1_elementwise", "g1_headwise"]:
        runs = seeds(R, v)
        if not runs:
            continue
        # train loss, smoothed, mean over seeds
        L = min(len(r["metrics"]) for r in runs)
        tr = np.mean([[m["loss"] for m in r["metrics"][:L]] for r in runs], 0)
        k = min(25, L)
        sm = np.convolve(tr, np.ones(k) / k, mode="valid")
        axes[0].plot(np.arange(k, L + 1), sm, color=C[v], label=LABEL[v])
        ev = [[(m["step"], m["val_loss"]) for m in r["metrics"] if "val_loss" in m] for r in runs]
        n = min(len(e) for e in ev)
        steps = [s for s, _ in ev[0][:n]]
        vals = np.array([[x for _, x in e[:n]] for e in ev])
        mu, sd = vals.mean(0), vals.std(0)
        axes[1].plot(steps, mu, color=C[v], label=LABEL[v], marker="o", markersize=3)
        axes[1].fill_between(steps, mu - sd, mu + sd, color=C[v], alpha=0.15, linewidth=0)
    axes[0].set(title="Training loss (25-step moving avg, mean of seeds)", xlabel="step", ylabel="loss", ylim=(3.5, 7))
    axes[1].set(title="Validation loss (mean ± std over seeds)", xlabel="step", ylabel="loss")
    lo = min(axes[1].get_ylim()[0], 10)
    axes[1].set_ylim(lo, lo + 2.0)
    axes[1].legend(frameon=False)
    fig.savefig(os.path.join(out, "training_curves.png"))
    plt.close(fig)


def fig_variants(R, out):
    rows = []
    for v in LABEL:
        rs = seeds(R, v)
        if rs:
            p = [r["final"]["val_ppl"] for r in rs]
            rows.append((v, np.mean(p), np.std(p) if len(p) > 1 else 0.0, len(p)))
    if not rows:
        return rows
    base = next((m for v, m, _, _ in rows if v == "baseline"), None)
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1))
    for i, (v, m, s, n) in enumerate(rows):
        col = C.get(v, GRAY if v.startswith(("baseline", "sdpa")) else "#9aa5b1")
        if v.startswith("g1") and v not in C:
            col = "#f5a57a"
        ax.barh(i, m, xerr=s if n > 1 else None, color=col, height=0.7, capsize=3)
        rel = f"  {100 * (m - base) / base:+.1f}%" if base else ""
        ax.text(m + (s or 0) + 0.3, i, f"{m:.2f}{rel}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [LABEL[v] + (f" (n={n})" if n > 1 else "") for v, _, _, n in rows])
    ax.invert_yaxis()
    lo = min(r[1] for r in rows)
    ax.set_xlim(lo * 0.9, max(r[1] for r in rows) * 1.06)
    ax.set_xlabel("validation perplexity (lower is better)")
    ax.set_title("All variants at LR 2e-3 (seed 0 unless n shown; % vs 3-seed baseline mean)")
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(out, "variants_ppl.png"))
    plt.close(fig)
    return rows


def fig_lr(R, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    table = {}
    for v in ["baseline", "g1_elementwise"]:
        pts = []
        for lr in ["2.0e-3", "6.0e-3", "1.2e-2", "2.4e-2"]:
            k = f"{v}_s0" if lr == "2.0e-3" else f"{v}_lr{lr}_s0"
            f = R.get(k, {}).get("final")
            if f:
                pts.append((float(lr), f.get("val_ppl", float("nan")), f["diverged"]))
        table[v] = pts
        if pts:
            xs = [p[0] for p in pts if not p[2]]
            ys = [p[1] for p in pts if not p[2]]
            ax.plot(xs, ys, color=C[v], marker="o", label=LABEL[v])
            for p in pts:
                if p[2]:
                    ax.scatter([p[0]], [ax.get_ylim()[1]], marker="x", color=C[v], s=60)
    ax.set_xscale("log")
    ax.set(xlabel="peak learning rate", ylabel="final validation perplexity", title="Learning-rate sweep (no run diverged)")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(out, "lr_sweep.png"))
    plt.close(fig)
    # loss/grad-norm traces at the highest LR
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for v in ["baseline", "g1_elementwise"]:
        for lr, ls in [("2.4e-2", "-"), ("1.2e-2", ":")]:
            r = R.get(f"{v}_lr{lr}_s0")
            if not r or not r["metrics"]:
                continue
            st = [m["step"] for m in r["metrics"]]
            axes[0].plot(st, [m["loss"] for m in r["metrics"]], color=C[v], ls=ls, lw=1.2, label=f"{LABEL[v]}, LR {lr}")
            axes[1].plot(st, [m["gnorm"] for m in r["metrics"]], color=C[v], ls=ls, lw=1.0)
    axes[0].set(title="Training loss at high learning rates", xlabel="step", ylabel="loss", ylim=(3.5, 9))
    axes[1].set(title="Gradient norm (pre-clipping)", xlabel="step", yscale="log")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "lr_stability.png"))
    plt.close(fig)
    return table


def fig_sink(R, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for v in ["baseline", "g1_elementwise", "g1_headwise"]:
        rs = [r for r in seeds(R, v) if "analysis" in r]
        if not rs:
            continue
        sink = np.array([r["analysis"]["first_token_attn"] for r in rs])
        act = np.array([r["analysis"]["max_act"] for r in rs])
        layers = np.arange(1, sink.shape[1] + 1)
        axes[0].plot(layers, 100 * sink.mean(0), color=C[v], marker="o", label=LABEL[v])
        axes[1].plot(layers, act.mean(0), color=C[v], marker="o", label=LABEL[v])
        if v != "baseline" and "gate_hist" in rs[0]["analysis"]:
            h = np.array(rs[0]["analysis"]["gate_hist"], float)
            axes[2].bar(np.linspace(0.025, 0.975, 20) + (0.012 if v == "g1_headwise" else -0.012), h / h.sum(),
                        width=0.022, color=C[v], label=f"{LABEL[v]} (mean {rs[0]['analysis']['gate_mean']:.2f})")
    axes[0].set(title="Attention on first token (attention sink)", xlabel="layer", ylabel="% of attention")
    axes[1].set(title="Max |hidden state| per layer", xlabel="layer", ylabel="max activation")
    axes[2].set(title="Gate score distribution (seed 0)", xlabel="gate score", ylabel="fraction")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "sink_activation_gates.png"))
    plt.close(fig)


def fig_maps(R, out, names=("baseline_s0", "g1_elementwise_s0"), key="maps", fname="attention_maps.png",
             title="Attention maps (mean over heads, first 64 tokens of a validation passage)"):
    from matplotlib.colors import PowerNorm
    names = [n for n in names if key in R.get(n, {})]
    if not names:
        return
    layers = list(R[names[0]][key].keys())
    fig, axes = plt.subplots(len(names), len(layers), figsize=(3.2 * len(layers), 3.2 * len(names)))
    axes = np.atleast_2d(axes)
    for i, n in enumerate(names):
        for j, l in enumerate(layers):
            e = R[n][key][l]
            m = np.array(e["map"] if isinstance(e, dict) else e)
            axes[i, j].imshow(m, cmap="Blues", norm=PowerNorm(0.5, vmin=0, vmax=1))
            hd = f", head {e['head']}" if isinstance(e, dict) else ""
            lab = NICE.get(n[:-3], n[:-3]).replace("BOS, no QK-norm + ", "").replace("BOS, no QK-norm", "Baseline")
            axes[i, j].set_title(f"{lab} – layer {int(l) + 1}{hd}", fontsize=9)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([]); axes[i, j].grid(False)
    fig.suptitle(title)
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


NICE = {"baseline": "Baseline", "g1_elementwise": "G1 gate", "bos_baseline": "BOS baseline",
        "bos_g1_elementwise": "BOS + G1 gate", "bos_noqknorm_baseline": "BOS, no QK-norm",
        "bos_noqknorm_g1_elementwise": "BOS, no QK-norm + G1 gate"}


def fig_sink_bos(R, out):
    """Sink experiments: every window starts with BOS; with and without QK-norm."""
    pairs = [("bos_baseline_s0", "bos_g1_elementwise_s0", "-"), ("bos_noqknorm_baseline_s0", "bos_noqknorm_g1_elementwise_s0", "--")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    res = {}
    for b, g, ls in pairs:
        for n, col in ((b, C["baseline"]), (g, C["g1_elementwise"])):
            a = R.get(n, {}).get("analysis")
            if not a:
                continue
            L = np.arange(1, len(a["first_token_attn"]) + 1)
            axes[0].plot(L, 100 * np.array(a["first_token_attn_max_head"]), color=col, ls=ls, marker="o", label=NICE[n[:-3]])
            axes[1].plot(L, a["max_act"], color=col, ls=ls, marker="o", label=NICE[n[:-3]])
            res[n[:-3]] = {"sink_top_head_max": max(a["first_token_attn_max_head"]), "sink_avg": float(np.mean(a["first_token_attn"])),
                           "max_act": max(a["max_act"]), "val_ppl": R[n]["final"].get("val_ppl")}
    axes[0].set(title="Attention on BOS, most sink-like head per layer", xlabel="layer", ylabel="% of attention")
    axes[1].set(title="Max |hidden state| per layer", xlabel="layer", ylabel="max activation")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "sink_bos.png"))
    plt.close(fig)
    return res


def fig_length(R, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    res = {}
    for v in ["baseline", "g1_elementwise", "g1_headwise"]:
        rs = [r for r in seeds(R, v) if "analysis" in r]
        if not rs:
            continue
        Ls = sorted(int(k) for k in rs[0]["analysis"]["len_loss"])
        ppl = np.array([[math.exp(r["analysis"]["len_loss"][str(L)]) for L in Ls] for r in rs])
        res[v] = dict(zip(Ls, ppl.mean(0)))
        ax.errorbar(Ls, ppl.mean(0), yerr=ppl.std(0), color=C[v], marker="o", capsize=3, label=LABEL[v])
    ax.set_xscale("log", base=2)
    ax.set(xlabel="evaluation context length (trained at 256)", ylabel="validation perplexity",
           title="Length extrapolation (RoPE, no scaling)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out, "length_extrapolation.png"))
    plt.close(fig)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = load(a.runs)
    fig_curves(R, a.out)
    rows = fig_variants(R, a.out)
    lr = fig_lr(R, a.out)
    fig_sink(R, a.out)
    fig_maps(R, a.out)
    fig_maps(R, a.out, names=("bos_noqknorm_baseline_s0", "bos_noqknorm_g1_elementwise_s0"), key="maps_top",
             fname="attention_maps_bos.png", title="Most BOS-attending head per layer (BOS runs without QK-norm, 64 tokens)")
    sink = fig_sink_bos(R, a.out)
    ln = fig_length(R, a.out)
    summary = {"variants": [{"variant": v, "val_ppl_mean": m, "val_ppl_std": s, "n": n} for v, m, s, n in rows or []],
               "lr_sweep": lr, "length": ln, "sink_bos": sink}
    for v in ["baseline", "g1_elementwise", "g1_headwise"]:
        rs = seeds(R, v)
        if rs:
            summary[v] = {"val_ppl": [r["final"]["val_ppl"] for r in rs], "test_ppl": [r["final"]["test_ppl"] for r in rs],
                          "params_non_embedding": rs[0].get("config", {}).get("params_non_embedding")}
            an = [r["analysis"] for r in rs if "analysis" in r]
            if an:
                summary[v]["sink_avg"] = float(np.mean([np.mean(x["first_token_attn"]) for x in an]))
                summary[v]["sink_max_layer"] = float(np.mean([np.max(x["first_token_attn"]) for x in an]))
                summary[v]["max_act"] = float(np.mean([np.max(x["max_act"]) for x in an]))
                if "gate_mean" in an[0]:
                    summary[v]["gate_mean"] = float(np.mean([x["gate_mean"] for x in an]))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
