"""Figures for the report. Run from the repository root (after analysis.py):  python3 paper/scripts/figures.py"""
import json, os, sys, glob
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
sys.path.insert(0, os.getcwd())

R = os.environ.get("RESULTS", "results_synthetic"); F = os.environ.get("FIGURES", "paper/latex/figures"); os.makedirs(F, exist_ok=True)
A = json.load(open(os.path.join(os.environ.get("ANALYSIS", "paper/analysis"), "analysis.json"))) if os.path.exists(os.path.join(os.environ.get("ANALYSIS", "paper/analysis"), "analysis.json")) else None
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
M = lambda n: json.load(open(f"{R}/{n}/metrics.json"))
TW = 5.5


def up(a, f=12):
    """Repeat each voxel f x f times so viewers show sharp voxels instead of smoothing a 24 x 24 image."""
    return np.kron(a, np.ones((f, f)))


def tumour_slice(pet):
    """Axial slice through the tumour: maximum of the smoothed PET (single noisy voxels do not count)."""
    from scipy.ndimage import gaussian_filter
    sm = gaussian_filter(pet.astype(float), 1.0)
    return int(np.unravel_index(np.argmax(sm), sm.shape)[0])


def save(fig, name):
    fig.savefig(f"{F}/{name}.pdf", dpi=300); plt.close(fig)


def data_examples():
    z = np.load("data/synthetic/synthetic.npz")
    both = z["ct_mask"][:, 0] & z["pet_mask"][:, 0]
    fig, ax = plt.subplots(2, 4, figsize=(TW, 2.9))
    for s in range(4):
        i = np.where(both & (z["y4"] == s))[0][3]
        pet, ct = z["pet"][i, 0].astype(float) / 255, z["ct"][i, 0].astype(float) / 255
        k = tumour_slice(pet)
        ax[0, s].imshow(up(ct[k]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[1, s].imshow(up(pet[k]), cmap="magma", vmin=0, vmax=0.8, interpolation="nearest")
        ax[0, s].set_title(f"Stage {['I','II','III','IV'][s]}", fontsize=8)
    ax[0, 0].set_ylabel("CT (axial)"); ax[1, 0].set_ylabel("PET (axial)")
    for a in ax.flat: a.set_xticks([]); a.set_yticks([]); a.grid(False)
    save(fig, "data_examples")


def comparison():
    rows = [("Gated intermediate fusion (ours)", "gated_all5", BLUE), ("Early fusion (fixed average)", "all5_early_fusion", ORANGE),
            ("Late fusion (average of predictions)", "all5_late_fusion", ORANGE), ("Gene expression only", "single_GEN", GRAY),
            ("Clinical only", "single_CL", GRAY), ("PET only", "single_PET", GRAY), ("Pathology slides only", "single_WSI", GRAY),
            ("CT only", "single_CT", GRAY)]
    vals = [(l, M(n)["test_ensemble"]["accuracy"] * 100, M(n)["cv"]["val"]["accuracy"]["mean"] * 100, c) for l, n, c in rows]
    if A:
        vals.insert(3, ("Gradient-boosted trees, all inputs", A["baselines"]["hgb"][0] * 100, None, AQUA))
        vals.insert(4, ("Logistic regression, all inputs", A["baselines"]["logreg"][0] * 100, None, AQUA))
    vals = vals[::-1]
    fig, ax = plt.subplots(figsize=(TW, 2.7))
    y = np.arange(len(vals))
    ax.barh(y, [v[1] for v in vals], color=[v[3] for v in vals], height=0.62)
    for yy, v in zip(y, vals):
        ax.text(v[1] + 0.8, yy, f"{v[1]:.1f}", va="center", fontsize=7, color=INK)
        if v[2] is not None:
            ax.plot(v[2], yy, "|", color=INK, ms=9, mew=1.2)
    ax.set_yticks(y); ax.set_yticklabels([v[0] for v in vals]); ax.set_xlim(0, 100)
    ax.axvline(100 / 3, ls="--", c=INK2, lw=0.8); ax.text(100 / 3 + 0.6, len(vals) - 0.45, "chance", fontsize=7, color=INK2)
    ax.set_xlabel("Held-out test accuracy, % (5-model ensemble).  Black tick: mean validation accuracy over the 5 folds")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Proposed"), Patch(color=ORANGE, label="Fusion baselines"),
                       Patch(color=AQUA, label="Classical baselines"), Patch(color=GRAY, label="Single input")],
              loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=4, fontsize=7)
    save(fig, "comparison")


def confusion():
    fig, ax = plt.subplots(1, 2, figsize=(TW, 2.3), gridspec_kw={"width_ratios": [3, 4]})
    for a, n, labs in ((ax[0], "gated_all5", ["I", "II", "III–IV"]), (ax[1], "gated_all5_4class", ["I", "II", "III", "IV"])):
        p = pd.read_csv(f"{R}/{n}/test_predictions.csv")
        cm = confusion_matrix(p["true"], p["pred"], labels=range(len(labs)))
        cn = cm / cm.sum(1, keepdims=True)
        a.imshow(cn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labs)):
            for j in range(len(labs)):
                a.text(j, i, f"{cm[i, j]}\n{cn[i, j]*100:.0f}%", ha="center", va="center", fontsize=6.5, color="white" if cn[i, j] > 0.55 else INK)
        a.set_xticks(range(len(labs))); a.set_yticks(range(len(labs))); a.set_xticklabels(labs); a.set_yticklabels(labs)
        a.set_xlabel("Predicted stage"); a.set_ylabel("True stage"); a.grid(False)
        a.set_title(f"({'a' if len(labs)==3 else 'b'}) {len(labs)} classes", fontsize=8)
    save(fig, "confusion")


def training():
    c = pd.read_csv(f"{R}/gated_all5/curves.csv")
    fig, ax = plt.subplots(1, 2, figsize=(TW, 2.0))
    for f, g in c.groupby("fold"):
        lab = f == 0
        ax[0].plot(g.epoch, g.train_loss, color=BLUE, lw=1, alpha=0.8, label="Train" if lab else None)
        ax[0].plot(g.epoch, g.val_loss, color=ORANGE, lw=1, alpha=0.8, label="Validation" if lab else None)
        ax[1].plot(g.epoch, g.train_acc * 100, color=BLUE, lw=1, alpha=0.8)
        ax[1].plot(g.epoch, g.val_acc * 100, color=ORANGE, lw=1, alpha=0.8)
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Total loss"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Stage accuracy, %")
    ax[0].legend(); ax[0].set_title("(a) Loss, five folds", fontsize=8); ax[1].set_title("(b) Accuracy, five folds", fontsize=8)
    save(fig, "training")


def learning_roc():
    fig, ax = plt.subplots(1, 2, figsize=(TW, 2.2))
    pts = []
    for n, frac in (("learning_curve_0.25", .25), ("learning_curve_0.5", .5), ("gated_all5", 1.0)):
        m = M(n); pts.append((int(1920 * frac), m["cv"]["train"]["accuracy"]["mean"] * 100, m["cv"]["val"]["accuracy"]["mean"] * 100,
                              m["cv"]["val"]["accuracy"]["sd"] * 100, m["test_ensemble"]["accuracy"] * 100))
    x = [p[0] for p in pts]
    ax[0].plot(x, [p[1] for p in pts], "o-", color=BLUE, lw=2, ms=4, label="Train (CV mean)")
    ax[0].errorbar(x, [p[2] for p in pts], yerr=[p[3] for p in pts], fmt="o-", color=ORANGE, lw=2, ms=4, capsize=2, label="Validation (CV mean ± SD)")
    ax[0].plot(x, [p[4] for p in pts], "s--", color=AQUA, lw=1.5, ms=4, label="Test (ensemble)")
    ax[0].set_xscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(x); ax[0].minorticks_off()
    ax[0].set_xlabel("Training patients per fold"); ax[0].set_ylabel("Stage accuracy, %"); ax[0].legend(fontsize=6.5, loc="lower right")
    ax[0].set_title("(a) Learning curve", fontsize=8); ax[0].set_ylim(65, 100)
    for n, lab, col, ls in (("gated_all5", "Gated fusion (ours)", BLUE, "-"), ("all5_early_fusion", "Early fusion", ORANGE, "--"),
                            ("all5_late_fusion", "Late fusion", AQUA, "-"), ("single_PET", "PET only", GRAY, ":")):
        p = pd.read_csv(f"{R}/{n}/test_predictions.csv"); p = p[p.progression_label >= 0]
        fpr, tpr, _ = roc_curve(p.progression_label, p.p_progression)
        ax[1].plot(fpr, tpr, color=col, ls=ls, lw=1.6, label=f"{lab} (AUC {roc_auc_score(p.progression_label, p.p_progression):.3f})")
    ax[1].plot([0, 1], [0, 1], color="#cccccc", lw=0.8)
    ax[1].set_xlabel("False-positive rate"); ax[1].set_ylabel("True-positive rate"); ax[1].legend(fontsize=6.3, loc="lower right")
    ax[1].set_title("(b) 2-year progression ROC, test set", fontsize=8)
    save(fig, "learning_roc")


def explain():
    e = json.load(open(f"{R}/explain/explanations.json"))
    mods = ["CT", "PET", "WSI", "GEN", "CL"]; nice = ["CT", "PET", "Slides", "Genes", "Clinical"]
    fig, ax = plt.subplots(1, 4, figsize=(TW, 1.9), gridspec_kw={"width_ratios": [1, 1, 0.8, 1.25]})
    y = np.arange(5)[::-1]
    ax[0].barh(y, [e["ablation"][f"without_{m}"]["drop"] * 100 for m in mods], color=BLUE, height=0.6)
    ax[0].axvline(0, color=INK2, lw=0.6); ax[0].set_yticks(y); ax[0].set_yticklabels(nice)
    ax[0].set_xlabel("Accuracy drop, points"); ax[0].set_title("(a) Input removed", fontsize=8)
    ax[1].barh(y, [e["mean_gate"][m] for m in mods], color=BLUE, height=0.6); ax[1].set_xlim(0, 1)
    ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlabel("Mean gate value"); ax[1].set_title("(b) Gate", fontsize=8)
    at = e["attention_by_visit"]
    ax[2].bar(range(1, len(at) + 1), list(at.values()), color=BLUE, width=0.6); ax[2].set_xticks(range(1, len(at) + 1))
    ax[2].set_xlabel("Visit"); ax[2].set_title("(c) Attention $\\alpha_t$", fontsize=8)
    pi = sorted(e["clinical_permutation_importance"].items(), key=lambda kv: kv[1])
    ax[3].barh([k.replace("_", " ").replace(" pct", "") for k, _ in pi], [v * 100 for _, v in pi], color=[BLUE if v > 0 else GRAY for _, v in pi], height=0.65)
    ax[3].axvline(0, color=INK2, lw=0.6); ax[3].set_title("(d) Clinical permutation", fontsize=8)
    ax[3].set_xlabel("Accuracy drop, points"); ax[3].tick_params(axis="y", labelsize=6)
    fig.tight_layout(w_pad=0.5)
    save(fig, "explain")


def robustness():
    if not A: return
    fig, ax = plt.subplots(1, 3, figsize=(TW, 2.2), gridspec_kw={"width_ratios": [1, 1, 1]})
    ps = sorted(A["robust"], key=float)
    ax[0].errorbar([float(p) * 100 for p in ps], [A["robust"][p][0] * 100 for p in ps], yerr=[A["robust"][p][1] * 100 for p in ps],
                   fmt="o-", color=BLUE, lw=2, ms=4, capsize=2)
    ax[0].set_xlabel("Inputs dropped at test, %"); ax[0].set_ylabel("Stage accuracy, %"); ax[0].set_title("(a) Missing-input robustness", fontsize=8)
    ax[0].axhline(100 / 3, ls="--", c=INK2, lw=0.8)
    ks = sorted(A["acc_first_k_visits_multi"], key=int)
    ax[1].plot([int(k) for k in ks], [A["acc_first_k_visits_multi"][k] * 100 for k in ks], "o-", color=BLUE, lw=2, ms=4)
    ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_xlabel("First $k$ visits used")
    ax[1].set_ylabel("Accuracy, %"); ax[1].set_title("(b) Patients with ≥2 visits", fontsize=8)
    t = np.load(os.path.join(os.environ.get("ANALYSIS", "paper/analysis"), "tsne.npz"))
    for c, col, lab in ((0, BLUE, "I"), (1, ORANGE, "II"), (2, AQUA, "III–IV")):
        s = t["y"] == c
        ax[2].scatter(t["emb"][s, 0], t["emb"][s, 1], s=8, color=col, edgecolor="white", linewidth=0.3, label=f"Stage {lab}")
    ax[2].set_xticks([]); ax[2].set_yticks([]); ax[2].legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, handletextpad=0.1, columnspacing=0.6)
    ax[2].set_title("(c) t-SNE of context vector $\\mathbf{c}$", fontsize=8); ax[2].grid(False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "robustness")


def gradcam_fig():
    from mmstage.data import StageData
    from mmstage.explain import load_models, gradcam
    data = StageData("data/synthetic/synthetic.npz")
    sp = np.load(f"{R}/gated_all5/splits.npz"); test = sp["test_idx"]
    models, C = load_models(f"{R}/gated_all5", data)
    m0, (clin0, gen0) = models[0]; data.clin, data.gen = clin0.clone(), gen0
    b = data.batch(test, 3); y = data.y3.numpy()[test]
    fig, ax = plt.subplots(3, 4, figsize=(TW, 4.1))
    names = ["I", "II", "III–IV"]
    for r, cls in enumerate(range(3)):
        cand = [i for i in np.where(y == cls)[0] if b["masks"][i, 0, 0] > 0 and b["masks"][i, 0, 1] > 0]
        i = cand[2]
        pet = b["pet"][i, 0, 0].numpy(); k = tumour_slice(pet)
        for j, mod in enumerate((0, 1)):
            vol, cam = gradcam(m0, b, i, mod, 0)
            ax[r, 2 * j].imshow(up(vol[k]), cmap="gray" if mod == 0 else "magma", vmin=0, vmax=1 if mod == 0 else 0.8, interpolation="nearest")
            ax[r, 2 * j + 1].imshow(up(vol[k]), cmap="gray", vmin=0, vmax=1 if mod == 0 else 0.8, interpolation="nearest")
            c = cam[k] / max(cam[k].max(), 1e-6)
            ax[r, 2 * j + 1].imshow(up(c), cmap="jet", alpha=0.45, vmin=0, vmax=1, interpolation="nearest")
            ax[r, 2 * j].set_title(f"{['CT','PET'][mod]}, stage {names[cls]}", fontsize=7)
            ax[r, 2 * j + 1].set_title("Grad-CAM", fontsize=7)
    for a in ax.flat: a.set_xticks([]); a.set_yticks([]); a.grid(False)
    save(fig, "gradcam")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["data_examples", "comparison", "confusion", "training", "learning_roc", "explain", "robustness", "gradcam_fig"]:
        globals()[f](); print("done", f)
