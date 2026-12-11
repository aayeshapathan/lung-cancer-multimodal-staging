"""Extra test-set analyses for the report, using the saved 5 fold models of the synthetic run.
Run from the repository root:  python3 paper/scripts/analysis.py"""
import json, sys, os
import numpy as np, torch
sys.path.insert(0, os.getcwd())
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, f1_score
from sklearn.manifold import TSNE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from mmstage.data import StageData
from mmstage.explain import load_models
R=os.environ.get("RESULTS", "results_synthetic")

OUT = os.environ.get("ANALYSIS", "paper/analysis"); os.makedirs(OUT, exist_ok=True)
data = StageData("data/synthetic/synthetic.npz")
test = np.load(f"{R}/gated_all5/splits.npz")["test_idx"]
models, _ = load_models(f"{R}/gated_all5", data)
y = data.y3.numpy()[test]
torch.manual_seed(0); rng = np.random.default_rng(0)


def run(mod_b=None):
    P, PR, C = [], [], []
    for m, (clin, gen) in models:
        data.clin, data.gen = clin.clone(), gen
        b = data.batch(test)
        if mod_b: b = mod_b(b)
        cap = {}
        h = m.head_stage.register_forward_hook(lambda mod, inp, out: cap.__setitem__("c", inp[0]))
        with torch.no_grad():
            o = m(b)
        h.remove()
        P.append(o["logits"].softmax(-1)); PR.append(torch.sigmoid(o["prog_logit"])); C.append(cap["c"])
    return torch.stack(P).mean(0).numpy(), torch.stack(PR).mean(0).numpy(), torch.stack(C).mean(0).numpy(), b


P, PR, C, b = run()
res = {"acc": accuracy_score(y, P.argmax(1))}
pv = data.prog_valid.numpy()[test].astype(bool); py = data.prog.numpy()[test]
fpr, tpr, _ = roc_curve(py[pv], PR[pv]); res["prog_auc"] = roc_auc_score(py[pv], PR[pv])
np.savez(f"{OUT}/roc.npz", fpr=fpr, tpr=tpr)

# accuracy by number of visits
nv = data.visit_mask.numpy()[test].sum(1)
res["acc_by_nvisits"] = {int(k): [float(accuracy_score(y[nv == k], P[nv == k].argmax(1))), int((nv == k).sum())] for k in range(1, 5)}

# truncate to first k visits (patients with >= 2 visits)
multi = nv >= 2
def trunc(k):
    def f(b):
        b = dict(b); vm = b["visit_mask"].clone(); vm[:, k:] = False
        b["visit_mask"] = vm; b["masks"] = b["masks"] * vm[..., None].float(); return b
    return f
res["acc_first_k_visits_multi"] = {}
for k in range(1, 5):
    Pk, _, _, _ = run(trunc(k))
    res["acc_first_k_visits_multi"][k] = float(accuracy_score(y[multi], Pk[multi].argmax(1)))

# accuracy by number of modalities available (patient level)
avail = (b["masks"].numpy().max(1) > 0).sum(1)
res["acc_by_nmod"] = {int(k): [float(accuracy_score(y[avail == k], P[avail == k].argmax(1))), int((avail == k).sum())]
                      for k in np.unique(avail)}

# random missingness at test time
def drop(p, seed):
    g = torch.Generator().manual_seed(seed)
    def f(b):
        b = dict(b); m = b["masks"]
        keep = (torch.rand(m.shape, generator=g) > p).float()
        keep[..., 4] = torch.where(torch.rand(m.shape[:2], generator=g) > p, 1.0, 0.0)
        d = m * keep
        none = (d.sum(-1, keepdim=True) == 0) & (m.sum(-1, keepdim=True) > 0)
        b["masks"] = torch.where(none, m * torch.tensor([0, 0, 0, 0, 1.0]), d); return b
    return f
res["robust"] = {}
for p in [0.0, 0.2, 0.4, 0.6, 0.8]:
    accs = []
    for s in range(2):
        Pp, _, _, _ = run(drop(p, s)); accs.append(accuracy_score(y, Pp.argmax(1)))
    res["robust"][p] = [float(np.mean(accs)), float(np.std(accs))]

# t-SNE of the patient context vector
emb = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(C)
np.savez(f"{OUT}/tsne.npz", emb=emb, y=y)

# classical baselines on hand-made features (same split; fit on the 2400 development patients)
z = np.load("data/synthetic/synthetic.npz")
N = data.N
def feats():
    vm = z["visit_mask"]; last = vm.sum(1) - 1
    clin_last = z["clin"][np.arange(N), last]
    def img(v, mk):
        f = np.full((N, 3), np.nan)
        for i in range(N):
            ts = np.where(mk[i])[0]
            if len(ts):
                x = v[i, ts[-1]].astype(float) / 255; f[i] = [x.mean(), x.max(), (x > 0.7).mean()]
        return f
    wsi = np.where(z["wsi_mask"][:, None], (z["wsi"].astype(float) * (np.arange(4)[None, :, None] < z["wsi_n"][:, None, None])).sum(1) / np.maximum(z["wsi_n"], 1)[:, None], np.nan)
    gen = np.where(z["gen_mask"][:, None], z["gen"], np.nan)
    return clin_last, img(z["ct"], z["ct_mask"]), img(z["pet"], z["pet_mask"]), wsi, gen
cl, ct, pet, wsi, gen = feats()
dev = np.setdiff1d(np.arange(N), test); Y = data.y3.numpy()
# reduce WSI and genes with PCA fitted on development patients that have them
def pca(X, k):
    ok = ~np.isnan(X[:, 0]); d_ok = np.intersect1d(np.where(ok)[0], dev)
    p = PCA(k, random_state=0).fit(X[d_ok]); out = np.full((N, k), np.nan); out[ok] = p.transform(X[ok]); return out
Xall = np.hstack([cl, ct, pet, pca(wsi, 32), pca(gen, 32)])
hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0).fit(Xall[dev], Y[dev])
ph = hgb.predict(Xall[test])
Xi = np.where(np.isnan(Xall), np.nanmean(Xall[dev], 0), Xall); Xi = np.hstack([Xi, np.isnan(Xall).astype(float)])
sc = StandardScaler().fit(Xi[dev]); lr = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(Xi[dev]), Y[dev])
pl = lr.predict(sc.transform(Xi[test]))
res["baselines"] = {"hgb": [float(accuracy_score(y, ph)), float(f1_score(y, ph, average="macro"))],
                    "logreg": [float(accuracy_score(y, pl)), float(f1_score(y, pl, average="macro"))]}
json.dump(res, open(f"{OUT}/analysis.json", "w"), indent=1)
print(json.dumps(res, indent=1))
