"""
Whole-slide images (.svs/.tif/.ndpi/...) -> one feature file per slide for prepare_real_data.py --wsi_features.

For each slide: find tissue on a thumbnail (saturation + Otsu), cut non-overlapping 224x224 patches at
~20x (0.5 um/pixel), encode them with a frozen network and save the [n_patches, d] array as <slide>.npy.
The slide embedding used by the model is the mean of the patch features.

Encoders
  resnet50_trunc (default)  ImageNet ResNet-50 cut after layer3 -> 1024-d (the CLAM baseline; torchvision weights)
  timm:<name>               any timm model, e.g. timm:hf-hub:MahmoodLab/UNI (needs Hugging Face access approval)
  none                      random weights; only for testing that the pipeline runs

Usage
  python3 extract_wsi_features.py --slides /data/TCGA-LUAD/slides --out data/wsi_features --max_patches 2000
Needs: pip install openslide-python openslide-bin torchvision   (and timm for timm: encoders). A GPU helps a lot.
"""
import argparse, os
import numpy as np
import torch

EXT = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".vms", ".bif")


def build_encoder(name):
    if name.startswith("timm:"):
        import timm
        m = timm.create_model(name[5:], pretrained=True, num_classes=0)
        cfg = m.pretrained_cfg
        return m, cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    import torchvision
    w = None if name == "none" else torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    r = torchvision.models.resnet50(weights=w)
    m = torch.nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3,
                            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    return m, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tissue_coords(slide, patch_px_level0, thumb_max=2048):
    from skimage.filters import threshold_otsu
    W, H = slide.dimensions
    scale = max(W, H) / thumb_max
    th = np.asarray(slide.get_thumbnail((int(W / scale), int(H / scale))).convert("HSV"))[..., 1].astype(float)
    t = threshold_otsu(th) if th.max() > th.min() else 255
    mask = th > max(t, 20)
    step = patch_px_level0 / scale
    coords = []
    for y in np.arange(0, H - patch_px_level0 + 1, patch_px_level0):
        for x in np.arange(0, W - patch_px_level0 + 1, patch_px_level0):
            cy, cx = int((y + patch_px_level0 / 2) / scale), int((x + patch_px_level0 / 2) / scale)
            y0, x0 = int(y / scale), int(x / scale)
            block = mask[y0: y0 + max(1, int(step)), x0: x0 + max(1, int(step))]
            if cy < mask.shape[0] and cx < mask.shape[1] and block.size and block.mean() > 0.5:
                coords.append((int(x), int(y)))
    return coords


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="resnet50_trunc")
    ap.add_argument("--mpp", type=float, default=0.5, help="target microns per pixel (0.5 ~ 20x)")
    ap.add_argument("--patch", type=int, default=224)
    ap.add_argument("--max_patches", type=int, default=2000, help="random subset per slide (0 = all)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import openslide
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    enc, mean, std = build_encoder(a.encoder); enc = enc.eval().to(dev)
    mean, std = torch.tensor(mean, device=dev)[:, None, None], torch.tensor(std, device=dev)[:, None, None]
    rng = np.random.default_rng(a.seed)
    paths = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.slides) for f in fs if f.lower().endswith(EXT))
    print(f"{len(paths)} slides, encoder {a.encoder} on {dev}")
    for n, p in enumerate(paths, 1):
        name = os.path.basename(p).rsplit(".", 1)[0]
        out = os.path.join(a.out, name + ".npy")
        if os.path.exists(out):
            continue
        try:
            s = openslide.OpenSlide(p)
            mpp0 = float(s.properties.get(openslide.PROPERTY_NAME_MPP_X, 0.25) or 0.25)
            down = a.mpp / mpp0                                    # level-0 pixels per output pixel
            level = s.get_best_level_for_downsample(down)
            lvl_down = s.level_downsamples[level]
            read_px = int(round(a.patch * down / lvl_down))        # patch size at the chosen level
            coords = tissue_coords(s, int(round(a.patch * down)))
            if a.max_patches and len(coords) > a.max_patches:
                coords = [coords[i] for i in rng.choice(len(coords), a.max_patches, replace=False)]
            feats = []
            for b in range(0, len(coords), a.batch):
                ims = [np.asarray(s.read_region(c, level, (read_px, read_px)).convert("RGB").resize((a.patch, a.patch)))
                       for c in coords[b: b + a.batch]]
                x = torch.tensor(np.stack(ims), device=dev).permute(0, 3, 1, 2).float().div(255)
                with torch.no_grad():
                    feats.append(enc((x - mean) / std).float().cpu().numpy())
            if not feats:
                print(f"[{n}/{len(paths)}] {name}: no tissue found, skipped"); continue
            np.save(out, np.concatenate(feats).astype(np.float16))
            print(f"[{n}/{len(paths)}] {name}: {len(coords)} patches", flush=True)
        except Exception as e:
            print(f"[{n}/{len(paths)}] {name}: failed ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
