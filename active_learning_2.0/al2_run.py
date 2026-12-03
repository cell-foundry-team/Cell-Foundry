"""Active learning 2.0: predict with the three FINE-TUNED models on the unannotated porcine bright-field images
and rank the cells by how many models agree.

  cpsam-ft-raw-v1-s0      Cellpose-SAM, trained on raw images        -> preprocessing: none
  cpdino-vitb-ft-raw-v1-s0  CP-DINO ViT-B, trained on raw images      -> preprocessing: none
  cpdino-ft-clahe-v1-s0   CP-DINO ViT-L, trained on IMES-CLAHE       -> preprocessing: imes_clahe

The images have NO annotations, so every predicted cell is a candidate (the old cycle 0 compared with annotations).
Ranking: cells found by all 3 models first, then 2, then 1; inside a group by mean confidence.
Candidates are proposals for the expert, not new ground truth.

Safety (the same rules as the earlier fine-tuning work):
  * the weights are loaded with every key checked (no silent fallback to a default Cellpose model);
  * the weights' SHA-256 are compared with SHA256SUMS.txt, the image list is fingerprinted;
  * no image may be in the split porcine_bf_v1 (its test images stay out of every export and retraining);
  * with --annotated-dir, no image may have the same pixels as an annotated image, whatever its file name;
  * every run writes to a new --out folder; cached masks are reused only inside that folder.

Run with the Cellpose environment (cellpose 4.2.1.1):
    uv run --no-sync --project cellpose-env python active_learning_2.0/al2_run.py \\
        --images <data>/Porcine_brightfield_only_images --weights <finetuned_models> --out <outside repo>/al2_run1
"""
import argparse, csv, hashlib, json, platform, sys, time
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
# same imes_clahe as the fine-tuning scripts (imported, not copied)
sys.path.insert(0, str(REPO / "experiments" / "cpdino_vitb_finetune_v1" / "scripts"))
from imes_preprocess import imes_clahe  # noqa: E402

PREPROCESS = {"none": lambda x: x, "imes_clahe": imes_clahe}
MODELS = {  # label -> (weights file, preprocessing)
    "cpsam-ft-raw-v1-s0": ("cpsam-ft-raw-v1-s0", "none"),
    "cpdino-vitb-ft-raw-v1-s0": ("cpdino-vitb-ft-raw-v1-s0", "none"),
    "cpdino-ft-clahe-v1-s0": ("cpdino-ft-clahe-v1-s0", "imes_clahe"),
}
SHORT = {"cpsam-ft-raw-v1-s0": "cpsam", "cpdino-vitb-ft-raw-v1-s0": "vitb", "cpdino-ft-clahe-v1-s0": "vitl"}
OPTIONAL_KEYS = {"diam_labels", "diam_mean"}

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, help="folder with the unannotated *.png images (IMES data, keep it outside the repo)")
ap.add_argument("--weights", required=True, help="folder with the three weight files and SHA256SUMS.txt (keep it outside the repo)")
ap.add_argument("--split", default=str(REPO / "splits" / "porcine_bf_v1.json"))
ap.add_argument("--annotated-dir", default=None,
                help="folder with the annotated images (*_image.*); stops if an unannotated image has exactly the same pixels as one "
                     "of them (a re-saved copy is caught, a cropped or rescaled one is not). Optional, but recommended.")
ap.add_argument("--out", required=True, help="new folder for this run, OUTSIDE the repo (outputs contain IMES images)")
ap.add_argument("--limit", type=int, default=None, help="only the first N images (quick test)")
ap.add_argument("--top-n", type=int, default=100)
ap.add_argument("--per-image-cap", type=int, default=3)
ap.add_argument("--min-models", type=int, default=3, choices=[1, 2, 3],
                help="review package only keeps cells found by at least this many models (3 = all models agree)")
ap.add_argument("--agree-iou", type=float, default=0.30)
ap.add_argument("--min-area", type=int, default=150)
ap.add_argument("--flow-threshold", type=float, default=0.4)
ap.add_argument("--cellprob-threshold", type=float, default=0.0)
ap.add_argument("--no-overlays", action="store_true", help="skip the full-image outline pictures")
ap.add_argument("--no-caption", action="store_true", help="no id/model text in the thumbnails (for expert review)")
a = ap.parse_args()

OUT = Path(a.out)
if OUT.resolve().is_relative_to(REPO):
    raise SystemExit(f"{OUT} is inside the repo; the outputs contain IMES images. Use a folder outside the repo.")
if OUT.exists() and any(OUT.iterdir()) and not (OUT / "masks").exists():
    raise SystemExit(f"{OUT} exists and is not an earlier run of this script; use a new folder.")
for d in ("masks", "candidate_masks", "consensus_masks", "overlays", "thumbnails", "reports"):
    (OUT / d).mkdir(parents=True, exist_ok=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(path):
    """SHA-256 of the decoded RGB pixels (and the shape): the same picture saved twice gives the same hash."""
    try:
        arr = np.array(Image.open(path).convert("RGB"))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"cannot read {path} for the duplicate check: {type(e).__name__}: {e}")
    return hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()


# ------------------------------------------------------------------ inputs and guards
imgs = sorted(Path(a.images).glob("*.png"))
if a.limit:
    imgs = imgs[: a.limit]
if not imgs:
    raise SystemExit(f"no PNG images in {a.images}")
split = json.load(open(a.split))
split_names = {n for v in split["splits"].values() for n in v}
clash = [p.name for p in imgs if p.stem in split_names or p.stem.replace("_image", "") in split_names]
if clash:
    raise SystemExit(f"images that are in split {split['name']} (never use them here): {clash[:5]}")
print(f"{len(imgs)} images, none in split {split['name']} ({split['fingerprint']})", flush=True)
if a.annotated_dir:
    ann_files = sorted(p for p in Path(a.annotated_dir).glob("*_image.*") if p.suffix.lower() in (".png", ".tif", ".tiff", ".jpg", ".jpeg"))
    if not ann_files:
        raise SystemExit(f"no annotated images (*_image.png/.tif) found in {a.annotated_dir}; the duplicate check would check nothing")
    ann_hash = {pixel_hash(p): p.name for p in ann_files}
    dup = [f"{p.name} = {ann_hash[h]}" for p in imgs for h in [pixel_hash(p)] if h in ann_hash]
    if dup:
        raise SystemExit(f"images with the same pixels as an annotated image (never use them here): {dup[:5]}")
    print(f"duplicate check: none of the {len(imgs)} images has the same pixels as one of the {len(ann_files)} annotated images", flush=True)
else:
    print("duplicate check against annotated images skipped (no --annotated-dir)", flush=True)

sums = {}
for line in open(Path(a.weights) / "SHA256SUMS.txt"):
    h, n = line.split()
    sums[Path(n).name] = h
weights = {}
for label, (fn, _) in MODELS.items():
    p = Path(a.weights) / fn
    if not p.is_file():
        raise SystemExit(f"weights missing: {p}")
    h = sha256(p)
    if h != sums.get(fn):
        raise SystemExit(f"checksum mismatch for {fn}: {h} != {sums.get(fn)}")
    weights[label] = (p, h)
    print(f"  weights ok: {fn} {h[:12]}…", flush=True)

from cellpose import models as cpm, io as cpio
import torch

use_gpu = torch.backends.mps.is_available() or torch.cuda.is_available()


def load_cellpose(path):
    """CellposeModel from a weights file; stops on any missing/unexpected key (Cellpose itself would only warn)."""
    cp = cpm.CellposeModel(gpu=use_gpu, pretrained_model=str(path))
    if Path(cp.pretrained_model).resolve() != Path(path).resolve():
        raise SystemExit(f"Cellpose loaded {cp.pretrained_model} instead of {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved = {k[7:] if k.startswith("module.") else k: v for k, v in saved.items()}
    loaded = cp.net.state_dict()
    missing = sorted(set(loaded) - set(saved) - OPTIONAL_KEYS)
    unexpected = sorted(set(saved) - set(loaded))
    if missing or unexpected:
        raise SystemExit(f"weights do not match the network: missing {missing[:3]}, unexpected {unexpected[:3]}")
    for k, v in saved.items():
        if not torch.equal(loaded[k].cpu(), v.to(loaded[k].dtype)):
            raise SystemExit(f"weight '{k}' differs from the file after loading")
    return cp


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------------ predict (cached per model/image)
preds = {}  # (label, stem) -> (masks uint16, mean cell prob per label)
for label, (wp, _) in weights.items():
    (OUT / "masks" / label).mkdir(exist_ok=True)
    def cache_ok(c):
        """A cache file counts only if it opens completely (a stopped run can leave a half-written one)."""
        try:
            z = np.load(c)
            z["masks"], z["prob"]
            return True
        except Exception:  # noqa: BLE001
            if c.exists():
                print(f"  bad cache file removed: {c.name}", flush=True)
                c.unlink()
            return False

    # The cache must belong to exactly these weights and settings; otherwise stop (never reuse old masks silently).
    meta_now = dict(label=label, weights_sha256=weights[label][1], preprocess=MODELS[label][1],
                    flow_threshold=a.flow_threshold, cellprob_threshold=a.cellprob_threshold)
    meta_file = OUT / "masks" / label / "cache_meta.json"
    has_cache = any((OUT / "masks" / label).glob("*.npz"))
    if meta_file.exists():
        meta_old = json.loads(meta_file.read_text())
    elif has_cache:  # run made before cache_meta.json existed: take the values from its summary.json
        try:
            sj = json.loads((OUT / "reports" / "summary.json").read_text())
            m = sj["models"][SHORT[label]]
            meta_old = dict(label=m["label"], weights_sha256=m["weights_sha256"], preprocess=m["preprocess"],
                            flow_threshold=sj["settings"]["flow_threshold"],
                            cellprob_threshold=sj["settings"]["cellprob_threshold"])
        except Exception:  # noqa: BLE001
            raise SystemExit(f"{OUT / 'masks' / label} has cached masks but no cache_meta.json or readable summary.json; "
                             "cannot tell which weights made them. Use a new --out folder.")
    else:
        meta_old = None
    if meta_old is not None and meta_old != meta_now:
        diff = {k: (meta_old.get(k), meta_now[k]) for k in meta_now if meta_old.get(k) != meta_now[k]}
        raise SystemExit(f"[{label}] cached masks were made with different weights or settings (old, new): {diff}. "
                         "Use a new --out folder, or delete this model's masks folder to recompute it.")
    meta_file.write_text(json.dumps(meta_now, indent=1))

    todo = [p for p in imgs if not cache_ok(OUT / "masks" / label / f"{p.stem}_{label}.npz")]
    model = load_cellpose(wp) if todo else None
    pre = PREPROCESS[MODELS[label][1]]
    print(f"[{label}] preprocess {MODELS[label][1]}, {len(todo)} to run, {len(imgs) - len(todo)} cached", flush=True)
    for i, p in enumerate(imgs, 1):
        cache = OUT / "masks" / label / f"{p.stem}_{label}.npz"
        if cache.exists():
            z = np.load(cache)
            preds[(label, p.stem)] = (z["masks"], z["prob"])
            continue
        raw = cpio.imread(str(p))
        img = pre(raw)
        t0 = time.time()
        masks, flows, _ = model.eval(img, batch_size=8, flow_threshold=a.flow_threshold,
                                     cellprob_threshold=a.cellprob_threshold,
                                     channel_axis=-1 if img.ndim == 3 else None)
        masks = np.asarray(masks).astype(np.uint16)
        if masks.shape != raw.shape[:2]:
            raise SystemExit(f"{p.name}: mask shape {masks.shape} != image {raw.shape[:2]}")
        cp = sigmoid(np.asarray(flows[2], dtype=np.float32))
        n = int(masks.max())
        prob = np.array(ndi.mean(cp, labels=masks, index=np.arange(1, n + 1)), dtype=np.float32) if n else np.zeros(0, np.float32)
        tmp = cache.with_name(cache.stem + ".tmp.npz")
        np.savez_compressed(tmp, masks=masks, prob=prob)
        tmp.rename(cache)  # atomic: the cache file is either complete or absent
        preds[(label, p.stem)] = (masks, prob)
        print(f"  [{SHORT[label]}] {i}/{len(imgs)} {p.stem}: {n} cells ({time.time()-t0:.1f}s)", flush=True)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

def read_rgb(path, tries=4):
    """Re-reading a file from the iCloud-synced Documents folder can fail once; retry, then use Cellpose's reader."""
    for t in range(tries):
        try:
            return np.array(Image.open(path).convert("RGB"))
        except Exception as e:  # noqa: BLE001
            print(f"  (retry {t + 1}/{tries}) could not open {Path(path).name}: {type(e).__name__}", flush=True)
            time.sleep(2)
    img = cpio.imread(str(path))
    return img[..., :3] if img.ndim == 3 else np.stack([img] * 3, -1)


COL = {3: (255, 215, 0), 2: (255, 140, 0), 1: (255, 40, 40)}  # outline colour by how many models found the cell

# ------------------------------------------------------------------ cluster the three models' cells
labels = list(MODELS)
rows = []
per_image = []
for p in imgs:
    st = p.stem
    cells = []  # (label, id, area, conf)
    info = {}
    for lb in labels:
        masks, prob = preds[(lb, st)]
        n = int(masks.max())
        areas = np.bincount(masks.ravel(), minlength=n + 1)
        info[lb] = (masks, areas, prob)
        for j in range(1, n + 1):
            if areas[j] >= a.min_area:
                cells.append((float(prob[j - 1]), lb, j))
    cells.sort(reverse=True)  # most confident first
    used = set()
    groups = []
    for conf, lb, j in cells:
        if (lb, j) in used:
            continue
        used.add((lb, j))
        member = {lb: (j, conf)}
        region = info[lb][0] == j
        for ob in labels:
            if ob == lb:
                continue
            om, oa, op = info[ob]
            ov = np.bincount(om[region].ravel(), minlength=int(om.max()) + 1)
            ov[0] = 0
            if not ov.sum():
                continue
            k = int(ov.argmax())
            if (ob, k) in used or oa[k] < a.min_area:
                continue
            iou = ov[k] / (info[lb][1][j] + oa[k] - ov[k])
            if iou >= a.agree_iou:
                member[ob] = (k, float(op[k - 1]))
                used.add((ob, k))
        groups.append(member)
    H, W = info[labels[0]][0].shape
    n_by = {1: 0, 2: 0, 3: 0}
    labs = {n: np.zeros((H, W), np.uint16) for n in (1, 2, 3)}  # cells found by n models, one label each
    cons = labs[3]  # every cell all three models agree on
    for g in groups:
        best = max(g, key=lambda b: g[b][1])  # outline from the most confident member
        j = g[best][0]
        region = info[best][0] == j
        ys, xs = np.nonzero(region)
        n_by[len(g)] += 1
        L = labs[len(g)]
        L[region & (L == 0)] = n_by[len(g)]
        rows.append(dict(image=st, n_models=len(g), models="+".join(SHORT[b] for b in labels if b in g),
                         conf_mean=float(np.mean([v[1] for v in g.values()])), outline_from=SHORT[best],
                         area_px=int(info[best][1][j]), x0=int(xs.min()), y0=int(ys.min()),
                         x1=int(xs.max()) + 1, y1=int(ys.max()) + 1, _best=best, _j=j, _H=H, _W=W, _path=p,
                         **{f"conf_{SHORT[b]}": (round(g[b][1], 3) if b in g else "") for b in labels}))
    tifffile.imwrite(OUT / "consensus_masks" / f"{st}_consensus.tif", cons)
    if not a.no_overlays:  # the whole image with every cell outlined: gold = all 3 models, orange = 2, red = 1
        ov = read_rgb(p).copy()
        for n in (1, 2, 3):
            ov[find_boundaries(labs[n], mode="inner")] = COL[n]
        Image.fromarray(ov).save(OUT / "overlays" / f"{st}_overlay.png")
    per_image.append(dict(image=st, **{f"cells_{SHORT[b]}": int(info[b][0].max()) for b in labels},
                          groups=len(groups), by_3=n_by[3], by_2=n_by[2], by_1=n_by[1]))

# ------------------------------------------------------------------ selection and export
rows.sort(key=lambda r: (r["n_models"], r["conf_mean"]), reverse=True)
chosen, cnt = [], {}
for r in rows:
    if r["n_models"] < a.min_models:
        continue
    if cnt.get(r["image"], 0) >= a.per_image_cap:
        continue
    chosen.append(r)
    cnt[r["image"]] = cnt.get(r["image"], 0) + 1
    if len(chosen) >= a.top_n:
        break

CROP = 256
csv_rows, lab_imgs = [], {}
for k, r in enumerate(chosen, 1):
    cid = f"C{k:03d}"
    H, W = r["_H"], r["_W"]
    region = preds[(r["_best"], r["image"])][0] == r["_j"]
    cx, cy = (r["x0"] + r["x1"]) // 2, (r["y0"] + r["y1"]) // 2
    cl = int(np.clip(cx - CROP // 2, 0, W - CROP)); ct = int(np.clip(cy - CROP // 2, 0, H - CROP))
    img = read_rgb(r["_path"])
    tile = img[ct:ct + CROP, cl:cl + CROP].copy()
    b = ndi.binary_dilation(find_boundaries(region[ct:ct + CROP, cl:cl + CROP], mode="inner"), iterations=1)
    tile[b] = COL[r["n_models"]]
    pil = Image.fromarray(tile).resize((CROP * 2, CROP * 2), Image.NEAREST)
    if not a.no_caption:
        ImageDraw.Draw(pil).text((6, 4), f"{cid} {r['models']} p={r['conf_mean']:.2f}", fill=(255, 255, 255))
    tname = f"{cid}__{r['image']}.png"  # candidate number + the image it comes from
    pil.save(OUT / "thumbnails" / tname)
    lab_imgs.setdefault(r["image"], np.zeros((H, W), np.uint16))[region] = k
    csv_rows.append(dict(candidate_id=cid, image=r["image"], n_models=r["n_models"], models=r["models"],
                         conf_mean=round(r["conf_mean"], 3), conf_cpsam=r["conf_cpsam"], conf_vitb=r["conf_vitb"],
                         conf_vitl=r["conf_vitl"], outline_from=r["outline_from"], area_px=r["area_px"],
                         bbox_x=r["x0"], bbox_y=r["y0"], bbox_w=r["x1"] - r["x0"], bbox_h=r["y1"] - r["y0"],
                         crop_x=cl, crop_y=ct, crop_w=CROP, crop_h=CROP, thumbnail=tname, decision="", notes=""))
for st, lab in lab_imgs.items():
    tifffile.imwrite(OUT / "candidate_masks" / f"{st}_candidates.tif", lab)


def write_csv(path, rs, drop=()):
    rs = [{k: v for k, v in r.items() if not k.startswith("_") and k not in drop} for r in rs]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0].keys()) if rs else ["empty"])
        w.writeheader(); w.writerows([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rs])


write_csv(OUT / "review.csv", csv_rows)
write_csv(OUT / "reports" / "all_candidates.csv", rows)
write_csv(OUT / "reports" / "per_image.csv", per_image)
if csv_rows:
    n = min(20, len(csv_rows)); cols = 5; rn = (n + cols - 1) // cols; s = 256
    sheet = Image.new("RGB", (cols * s, rn * s))
    for i in range(n):
        sheet.paste(Image.open(OUT / "thumbnails" / csv_rows[i]["thumbnail"]).resize((s, s)), ((i % cols) * s, (i // cols) * s))
    sheet.save(OUT / "reports" / "contact_sheet_top20.png")

summary = dict(
    date=time.strftime("%Y-%m-%d %H:%M"), n_images=len(imgs), images_fingerprint=hashlib.sha256("".join(f"{p.name}:{sha256(p)}" for p in imgs).encode()).hexdigest(),
    split_checked=dict(name=split["name"], fingerprint=split["fingerprint"], images_in_split=0),
    models={SHORT[l]: dict(label=l, preprocess=MODELS[l][1], weights_sha256=weights[l][1]) for l in labels},
    settings=dict(flow_threshold=a.flow_threshold, cellprob_threshold=a.cellprob_threshold, min_area=a.min_area,
                  agree_iou=a.agree_iou, top_n=a.top_n, per_image_cap=a.per_image_cap),
    cell_groups_total=len(rows), by_3_models=sum(r["n_models"] == 3 for r in rows),
    by_2_models=sum(r["n_models"] == 2 for r in rows), by_1_model=sum(r["n_models"] == 1 for r in rows),
    min_models_for_review=a.min_models, in_review_package=len(chosen), review_package_by_3=sum(r["n_models"] == 3 for r in chosen),
    review_package_images=len(cnt), versions=dict(python=platform.python_version(), torch=torch.__version__),
)
json.dump(summary, open(OUT / "reports" / "summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
