"""
Model code for the Image Forgery Detection app.
Same architecture and preprocessing as the Colab notebook (sections 3-5), so the trained
checkpoints splicing_best.pt and copymove_best.pt load directly.
"""
import os
import re
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- course feature maps (notebook section 3)
ELA_QUALITY = 90
LAPLACIAN = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32)
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def ela_map(img_bgr, quality=ELA_QUALITY):
    """Error Level Analysis: |f_hat - f| after re-compressing at a fixed JPEG quality (compression lecture)."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    f_hat = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.abs(f_hat.astype(np.float32) - img_bgr.astype(np.float32)).mean(axis=2)


def median_residual(img_bgr, k=3):
    """Noise residual f - median(f) (restoration lecture: order-statistics filter)."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32) - cv2.medianBlur(g, k).astype(np.float32)


def laplacian_residual(img_bgr):
    """High-pass response of the Laplacian point-detection mask (boundary segmentation lecture)."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.filter2D(g, -1, LAPLACIAN, borderType=cv2.BORDER_REFLECT)


EXTRA = {"ela": (ela_map, 20.0), "res": (median_residual, 20.0), "lap": (laplacian_residual, 100.0)}
CHANNELS = {"rgb": [], "rgb+ela": ["ela"], "rgb+ela+res+lap": ["ela", "res", "lap"]}


def make_input(img_bgr, extras):
    """(C, H, W) float32: ImageNet-normalised RGB + course maps scaled to about [-1, 1]."""
    rgb = (cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - IMNET_MEAN) / IMNET_STD
    chans = [rgb.transpose(2, 0, 1)]
    for name in extras:
        fn, scale = EXTRA[name]
        chans.append(np.clip(fn(img_bgr) / scale, -1, 1)[None])
    return np.concatenate(chans, 0).astype(np.float32)


def contrast_stretch(x, lo_pct=1, hi_pct=99):
    """Linear contrast stretching to [0, 255] between two percentiles (enhancement lecture, display only)."""
    x = np.abs(x).astype(np.float32)
    lo, hi = np.percentile(x, (lo_pct, hi_pct))
    return np.clip((x - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def gamma_correct(x_uint8, gamma=0.6):
    """s = c * r^gamma (enhancement lecture, display only)."""
    return (255 * (x_uint8 / 255.0) ** gamma).astype(np.uint8)


# ---------------------------------------------------------------- models (notebook sections 4-5)
# SegFormer MiT-B2 configuration. Read from Hugging Face when online; the copy below is used offline.
MIT_B2 = dict(num_channels=3, num_encoder_blocks=4, depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1],
              hidden_sizes=[64, 128, 320, 512], patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
              num_attention_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4], decoder_hidden_size=768)


def b2_config():
    try:
        cfg = SegformerConfig.from_pretrained("nvidia/mit-b2")
    except Exception:
        cfg = SegformerConfig(**MIT_B2)
    cfg.num_labels = 1
    cfg.id2label, cfg.label2id = {0: "edited"}, {"edited": 0}
    return cfg


class ForgerySegFormer(nn.Module):
    """SegFormer whose first layer takes `in_ch` channels (RGB + course maps). Weights come from the checkpoint."""
    def __init__(self, in_ch):
        super().__init__()
        self.net = SegformerForSemanticSegmentation(b2_config())
        if in_ch != 3:
            name, old = next((n, m) for n, m in self.net.named_modules()
                             if isinstance(m, nn.Conv2d) and m.in_channels == 3)
            new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding)
            parent, attr = name.rsplit(".", 1)
            setattr(self.net.get_submodule(parent), attr, new)
            self.net.config.num_channels = in_ch

    def forward(self, x):
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


class CopyMoveSegFormer(nn.Module):
    """SegFormer + self-similarity layer (each position's k best matches outside its own neighbourhood)."""
    def __init__(self, in_ch, use_sim=True, k=8, exclude=2, stage=2):
        super().__init__()
        self.base = ForgerySegFormer(in_ch)
        self.use_sim, self.k, self.exclude, self.stage = use_sim, k, exclude, stage
        if use_sim:
            self.sim_head = nn.Sequential(nn.Conv2d(k, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))

    def self_similarity(self, f):
        B, C, h, w = f.shape
        f = F.normalize(f.float().flatten(2), dim=1)
        sim = torch.einsum("bcn,bcm->bnm", f, f)
        ys, xs = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
        ys, xs = ys.flatten(), xs.flatten()
        near = ((ys[:, None] - ys[None]).abs() <= self.exclude) & ((xs[:, None] - xs[None]).abs() <= self.exclude)
        sim = sim.masked_fill(near[None], -1.0)
        top = sim.topk(min(self.k, sim.shape[-1]), dim=-1).values
        return top.transpose(1, 2).reshape(B, -1, h, w)

    def forward(self, x):
        out = self.base.net(pixel_values=x, output_hidden_states=self.use_sim)
        logits = out.logits
        if self.use_sim:
            s = self.sim_head(self.self_similarity(out.hidden_states[self.stage]).to(logits.dtype))
            logits = logits + F.interpolate(s, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


INPUT = "rgb+ela+res+lap"          # winner of the notebook's ablation, used by both models

# transformers 5 renamed SegFormer's layers. Checkpoints saved with one version are translated to the
# names of the installed version, so the app runs with transformers 4.x or 5.x.
_NEW_TO_OLD = [
    (r"segformer\.stages\.(\d+)\.blocks\.(\d+)\.", r"segformer.encoder.block.\1.\2."),
    (r"segformer\.stages\.(\d+)\.patch_embeddings\.", r"segformer.encoder.patch_embeddings.\1."),
    (r"segformer\.stages\.(\d+)\.layer_norm\.", r"segformer.encoder.layer_norm.\1."),
    (r"decode_head\.linear_projections\.", r"decode_head.linear_c."),
    (r"\.layernorm_before\.", r".layer_norm_1."),
    (r"\.layernorm_after\.", r".layer_norm_2."),
    (r"\.attention\.q_proj\.", r".attention.self.query."),
    (r"\.attention\.k_proj\.", r".attention.self.key."),
    (r"\.attention\.v_proj\.", r".attention.self.value."),
    (r"\.attention\.o_proj\.", r".attention.output.dense."),
    (r"\.attention\.sequence_reduction\.sequence_reduction\.", r".attention.self.sr."),
    (r"\.attention\.sequence_reduction\.layer_norm\.", r".attention.self.layer_norm."),
    (r"\.mlp\.fc1\.", r".mlp.dense1."),
    (r"\.mlp\.fc2\.", r".mlp.dense2."),
]
_OLD_TO_NEW = [
    (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.", r"segformer.stages.\1.blocks.\2."),
    (r"segformer\.encoder\.patch_embeddings\.(\d+)\.", r"segformer.stages.\1.patch_embeddings."),
    (r"segformer\.encoder\.layer_norm\.(\d+)\.", r"segformer.stages.\1.layer_norm."),
    (r"decode_head\.linear_c\.", r"decode_head.linear_projections."),
    (r"\.layer_norm_1\.", r".layernorm_before."),
    (r"\.layer_norm_2\.", r".layernorm_after."),
    (r"\.attention\.self\.query\.", r".attention.q_proj."),
    (r"\.attention\.self\.key\.", r".attention.k_proj."),
    (r"\.attention\.self\.value\.", r".attention.v_proj."),
    (r"\.attention\.output\.dense\.", r".attention.o_proj."),
    (r"\.attention\.self\.sr\.", r".attention.sequence_reduction.sequence_reduction."),
    (r"\.attention\.self\.layer_norm\.", r".attention.sequence_reduction.layer_norm."),
    (r"\.mlp\.dense1\.", r".mlp.fc1."),
    (r"\.mlp\.dense2\.", r".mlp.fc2."),
]


def _match_key_names(state, model):
    """Rename checkpoint keys to the layer names used by the installed transformers version."""
    expected = model.state_dict().keys()
    if set(state) == set(expected):
        return state
    rules = _OLD_TO_NEW if any(".stages." in k for k in expected) else _NEW_TO_OLD
    out = {}
    for k, v in state.items():
        for pat, rep in rules:
            k = re.sub(pat, rep, k)
        out[k] = v
    return out


def _is_lfs_pointer(path):
    """True if the file is a tiny Git LFS pointer text file instead of a real checkpoint."""
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as fh:
            return fh.read(64).startswith(b"version https://git-lfs")
    except OSError:
        return False


def load_models(model_dir):
    """Returns {'splicing': model, 'copy-move': model} for the checkpoints found in model_dir."""
    extras = CHANNELS[INPUT]
    models = {}
    specs = {"splicing": ("splicing_best.pt", lambda: ForgerySegFormer(3 + len(extras))),
             "copy-move": ("copymove_best.pt", lambda: CopyMoveSegFormer(3 + len(extras), use_sim=True))}
    for task, (fname, build) in specs.items():
        path = os.path.join(model_dir, fname)
        if not os.path.exists(path) or _is_lfs_pointer(path):
            continue
        model = build()
        state = torch.load(path, map_location="cpu")
        if task == "copy-move" and not any(k.startswith("sim_head") for k in state):
            model = CopyMoveSegFormer(3 + len(extras), use_sim=False)   # trained without the similarity layer
        model.load_state_dict(_match_key_names(state, model))
        models[task] = model.to(DEVICE).eval()
    return models


# ---------------------------------------------------------------- inference + post-processing
MAX_SIDE = 1024        # larger photos are reduced (INTER_AREA) - the models were trained on images up to 640 px


def prepare(img_bgr, max_side=MAX_SIDE):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        img_bgr = cv2.resize(img_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img_bgr, scale


@torch.no_grad()
def predict(model, img_bgr, extras=None):
    """Per-pixel probability that the pixel was edited (same size as img_bgr)."""
    extras = CHANNELS[INPUT] if extras is None else extras
    h, w = img_bgr.shape[:2]
    x = torch.from_numpy(make_input(img_bgr, extras))[None]
    x = F.pad(x, (0, (-w) % 32, 0, (-h) % 32), mode="reflect").to(DEVICE)
    with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, :h, :w].cpu().numpy()


def predict_tiled(model, img_bgr, tile=640, overlap=160, extras=None, progress=None):
    """
    Full-resolution prediction: the image is scanned in tile x tile windows (the size of the training images)
    instead of being shrunk, because shrinking removes the fine JPEG-block and noise traces the model relies on.
    Overlapping windows are blended with a smooth weight so tile borders don't show.
    """
    h, w = img_bgr.shape[:2]
    if max(h, w) <= tile:
        return predict(model, img_bgr, extras)
    th, tw = min(tile, h), min(tile, w)
    step = tile - overlap
    ys = sorted(set(list(range(0, h - th, step)) + [h - th]))
    xs = sorted(set(list(range(0, w - tw, step)) + [w - tw]))
    win = np.outer(np.hanning(th + 2)[1:-1], np.hanning(tw + 2)[1:-1]).astype(np.float32) + 1e-3
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    n, done = len(ys) * len(xs), 0
    for y in ys:
        for x in xs:
            acc[y:y + th, x:x + tw] += predict(model, img_bgr[y:y + th, x:x + tw], extras) * win
            wsum[y:y + th, x:x + tw] += win
            done += 1
            if progress:
                progress(done / n)
    return acc / wsum


def postprocess(prob, seed_t=0.8, grow_t=0.4, min_area_frac=0.005):
    """
    Heat-map -> clean binary mask, using the course's segmentation and description lectures:
      1. thresholding at grow_t (region-based segmentation)
      2. region growing: keep only connected regions that contain a confident seed pixel (>= seed_t)
      3. connected-component analysis: drop regions smaller than min_area_frac of the image (area descriptor)
    Returns the mask and a list of region descriptors.
    """
    candidate = (prob >= grow_t).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    mask = np.zeros_like(candidate)
    regions = []
    for i in range(1, n):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_frac * prob.size or prob[comp].max() < seed_t:
            continue
        mask[comp] = 1
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = cv2.arcLength(max(cnts, key=cv2.contourArea), True)
        regions.append(dict(area_pct=100 * area / prob.size, mean_prob=float(prob[comp].mean()),
                            compactness=area / max(perim, 1) ** 2,
                            bbox=(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]))))
    return mask, sorted(regions, key=lambda r: -r["area_pct"])


def strongest_spot(prob, grow_t=0.4):
    """The connected region (prob >= grow_t) around the single highest pixel: its peak, area (% of image) and box.
    Used to explain a high 'max probability' that the post-processing did not keep."""
    y, x = np.unravel_index(int(prob.argmax()), prob.shape)
    if prob[y, x] < grow_t:
        return dict(peak=float(prob[y, x]), area_pct=0.0, bbox=(int(x), int(y), 1, 1))
    n, labels, stats, _ = cv2.connectedComponentsWithStats((prob >= grow_t).astype(np.uint8), connectivity=8)
    i = labels[y, x]
    return dict(peak=float(prob[y, x]), area_pct=100 * float(stats[i, cv2.CC_STAT_AREA]) / prob.size,
                bbox=(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])))


def overlay(img_bgr, mask, prob=None, color=(0, 0, 255), alpha=0.35):
    """Image with the detected regions tinted and outlined (RGB, for display)."""
    out = img_bgr.copy()
    if prob is not None:                      # tint only pixels with a real probability, so clean images stay clean
        heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        a = (alpha * np.clip((prob - 0.1) / 0.4, 0, 1))[..., None]
        out = (out * (1 - a) + heat * a).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, max(2, round(max(out.shape[:2]) / 300)))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def heatmap_image(prob, bar_height=None):
    """Probability map on its own (inferno colour scale: black = 0, yellow = 1) with a scale bar underneath (RGB)."""
    h, w = prob.shape
    heat = cv2.applyColorMap((np.clip(prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    bh = bar_height or max(18, h // 25)
    bar = cv2.applyColorMap(np.tile(np.linspace(0, 255, w).astype(np.uint8), (bh, 1)), cv2.COLORMAP_INFERNO)
    fs = bh / 30
    cv2.putText(bar, "0", (4, int(bh * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, "1", (w - int(20 * fs) - 4, int(bh * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.cvtColor(np.vstack([heat, bar]), cv2.COLOR_BGR2RGB)
