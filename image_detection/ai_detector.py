"""
AI-generated image check - same pipeline as section 6 of the Colab notebook.

1. Detector: Community Forensics ViT-S/16 (Park & Owens, CVPR 2025), weights OwensLab/commfor-model-384 (MIT licence),
   used as released (weights never changed). Logit > 0 = AI-generated.
   Rule from notebook 6.7 (ai_course_parts_v2.npz): the detector looks at 5 crops at FULL resolution (centre + 4
   corners, no shrinking) and the most suspicious crop decides - shrinking the image destroyed the generator traces,
   above all in AI images edited/exported in a design program (caught 43% -> 82%).
2. Course parts learned in notebook 6.5 / 6.7 (stored as plain numbers in models/):
   A) Fourier features of the median-filter noise residual + a 2-weight fusion with the detector logit
      (Image Restoration: periodic noise appears as peaks in the spectrum).
   B) a decision threshold chosen from the JPEG quality read from the file's quantization table
      (Image Compression: quantization tables).
   A is used for uncompressed / high-quality files (where it was validated), B for compressed JPEGs, because
   compression wipes out the fine periodic traces that A relies on.
"""
import io
import json
import os
import shutil

import cv2
import numpy as np
import torch
from PIL import Image

DETECTOR_REPO = "OwensLab/commfor-model-384"
WEIGHTS_FILE = "commfor-model-384.safetensors"
PARTS_FILES = ["ai_course_parts_v2.npz", "ai_course_parts.npz"]     # v2 (6.7) preferred
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- detector
def load_detector(model_dir):
    """Community Forensics ViT-S/16 at 384 px. Weights are downloaded from Hugging Face once and kept in model_dir."""
    import timm
    from safetensors.torch import load_file
    local = os.path.join(model_dir, WEIGHTS_FILE)
    if not os.path.exists(local):
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(DETECTOR_REPO, "model.safetensors"), local)   # needs internet the first time only
    net = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
    state = {k.removeprefix("vit."): v for k, v in load_file(local).items()}
    net.load_state_dict(state, strict=True)
    return net.to(DEVICE).eval()


def _detector_input(img_rgb):
    """The authors' test-time preprocessing: shorter side -> 440, centre crop 384x384, ImageNet normalisation."""
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize(440),
        transforms.CenterCrop(384),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return tf(img_rgb).unsqueeze(0)


@torch.no_grad()
def detector_logit(net, img_rgb):
    """Standard view: shrink (shorter side 440) + centre crop 384."""
    return float(net(_detector_input(img_rgb).to(DEVICE))[0, 0])


def crop_boxes(w, h, s=384):
    return [((w - s) // 2, (h - s) // 2), (0, 0), (w - s, 0), (0, h - s), (w - s, h - s)]


@torch.no_grad()
def native_crop_logits(net, img_rgb, s=384):
    """Logits of 5 full-resolution s x s crops (centre + 4 corners), no resizing (notebook 6.6 / 6.7).
    Returns (logits, boxes); falls back to the standard view for images smaller than s."""
    from torchvision import transforms
    w, h = img_rgb.size
    if min(w, h) < s:
        return np.array([detector_logit(net, img_rgb)]), None
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    boxes = crop_boxes(w, h, s)
    x = torch.stack([tf(img_rgb.crop((a, b, a + s, b + s))) for a, b in boxes]).to(DEVICE)
    return net(x)[:, 0].float().cpu().numpy(), boxes


# ---------------------------------------------------------------- course part B: JPEG quality from the quantization table
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,   12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,   14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,  24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)
_IJG = {q: np.sort(np.clip(np.floor((_STD_LUMA * (5000 / q if q < 50 else 200 - 2 * q) + 50) / 100), 1, 255))
        for q in range(1, 101)}


def jpeg_quality(file_bytes):
    """Estimated JPEG quality (1-100) from the file's own luminance quantization table; None if not a JPEG."""
    try:
        with Image.open(io.BytesIO(file_bytes)) as im:
            qt = getattr(im, "quantization", None)
    except Exception:
        return None
    if not qt:
        return None
    luma = np.sort(np.array(qt[0], dtype=np.float64))
    return min(_IJG, key=lambda q: np.abs(_IJG[q] - luma).sum())


def quality_group(q):
    return "no JPEG / q>=90" if q is None or q >= 90 else ("JPEG q 70-89" if q >= 70 else "JPEG q<70")


# ---------------------------------------------------------------- course part A: Fourier spectrum of the noise residual
def residual_spectrum(img_bgr, crop=256):
    """log|F(u,v)| (centred) of r = f - median3x3(f) on a crop x crop centre crop, Hann window. None if too small."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    if min(h, w) < crop:
        return None
    y, x = (h - crop) // 2, (w - crop) // 2
    g = g[y:y + crop, x:x + crop].astype(np.float32)
    r = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    r = r * np.outer(np.hanning(crop), np.hanning(crop))
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(r))))


def spectrum_image(spec):
    """Display version of the spectrum: smooth trend removed so isolated peaks stand out (RGB)."""
    m = spec - cv2.GaussianBlur(spec, (0, 0), 4)
    m = np.clip(m / max(np.percentile(m, 99.7), 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)


def load_course_parts(model_dir):
    path = next((os.path.join(model_dir, f) for f in PARTS_FILES if os.path.exists(os.path.join(model_dir, f))), None)
    if path is None:
        return None
    z = np.load(path)
    return dict(file=os.path.basename(path),
                variant=str(z["variant"]) if "variant" in z.files else "standard (shrink + centre)",
                mean=z["scaler_mean"], scale=z["scaler_scale"], coef=z["fft_coef"], intercept=float(z["fft_intercept"]),
                fusion_coef=z["fusion_coef"], fusion_intercept=float(z["fusion_intercept"]),
                crop=int(z["crop"]), block=int(z["block"]), thresholds=json.loads(str(z["thresholds"])))


def fft_score(parts, spec):
    c, b = parts["crop"], parts["block"]
    feats = spec.reshape(c // b, b, c // b, b).mean((1, 3)).ravel()
    return float(((feats - parts["mean"]) / parts["scale"]) @ parts["coef"] + parts["intercept"])


# ---------------------------------------------------------------- full check
def analyse(net, parts, file_bytes):
    """Returns a dict with the verdict and every intermediate number (shown in the app)."""
    img_rgb = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img_bgr = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2BGR)
    q = jpeg_quality(file_bytes)
    group = quality_group(q)
    native = bool(parts) and parts["variant"].startswith("native")
    crop_logits, boxes = native_crop_logits(net, img_rgb) if native else (None, None)
    logit = float(crop_logits.max()) if native else detector_logit(net, img_rgb)
    spec = residual_spectrum(img_bgr, parts["crop"] if parts else 256)
    out = dict(jpeg_quality=q, group=group, detector_logit=logit, spectrum=spec, fft=None, fused=None,
               view=("5 full-resolution crops, most suspicious decides" if boxes is not None
                     else "shrunk image, centre crop" + (" (image smaller than 384 px)" if native else "")),
               crop_logits=crop_logits, crop_boxes=boxes)

    if parts and group == "no JPEG / q>=90" and spec is not None:
        out["fft"] = fft_score(parts, spec)
        out["fused"] = float(parts["fusion_coef"] @ np.array([logit, out["fft"]]) + parts["fusion_intercept"])
        score, thr = out["fused"], 0.0
        out["method"] = "detector + Fourier features of the noise residual (notebook 6.7, rule 4)"
    else:
        score = logit
        thr = parts["thresholds"].get(group, 0.0) if parts else 0.0
        out["method"] = ("detector with the threshold learned for this JPEG quality (notebook 6.7, rule 4)" if parts
                         else "detector alone, threshold 0 (ai_course_parts.npz not found)")
    out.update(score=score, threshold=thr, is_ai=score > thr, prob_ai=float(1 / (1 + np.exp(-(score - thr)))))
    return out


def crops_image(img_rgb, boxes, logits, s=384):
    """The image with the 5 analysed crops drawn: red = crop the detector found most AI-like (RGB)."""
    a = np.asarray(img_rgb).copy()
    t = max(2, round(max(a.shape[:2]) / 300))
    order = np.argsort(logits)
    for rank, i in enumerate(order):
        x, y = boxes[i]
        col = (230, 40, 40) if i == order[-1] else (255, 255, 255)
        cv2.rectangle(a, (x + t, y + t), (x + s - t, y + s - t), col, t)
        cv2.putText(a, f"{logits[i]:+.1f}", (x + 3 * t, y + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, t / 3, col, max(1, t // 2),
                    cv2.LINE_AA)
    return a
