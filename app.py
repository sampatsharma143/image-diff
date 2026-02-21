"""
DIFFSCOPE — Object-Level Change Detection Backend
Run: python app.py
Requires: pip install flask flask-cors opencv-python numpy Pillow scikit-image
"""

from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import io

app = Flask(__name__)
CORS(app)


# ─── Colour palette for change types ─────────────────────────────────────────
CHANGE_TYPES = {
    "added":    (0, 220, 100),   # green  — new object appeared
    "removed":  (40, 60, 255),   # red    — object disappeared
    "modified": (0, 220, 255),   # cyan   — object changed colour/shape/content
}

# ─── Sensitivity presets (normal mode only — satellite uses its own pipeline) ─
PRESETS = {
    "normal": {
        "min_area": 400,
        "merge_gap": 60,
        "morph_close_kernel": 13,
        "morph_close_iter": 3,
        "dilate_kernel": 13,
        "dilate_iter": 1,
        "ssim_thresh": 35,
        "pixel_thresh": 25,
        "hue_thresh": 20,
        "blur_kernel": 3,
    },
}


def preprocess(img: np.ndarray, size: tuple, blur_kernel: int = 3) -> np.ndarray:
    img = cv2.resize(img, size)
    return cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)


def align_images(before: np.ndarray, after: np.ndarray) -> tuple:
    """
    Feature-based image registration: warp 'before' to align with 'after'
    using ORB keypoints + homography. Returns (aligned_image, valid_mask).
    Falls back to (resized_before, None) if not enough matches found.
    """
    gray_b = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(after,  cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(5000)
    kp_b, desc_b = orb.detectAndCompute(gray_b, None)
    kp_a, desc_a = orb.detectAndCompute(gray_a, None)

    if desc_b is None or desc_a is None or len(kp_b) < 10 or len(kp_a) < 10:
        return cv2.resize(before, (after.shape[1], after.shape[0])), None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(desc_b, desc_a, k=2)

    # Lowe's ratio test
    good = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    if len(good) < 10:
        return cv2.resize(before, (after.shape[1], after.shape[0])), None

    pts_b = np.float32([kp_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_a = np.float32([kp_a[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H_mat, mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, 5.0)
    if H_mat is None:
        return cv2.resize(before, (after.shape[1], after.shape[0])), None

    h, w = after.shape[:2]
    aligned = cv2.warpPerspective(before, H_mat, (w, h))

    # Build a mask of valid (non-black-border) pixels after warping
    ones = np.ones(before.shape[:2], dtype=np.uint8) * 255
    valid_mask = cv2.warpPerspective(ones, H_mat, (w, h))
    # Erode the mask to remove edge artifacts
    valid_mask = cv2.erode(valid_mask, np.ones((15, 15), np.uint8), iterations=1)
    return aligned, valid_mask


def match_histograms_bgr(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Match per-channel histograms of 'source' to 'reference' to normalize
    global lighting and colour differences between satellite captures.
    """
    result = np.zeros_like(source)
    for ch in range(3):
        src_ch = source[:, :, ch]
        ref_ch = reference[:, :, ch]

        # Compute CDFs
        src_hist, _ = np.histogram(src_ch.flatten(), 256, [0, 256])
        ref_hist, _ = np.histogram(ref_ch.flatten(), 256, [0, 256])
        src_cdf = src_hist.cumsum().astype(np.float64)
        ref_cdf = ref_hist.cumsum().astype(np.float64)
        src_cdf /= src_cdf[-1]
        ref_cdf /= ref_cdf[-1]

        # Build mapping
        lookup = np.zeros(256, dtype=np.uint8)
        for s_val in range(256):
            diff = np.abs(ref_cdf - src_cdf[s_val])
            lookup[s_val] = np.argmin(diff)

        result[:, :, ch] = lookup[src_ch]
    return result


# ─── Dedicated satellite change detection pipeline ────────────────────────────
def detect_changes_satellite(before_bytes: bytes, after_bytes: bytes, sensitivity: int = 5) -> bytes:
    """
    Satellite-specific change detection pipeline.
    sensitivity: 1 (only huge changes) → 10 (catch everything)
    """
    before_orig = cv2.imdecode(np.frombuffer(before_bytes, np.uint8), cv2.IMREAD_COLOR)
    after_orig  = cv2.imdecode(np.frombuffer(after_bytes,  np.uint8), cv2.IMREAD_COLOR)
    if before_orig is None or after_orig is None:
        raise ValueError("Could not decode one or both images.")

    H, W = after_orig.shape[:2]

    # ── Sensitivity-driven parameters ─────────────────────────────────────────
    # sensitivity 1→10 maps to:
    #   pixel_thr:  60→20   (lower = more sensitive)
    #   low_thr:    50→15
    #   open_k:     15→5    (smaller kernel = keep smaller blobs)
    #   open_i:     4→1
    #   min_area:   800→50  (smaller = keep tiny changes)
    t = max(1, min(10, sensitivity))  # clamp
    pixel_thr = int(60 - 4.4 * (t - 1))     # 60..20
    low_thr   = int(50 - 3.9 * (t - 1))     # 50..15
    open_k    = max(3, int(15 - 1.2 * (t - 1)))  # 15..3  (must be odd)
    if open_k % 2 == 0:
        open_k += 1
    open_i    = max(1, int(4 - 0.33 * (t - 1)))  # 4..1
    min_area  = max(30, int(800 - 83 * (t - 1)))  # 800..50

    # ── 0. Register (geometric alignment) ─────────────────────────────────────
    before_orig, valid_mask = align_images(before_orig, after_orig)
    before_rs = cv2.resize(before_orig, (W, H))
    after_rs  = cv2.resize(after_orig,  (W, H))

    # ── 1. CLAHE local normalisation ──────────────────────────────────────────
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def normalise(img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = clahe.apply(l)
        return cv2.merge([l, a, b])

    before_n = cv2.cvtColor(normalise(before_rs), cv2.COLOR_LAB2BGR)
    after_n  = cv2.cvtColor(normalise(after_rs),  cv2.COLOR_LAB2BGR)

    # ── 2. Bilateral filter (smooth texture, keep edges) ──────────────────────
    before_f = cv2.bilateralFilter(before_n, d=9, sigmaColor=75, sigmaSpace=75)
    after_f  = cv2.bilateralFilter(after_n,  d=9, sigmaColor=75, sigmaSpace=75)

    gray_b = cv2.cvtColor(before_f, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(after_f,  cv2.COLOR_BGR2GRAY)

    # ── 3a. Full-resolution pixel diff ────────────────────────────────────────
    diff_full = cv2.absdiff(gray_b, gray_a)
    _, mask_full = cv2.threshold(diff_full, pixel_thr, 255, cv2.THRESH_BINARY)

    # ── 3b. Low-resolution diff (1/4) — texture vanishes, structure stays ─────
    small_b = cv2.resize(gray_b, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    small_a = cv2.resize(gray_a, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    diff_small = cv2.absdiff(small_b, small_a)
    _, mask_small = cv2.threshold(diff_small, low_thr, 255, cv2.THRESH_BINARY)
    mask_small_up = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_NEAREST)

    # ── 3c. Canny edge structural diff ────────────────────────────────────────
    edges_b = cv2.Canny(gray_b, 50, 150)
    edges_a = cv2.Canny(gray_a, 50, 150)
    edge_diff = cv2.absdiff(edges_b, edges_a)
    # Dilate edges slightly so nearby edge differences merge
    edge_diff = cv2.dilate(edge_diff, np.ones((5, 5), np.uint8), iterations=2)

    # ── 4. Multi-scale consensus: keep only regions agreed by 2+ channels ─────
    # Each channel is binary 0/255, sum them and require at least 2 of 3
    vote = (mask_full.astype(np.uint16)
            + mask_small_up.astype(np.uint16)
            + edge_diff.astype(np.uint16))
    combined = np.where(vote >= 510, 255, 0).astype(np.uint8)  # 2+ of 3

    # ── 5. Mask out registration border artifacts ─────────────────────────────
    if valid_mask is not None:
        vm = cv2.resize(valid_mask, (W, H))
        combined = cv2.bitwise_and(combined, vm)

    # ── 6. MORPH OPEN — sensitivity controls kernel & iterations ───────────────
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k_open, iterations=open_i)

    # ── 7. SSIM score for info bar ────────────────────────────────────────────
    score, _ = ssim(gray_b, gray_a, full=True)

    # ── 8. Find contours — no merging at all ──────────────────────────────────
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    MIN_AREA = min_area
    object_boxes = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        object_boxes.append(list(cv2.boundingRect(c)))

    # ── 9. Build annotated canvas ─────────────────────────────────────────────
    result = after_rs.copy()
    mask_3ch = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
    dimmed   = (result.astype(np.float32) * 0.50).astype(np.uint8)
    result   = np.where(mask_3ch > 0, result, dimmed)

    legend_counts = {k: 0 for k in CHANGE_TYPES}
    for idx, (x, y, w, h) in enumerate(object_boxes, start=1):
        change_type = classify_change(before_rs, after_rs, x, y, w, h)
        color = CHANGE_TYPES[change_type]
        draw_object_annotation(result, x, y, w, h, change_type, color, idx)
        legend_counts[change_type] += 1

    # ── 10. Info bar ──────────────────────────────────────────────────────────
    bar_h = 46
    bar = np.zeros((bar_h, W, 3), dtype=np.uint8)
    bar[:] = (10, 13, 17)
    cv2.line(bar, (0, bar_h - 1), (W, bar_h - 1), (25, 35, 45), 1)
    n_obj = len(object_boxes)
    sim_pct = score * 100
    cv2.putText(
        bar,
        f"  OBJECTS CHANGED: {n_obj}    |    SIMILARITY: {sim_pct:.1f}%",
        (8, 30), cv2.FONT_HERSHEY_DUPLEX, 0.52, (0, 200, 255), 1, cv2.LINE_AA,
    )
    lx = W - 10
    for ctype, clr in reversed(list(CHANGE_TYPES.items())):
        cnt = legend_counts[ctype]
        if cnt == 0:
            continue
        lbl = f"{ctype}: {cnt}  "
        (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
        lx -= tw + 18
        cv2.rectangle(bar, (lx, 15), (lx + 11, 29), clr, -1)
        cv2.putText(bar, lbl, (lx + 15, 29), cv2.FONT_HERSHEY_DUPLEX, 0.42, clr, 1, cv2.LINE_AA)

    result = np.vstack([bar, result])
    success, encoded = cv2.imencode('.png', result)
    if not success:
        raise RuntimeError("Failed to encode result image.")
    return encoded.tobytes()


def group_contours_into_objects(contours, min_area=400, merge_gap=60):
    """
    Merge spatially close contours into single object bounding boxes.
    Returns list of [x, y, w, h].
    """
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        boxes.append(list(cv2.boundingRect(c)))

    if not boxes:
        return []

    merged = True
    while merged:
        merged = False
        result_boxes = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            x1, y1, w1, h1 = boxes[i]
            x2, y2 = x1 + w1, y1 + h1
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                ax1, ay1, aw, ah = boxes[j]
                ax2, ay2 = ax1 + aw, ay1 + ah
                gap_x = max(x1, ax1) - min(x2, ax2)
                gap_y = max(y1, ay1) - min(y2, ay2)
                if gap_x < merge_gap and gap_y < merge_gap:
                    x1 = min(x1, ax1); y1 = min(y1, ay1)
                    x2 = max(x2, ax2); y2 = max(y2, ay2)
                    w1 = x2 - x1;      h1 = y2 - y1
                    used[j] = True
                    merged = True
            result_boxes.append([x1, y1, w1, h1])
            used[i] = True
        boxes = result_boxes

    return boxes


def classify_change(before: np.ndarray, after: np.ndarray, x, y, w, h) -> str:
    """
    Classify whether an object was added, removed, or modified.
    Uses std-dev of the region to infer presence/absence of content.
    """
    pad = 8
    H, W = before.shape[:2]
    rx1, ry1 = max(0, x - pad), max(0, y - pad)
    rx2, ry2 = min(W, x + w + pad), min(H, y + h + pad)

    roi_b = cv2.cvtColor(before[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    roi_a = cv2.cvtColor(after[ry1:ry2,  rx1:rx2], cv2.COLOR_BGR2GRAY)

    std_b = np.std(roi_b)
    std_a = np.std(roi_a)

    if std_b < 18 and std_a > 22:
        return "added"
    if std_a < 18 and std_b > 22:
        return "removed"
    return "modified"


def draw_object_annotation(canvas, x, y, w, h, label, color, idx):
    """Bounding box with corner accents and a label badge."""
    al = max(10, min(22, w // 5, h // 5))
    t = 2

    # Transparent fill
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, 0.10, canvas, 0.90, 0, canvas)

    # Box outline
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, t)

    # Corner accents
    for (cx, cy, dx, dy) in [
        (x,     y,     1,  1),
        (x + w, y,    -1,  1),
        (x,     y + h, 1, -1),
        (x + w, y + h,-1, -1),
    ]:
        cv2.line(canvas, (cx, cy), (cx + dx * al, cy),       color, t + 1)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * al),       color, t + 1)

    # Label badge
    badge = f"#{idx} {label.upper()}"
    font, fs = cv2.FONT_HERSHEY_DUPLEX, 0.45
    (tw, th), _ = cv2.getTextSize(badge, font, fs, 1)
    bx1 = x
    by2 = y
    by1 = max(0, y - th - 10)
    bx2 = x + tw + 14
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, -1)
    cv2.putText(canvas, badge, (bx1 + 6, by2 - 4), font, fs, (8, 10, 14), 1, cv2.LINE_AA)


def detect_changes(before_bytes: bytes, after_bytes: bytes, mode: str = "normal", sensitivity: int = 5) -> bytes:
    """
    Object-level change detection dispatcher.
    'satellite' mode uses a dedicated pipeline; 'normal' uses SSIM+pixel+hue.
    """
    # Satellite mode gets its own completely separate pipeline
    if mode == "satellite":
        return detect_changes_satellite(before_bytes, after_bytes, sensitivity=sensitivity)

    params = PRESETS.get(mode, PRESETS["normal"])

    before_orig = cv2.imdecode(np.frombuffer(before_bytes, np.uint8), cv2.IMREAD_COLOR)
    after_orig  = cv2.imdecode(np.frombuffer(after_bytes,  np.uint8), cv2.IMREAD_COLOR)

    if before_orig is None or after_orig is None:
        raise ValueError("Could not decode one or both images.")

    H, W = after_orig.shape[:2]
    blur_k = params["blur_kernel"]

    before = preprocess(before_orig, (W, H), blur_kernel=blur_k)
    after  = preprocess(after_orig,  (W, H), blur_kernel=blur_k)

    # ── 1. SSIM diff ──────────────────────────────────────────────────────────
    gray_b = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(after,  cv2.COLOR_BGR2GRAY)
    score, ssim_map = ssim(gray_b, gray_a, full=True)
    ssim_diff = ((1.0 - ssim_map) * 255).astype(np.uint8)
    _, ssim_thresh = cv2.threshold(ssim_diff, params["ssim_thresh"], 255, cv2.THRESH_BINARY)

    # ── 2. Raw pixel diff ─────────────────────────────────────────────────────
    pixel_diff = cv2.absdiff(gray_b, gray_a)
    _, pixel_thresh = cv2.threshold(pixel_diff, params["pixel_thresh"], 255, cv2.THRESH_BINARY)

    # ── 3. HSV hue diff (catches colour swaps) ────────────────────────────────
    hue_diff = cv2.absdiff(
        cv2.cvtColor(before, cv2.COLOR_BGR2HSV)[:, :, 0],
        cv2.cvtColor(after,  cv2.COLOR_BGR2HSV)[:, :, 0],
    )
    _, hue_thresh = cv2.threshold(hue_diff, params["hue_thresh"], 255, cv2.THRESH_BINARY)

    # ── 4. Combine & morph cleanup ────────────────────────────────────────────
    combined = cv2.bitwise_or(ssim_thresh, pixel_thresh)
    combined = cv2.bitwise_or(combined, hue_thresh)

    close_k = params["morph_close_kernel"]
    dilate_k = params["dilate_kernel"]
    k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k_sm, iterations=1)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_close, iterations=params["morph_close_iter"])
    combined = cv2.dilate(combined, k_dilate, iterations=params["dilate_iter"])

    # ── 5. Find & group contours into objects ─────────────────────────────────
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    object_boxes = group_contours_into_objects(contours, min_area=params["min_area"], merge_gap=params["merge_gap"])

    # ── 6. Build annotated canvas ─────────────────────────────────────────────
    result = after_orig.copy()

    # Dim areas that didn't change so changed objects stand out
    mask_3ch = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
    dimmed   = (result.astype(np.float32) * 0.50).astype(np.uint8)
    result   = np.where(mask_3ch > 0, result, dimmed)

    # Annotate each detected object
    legend_counts = {k: 0 for k in CHANGE_TYPES}
    for idx, (x, y, w, h) in enumerate(object_boxes, start=1):
        change_type = classify_change(before, after, x, y, w, h)
        color = CHANGE_TYPES[change_type]
        draw_object_annotation(result, x, y, w, h, change_type, color, idx)
        legend_counts[change_type] += 1

    # ── 7. Info bar ───────────────────────────────────────────────────────────
    bar_h = 46
    bar = np.zeros((bar_h, W, 3), dtype=np.uint8)
    bar[:] = (10, 13, 17)
    cv2.line(bar, (0, bar_h - 1), (W, bar_h - 1), (25, 35, 45), 1)

    n_obj = len(object_boxes)
    sim_pct = score * 100
    cv2.putText(
        bar,
        f"  OBJECTS CHANGED: {n_obj}    |    SIMILARITY: {sim_pct:.1f}%",
        (8, 30), cv2.FONT_HERSHEY_DUPLEX, 0.52, (0, 200, 255), 1, cv2.LINE_AA,
    )

    # Legend (right side)
    lx = W - 10
    for ctype, clr in reversed(list(CHANGE_TYPES.items())):
        cnt = legend_counts[ctype]
        if cnt == 0:
            continue
        lbl = f"{ctype}: {cnt}  "
        (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
        lx -= tw + 18
        cv2.rectangle(bar, (lx, 15), (lx + 11, 29), clr, -1)
        cv2.putText(bar, lbl, (lx + 15, 29), cv2.FONT_HERSHEY_DUPLEX, 0.42, clr, 1, cv2.LINE_AA)

    result = np.vstack([bar, result])

    success, encoded = cv2.imencode('.png', result)
    if not success:
        raise RuntimeError("Failed to encode result image.")
    return encoded.tobytes()


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/detect-changes', methods=['POST'])
def detect_changes_endpoint():
    if 'before' not in request.files or 'after' not in request.files:
        return jsonify({'error': 'Both "before" and "after" image files are required.'}), 400

    before_bytes = request.files['before'].read()
    after_bytes  = request.files['after'].read()

    if not before_bytes or not after_bytes:
        return jsonify({'error': 'One or both uploaded files are empty.'}), 400

    mode = request.form.get('mode', 'normal')
    if mode not in ('normal', 'satellite'):
        mode = 'normal'

    try:
        sensitivity = int(request.form.get('sensitivity', 5))
        result_bytes = detect_changes(before_bytes, after_bytes, mode=mode, sensitivity=sensitivity)
    except ValueError as e:
        return jsonify({'error': str(e)}), 422
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

    return send_file(
        io.BytesIO(result_bytes),
        mimetype='image/png',
        as_attachment=False,
        download_name='diff_result.png',
    )


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'service': 'DIFFSCOPE'})


if __name__ == '__main__':
    print("DIFFSCOPE object-level diff backend → http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
