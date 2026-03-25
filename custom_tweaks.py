# ============================================================
# FILE 1: Add these functions to utils/image_processing.py
# ============================================================

import cv2
import numpy as np


def is_marine_image(image: np.ndarray) -> bool:
    """
    Heuristic marine/underwater image detector.
    Checks blue-green channel dominance with suppressed red.
    """
    r = float(image[:, :, 0].mean())
    g = float(image[:, :, 1].mean())
    b = float(image[:, :, 2].mean())
    total = r + g + b or 1.0
    b_ratio = b / total
    g_ratio = g / total
    r_ratio = r / total
    is_blue_dominant  = b_ratio > 0.36
    is_green_blue     = g_ratio > 0.36 and b > r
    is_red_suppressed = r_ratio < 0.30
    return (is_blue_dominant or is_green_blue) and is_red_suppressed


def analyze_image_quality(image: np.ndarray) -> dict:
    """
    TEAM CUSTOM CONTRIBUTION — Image quality analyzer.
    Analyzes surface water image properties to recommend
    optimal detection parameters per image.
    Not a YOLOv8 feature — built by M Siddhanth Prabhu
    and Cleton Chris Dsouza, NMAMIT.
    """
    # Color channel analysis
    r = float(image[:, :, 0].mean())
    g = float(image[:, :, 1].mean())
    b = float(image[:, :, 2].mean())

    # Contrast via Laplacian variance (edge sharpness)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness
    brightness = float(gray.mean())

    total = r + g + b or 1.0
    b_ratio = b / total
    r_ratio = r / total

    is_underwater   = b_ratio > 0.36 and r_ratio < 0.30
    is_low_contrast = laplacian_var < 100
    is_dark         = brightness < 80
    is_overexposed  = brightness > 200

    # Dynamically recommend confidence threshold
    recommended_conf = 0.25
    if is_low_contrast or is_dark:
        recommended_conf = 0.15   # lower threshold for murky/dark
    if is_overexposed:
        recommended_conf = 0.30   # stricter for glare

    return {
        'is_marine':        is_underwater,
        'is_low_contrast':  is_low_contrast,
        'is_dark':          is_dark,
        'is_overexposed':   is_overexposed,
        'brightness':       round(brightness, 2),
        'contrast_score':   round(laplacian_var, 2),
        'recommended_conf': recommended_conf,
        'image_type':       'underwater' if is_underwater else 'surface',
    }


# ============================================================
# FILE 2: Add these functions to utils/visualization.py
# ============================================================

def create_debris_density_map(image: np.ndarray, boxes: list) -> np.ndarray:
    """
    TEAM CUSTOM CONTRIBUTION — Debris density heatmap.
    Divides image into a spatial grid and accumulates
    confidence-weighted debris scores per zone.
    Produces a JET colormap overlay showing WHERE pollution
    concentrates — not a YOLOv8 feature.
    Built by M Siddhanth Prabhu and Cleton Chris Dsouza, NMAMIT.
    """
    h, w = image.shape[:2]

    # 10 × 10 zone grid
    grid_h, grid_w = 10, 10
    density_map = np.zeros((grid_h, grid_w), dtype=np.float32)

    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        cx = int(((x1 + x2) / 2) / w * grid_w)
        cy = int(((y1 + y2) / 2) / h * grid_h)
        cx = min(max(cx, 0), grid_w - 1)
        cy = min(max(cy, 0), grid_h - 1)
        density_map[cy, cx] += float(box['confidence'])

    # Upscale to image resolution
    density_large = cv2.resize(
        density_map, (w, h), interpolation=cv2.INTER_CUBIC
    )

    # Normalize
    if density_large.max() > 0:
        density_large = density_large / density_large.max()

    heatmap = cv2.applyColorMap(
        (density_large * 255).astype(np.uint8), cv2.COLORMAP_JET
    )

    # Convert image to BGR for addWeighted
    if image.shape[2] == 3:
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = image

    result = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)
    return result


# ============================================================
# FILE 3: Add these functions to utils/statistics.py
# ============================================================

def calculate_pollution_index(boxes: list, image_shape: tuple) -> dict:
    """
    TEAM CUSTOM CONTRIBUTION — Plastic Pollution Index (PPI).
    Original metric combining detection density, area coverage,
    and confidence into a single 0-100 environmental score.
    Provides an actionable grade (A–F) for field triage.
    Not a YOLOv8 feature — built by our team.
    """
    if not boxes:
        return {
            'ppi': 0.0,
            'grade': 'A',
            'description': 'Clean — No detectable plastic waste',
            'count_contribution': 0.0,
            'area_contribution': 0.0,
            'confidence_contribution': 0.0,
        }

    h, w = image_shape[:2]
    image_area = float(h * w)

    # Factor 1: Detection count density (40 points max)
    count_score = min(len(boxes) / 20.0, 1.0) * 40

    # Factor 2: Spatial area coverage (40 points max)
    total_debris_area = 0.0
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        total_debris_area += (x2 - x1) * (y2 - y1)
    area_coverage = min(total_debris_area / image_area, 1.0)
    area_score = area_coverage * 40

    # Factor 3: Average confidence (20 points max)
    avg_conf = float(np.mean([b['confidence'] for b in boxes]))
    conf_score = avg_conf * 20

    ppi = round(count_score + area_score + conf_score, 2)

    if ppi < 10:
        grade, desc = 'A', 'Minimal Pollution'
    elif ppi < 25:
        grade, desc = 'B', 'Low Pollution'
    elif ppi < 50:
        grade, desc = 'C', 'Moderate Pollution'
    elif ppi < 75:
        grade, desc = 'D', 'High Pollution'
    else:
        grade, desc = 'F', 'Critical Pollution'

    return {
        'ppi': ppi,
        'grade': grade,
        'description': desc,
        'count_contribution':      round(count_score, 2),
        'area_contribution':       round(area_score, 2),
        'confidence_contribution': round(conf_score, 2),
    }


# ============================================================
# FILE 4: Add this function to flask_app/routes.py
# (call it inside _prepare_detection after _run_detection)
# ============================================================

def _apply_custom_confidence_weighting(
    boxes: list, image_array: "np.ndarray"
) -> list:
    """
    TEAM CUSTOM CONTRIBUTION — Position-aware confidence weighting.
    Post-processing layer on top of YOLOv8 raw outputs:
    - Boosts confidence for objects in lower 60% of frame
      (surface debris sinks toward horizon in real images)
    - Penalises very small detections (< 0.1% image area)
    - Preserves original confidence in 'original_confidence' key
    Not part of YOLOv8 — written by M Siddhanth Prabhu and
    Cleton Chris Dsouza, NMAMIT, for marine surface deployment.
    """
    import numpy as np

    h, w = image_array.shape[:2]
    image_area = float(h * w)
    weighted = []

    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        center_y = (y1 + y2) / 2.0

        # Spatial position weight
        if center_y > h * 0.4:
            position_weight = 1.15   # lower frame → more likely surface debris
        elif center_y < h * 0.2:
            position_weight = 0.90   # top strip often sky / background
        else:
            position_weight = 1.00

        # Size reliability weight
        area = (x2 - x1) * (y2 - y1)
        size_ratio = area / image_area
        size_weight = 1.0 if size_ratio > 0.001 else 0.85

        adjusted_conf = min(1.0, box['confidence'] * position_weight * size_weight)

        new_box = box.copy()
        new_box['original_confidence'] = box['confidence']
        new_box['confidence'] = adjusted_conf
        weighted.append(new_box)

    return weighted
