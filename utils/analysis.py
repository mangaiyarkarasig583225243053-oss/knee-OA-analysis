"""
utils/analysis.py
------------------
Quantitative analysis built on top of the segmentation output:

1. Medial meniscus thickness measurement across the joint space band.
2. OA risk classification (heuristic model, trained here at runtime on a
   small synthetic dataset that encodes plausible clinical relationships --
   see `_synthetic_training_data`). Swap for a model trained on real,
   clinically labelled data before any real use.
3. Femoral / tibial bone measurements (width & AP-proxy dimensions).
4. Lifestyle (exercise/diet) suggestions keyed to OA severity.

All pixel measurements are converted to millimetres using the image's
pixel spacing (from DICOM metadata when available, otherwise a default
assumption -- clearly flagged in the UI).
"""

from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from utils.image_processing import SegmentationResult


# ---------------------------------------------------------------------------
# 1. Meniscus thickness
# ---------------------------------------------------------------------------

def measure_meniscus_thickness(seg: SegmentationResult, pixel_spacing_mm: float,
                                n_samples: int = 15, medial_fraction: float = 0.5):
    """
    Sample the femur-tibia gap (joint space band) at evenly spaced x
    locations across the medial compartment (by convention, the medial
    compartment is the half of the joint space closer to the image
    midline on an AP knee view -- here approximated as the requested
    fraction of the joint-space width, defaulting to the full width if
    medial_fraction=1.0).

    Returns (profile, sample_points_for_overlay) where profile is a list
    of dicts: {"location_pct": x-position along joint width (0-100),
    "thickness_mm": measured gap thickness}.
    """
    femur_mask = seg.femur_mask
    tibia_mask = seg.tibia_mask
    h, w = femur_mask.shape

    # Determine horizontal extent of the joint (union of femur/tibia columns
    # that contain bone near the joint line) to know where to sample.
    r0, r1 = seg.joint_space_band
    band_cols_femur = np.where(femur_mask[max(0, r0 - 20):r0, :].sum(axis=0) > 0)[0]
    band_cols_tibia = np.where(tibia_mask[r1:min(h, r1 + 20), :].sum(axis=0) > 0)[0]
    valid_cols = np.union1d(band_cols_femur, band_cols_tibia)

    if valid_cols.size == 0:
        x_start, x_end = int(w * 0.25), int(w * 0.75)
    else:
        x_start, x_end = int(valid_cols.min()), int(valid_cols.max())

    # Medial compartment: on a standard AP view the medial side is toward
    # the image midline. We approximate it as the inner half of the joint
    # width (configurable) -- this is a simplification for the prototype.
    span = x_end - x_start
    if medial_fraction < 1.0:
        mid = (x_start + x_end) // 2
        half_span = int(span * medial_fraction / 2)
        x_start, x_end = mid - half_span, mid + half_span

    xs = np.linspace(x_start, x_end, n_samples).astype(int)
    xs = np.clip(xs, 0, w - 1)

    profile = []
    sample_points = []
    search_top = max(0, r0 - int(h * 0.12))
    search_bot = min(h, r1 + int(h * 0.12))

    for i, x in enumerate(xs):
        femur_col = np.where(femur_mask[search_top:r0 + 5, x] > 0)[0]
        tibia_col = np.where(tibia_mask[r1 - 5:search_bot, x] > 0)[0]

        if femur_col.size == 0 or tibia_col.size == 0:
            continue

        femur_bottom = search_top + femur_col.max()
        tibia_top = (r1 - 5) + tibia_col.min()
        gap_px = max(0, tibia_top - femur_bottom)

        # A physiologic meniscus occupies part of the joint gap; we treat
        # the measured femur-tibia gap itself as the meniscus thickness
        # proxy for this prototype (a real model would segment the
        # meniscus tissue itself, distinct from synovial space).
        thickness_mm = gap_px * pixel_spacing_mm

        location_pct = 100.0 * (x - x_start) / max(1, (x_end - x_start))
        profile.append({"location_pct": round(location_pct, 1),
                         "thickness_mm": round(float(thickness_mm), 2)})
        sample_points.append((int(x), int(femur_bottom), int(tibia_top)))

    return profile, sample_points


def summarize_meniscus_profile(profile: List[dict]):
    if not profile:
        return {"avg_mm": None, "min_mm": None, "max_mm": None}
    vals = [p["thickness_mm"] for p in profile]
    return {
        "avg_mm": round(float(np.mean(vals)), 2),
        "min_mm": round(float(np.min(vals)), 2),
        "max_mm": round(float(np.max(vals)), 2),
    }


# ---------------------------------------------------------------------------
# 2. OA risk model (heuristic, synthetically trained)
# ---------------------------------------------------------------------------

_OA_LABELS = ["Normal", "Mild OA", "Moderate OA", "Severe OA"]
_model_cache = {}


def _synthetic_training_data(n=1200, seed=42):
    """
    Generate a synthetic training set encoding the clinically plausible
    (but not validated) relationship: thinner & more variable medial
    meniscus thickness, combined with older age, is associated with
    higher OA severity. This exists purely so the pipeline has a working,
    demonstrable classifier -- retrain on real, clinically labelled
    cohort data before any real use.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(25, 85, size=n)
    sex = rng.integers(0, 2, size=n)  # 0 = F, 1 = M

    severity = np.zeros(n, dtype=int)
    base_thickness = rng.normal(5.5, 0.8, size=n)  # healthy baseline mm
    age_effect = (age - 25) / 60.0  # 0..1
    severity_score = age_effect * 2.2 + rng.normal(0, 0.4, size=n)
    severity = np.clip(np.round(severity_score), 0, 3).astype(int)

    thickness = base_thickness - severity * rng.uniform(0.7, 1.3, size=n)
    thickness = np.clip(thickness, 1.0, 8.0)
    variability = 0.3 + severity * rng.uniform(0.25, 0.55, size=n) + rng.normal(0, 0.1, size=n)
    variability = np.clip(variability, 0.1, 3.0)

    X = np.column_stack([age, sex, thickness, variability])
    y = severity
    return X, y


def _get_model():
    if "clf" not in _model_cache:
        X, y = _synthetic_training_data()
        clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
        clf.fit(X, y)
        _model_cache["clf"] = clf
    return _model_cache["clf"]


def predict_oa_risk(age: int, sex: str, meniscus_profile: List[dict]):
    """Return (label, probability_of_predicted_class, full_probability_dict)."""
    summary = summarize_meniscus_profile(meniscus_profile)
    if summary["avg_mm"] is None:
        return "Indeterminate", 0.0, {}

    vals = [p["thickness_mm"] for p in meniscus_profile]
    variability = float(np.std(vals)) if len(vals) > 1 else 0.3
    sex_code = 1 if str(sex).upper().startswith("M") else 0

    clf = _get_model()
    features = np.array([[age, sex_code, summary["avg_mm"], variability]])
    proba = clf.predict_proba(features)[0]
    pred_idx = int(np.argmax(proba))

    prob_dict = {label: round(float(p), 3) for label, p in zip(_OA_LABELS, proba)}
    return _OA_LABELS[pred_idx], round(float(proba[pred_idx]), 3), prob_dict


# ---------------------------------------------------------------------------
# 3. Bone measurement (femoral / tibial dimensions)
# ---------------------------------------------------------------------------

def measure_bone_dimensions(seg: SegmentationResult, pixel_spacing_mm: float):
    """
    Approximate femoral and tibial medial-lateral (width) and
    anteroposterior-proxy (AP, here approximated from the bounding box
    height of each bone region near the joint line) dimensions in mm.

    On a single AP radiograph, true AP depth is not directly visible; this
    is a simplified proxy suitable for a prototype pipeline. A lateral
    view or cross-sectional (CT/MRI) series would be required for a
    clinically accurate AP measurement.
    """
    def bbox_dims(mask):
        ys, xs = np.where(mask > 0)
        if xs.size == 0:
            return None, None
        width_px = xs.max() - xs.min()
        height_px = ys.max() - ys.min()
        return width_px, height_px

    f_w_px, f_h_px = bbox_dims(seg.femur_mask)
    t_w_px, t_h_px = bbox_dims(seg.tibia_mask)

    def to_mm(v):
        return round(float(v) * pixel_spacing_mm, 1) if v is not None else None

    # AP proxy: take ~35% of the bone's near-joint height as a rough
    # anteroposterior stand-in (clearly a heuristic placeholder).
    femoral_ap_px = f_h_px * 0.35 if f_h_px else None
    tibial_ap_px = t_h_px * 0.35 if t_h_px else None

    return {
        "femoral_width_mm": to_mm(f_w_px),
        "femoral_ap_mm": to_mm(femoral_ap_px),
        "tibial_width_mm": to_mm(t_w_px),
        "tibial_ap_mm": to_mm(tibial_ap_px),
    }


# ---------------------------------------------------------------------------
# 4. Lifestyle / exercise & diet suggestions
# ---------------------------------------------------------------------------

_LIFESTYLE_ADVICE = {
    "Normal": [
        "Maintain regular low-impact activity (walking, cycling, swimming) for joint health.",
        "Continue a balanced diet with adequate calcium and vitamin D.",
        "Routine follow-up as advised by your clinician.",
    ],
    "Mild OA": [
        "Low-impact strengthening (quadriceps/hamstring) and flexibility exercises.",
        "Weight management if applicable, to reduce joint loading.",
        "Anti-inflammatory diet: oily fish, leafy greens, nuts; limit processed sugar.",
        "Consider physiotherapy consultation for a tailored exercise plan.",
    ],
    "Moderate OA": [
        "Structured physiotherapy program focusing on joint stability and range of motion.",
        "Assistive strategies (bracing, footwear review) as advised by a specialist.",
        "Dietary review with attention to weight management and anti-inflammatory foods.",
        "Discuss pain-management options with an orthopedic clinician.",
    ],
    "Severe OA": [
        "Orthopedic consultation to discuss advanced management, which may include surgical options.",
        "Gentle, supervised mobility exercises to preserve function while awaiting specialist review.",
        "Nutrition support focused on maintaining a healthy weight to minimize joint stress.",
        "Pain and mobility aids as recommended by your care team.",
    ],
}


def get_lifestyle_advice(oa_label: str):
    return _LIFESTYLE_ADVICE.get(oa_label, _LIFESTYLE_ADVICE["Normal"])
