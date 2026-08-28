"""
utils/image_processing.py
--------------------------
Image loading, preprocessing, and PLACEHOLDER segmentation for the knee
X-ray / MRI pipeline.

IMPORTANT - PROTOTYPE NOTICE
-----------------------------
The segmentation in this module uses classical image processing
(CLAHE contrast enhancement + Otsu thresholding + morphology + contour
analysis) as a stand-in for a trained deep learning model. It gives
plausible, repeatable outputs on typical AP knee X-rays so the rest of
the pipeline (thickness measurement, OA risk, implant sizing, UI) can be
built and demoed end-to-end.

Before any real clinical or research use, this should be replaced with a
model trained on labelled data, e.g. a MONAI/PyTorch 2D or 3D
segmentation network (UNet / SegResNet) trained on annotated knee
X-ray/MRI datasets with femur, tibia, and meniscus masks.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import cv2


@dataclass
class SegmentationResult:
    femur_mask: np.ndarray
    tibia_mask: np.ndarray
    joint_space_band: tuple  # (row_start, row_end) of the femur-tibia gap region
    femur_contour: Optional[np.ndarray] = None
    tibia_contour: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_image(file_bytes: bytes, filename: str):
    """
    Load an uploaded image (DICOM, PNG, or JPG) into a normalized grayscale
    numpy array (uint8, 0-255), plus metadata (modality, pixel spacing in mm
    if available).
    """
    lower = filename.lower()
    metadata = {"modality": "Unknown", "pixel_spacing_mm": 0.30}  # sane default guess

    if lower.endswith((".dcm", ".dicom")):
        try:
            import pydicom
            from io import BytesIO

            ds = pydicom.dcmread(BytesIO(file_bytes))
            arr = ds.pixel_array.astype(np.float32)
            arr = arr - arr.min()
            if arr.max() > 0:
                arr = arr / arr.max()
            arr = (arr * 255).astype(np.uint8)

            metadata["modality"] = getattr(ds, "Modality", "Unknown")
            spacing = getattr(ds, "PixelSpacing", None)
            if spacing is not None and len(spacing) > 0:
                metadata["pixel_spacing_mm"] = float(spacing[0])
            return arr, metadata
        except Exception as e:
            raise ValueError(f"Could not read DICOM file: {e}")

    # Standard image formats (PNG/JPG)
    file_array = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(file_array, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Unsupported or corrupted image file.")
    metadata["modality"] = "XR"
    return img, metadata


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(gray: np.ndarray, target_size=(512, 512)):
    """Denoise, enhance contrast (CLAHE), and resize to a standard canvas."""
    denoised = cv2.fastNlMeansDenoising(gray, h=7)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    resized = cv2.resize(enhanced, target_size, interpolation=cv2.INTER_AREA)
    return resized


# ---------------------------------------------------------------------------
# Heuristic segmentation
# ---------------------------------------------------------------------------

def segment_bones(preprocessed: np.ndarray) -> SegmentationResult:
    """
    Approximate femur (upper bone mass) and tibia (lower bone mass) regions
    on an AP knee radiograph using intensity thresholding + morphology.

    Bone is radio-opaque (bright) on X-ray, so a global Otsu threshold on
    the enhanced image gives a reasonable bone/soft-tissue split. We then
    split the bone mask at its narrowest horizontal cross-section, which on
    a well-centered AP knee view corresponds approximately to the joint
    space between femoral condyles and tibial plateau.
    """
    h, w = preprocessed.shape

    # Otsu threshold to isolate bone (bright) regions
    _, bone_mask = cv2.threshold(
        preprocessed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bone_mask = cv2.morphologyEx(bone_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    bone_mask = cv2.morphologyEx(bone_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Keep only the largest connected component (assume it spans femur+tibia)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bone_mask, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bone_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    # Row-wise bone pixel count -> find the narrowest band in the middle
    # third of the image height, which we treat as the joint space center.
    row_counts = bone_mask.sum(axis=1) / 255.0
    mid_lo, mid_hi = int(h * 0.30), int(h * 0.70)
    mid_band = row_counts[mid_lo:mid_hi]
    if mid_band.size == 0 or mid_band.max() == 0:
        joint_row = h // 2
    else:
        joint_row = mid_lo + int(np.argmin(mid_band))

    band_half = max(6, int(h * 0.02))
    joint_space_band = (max(0, joint_row - band_half), min(h, joint_row + band_half))

    femur_mask = bone_mask.copy()
    femur_mask[joint_row:, :] = 0
    tibia_mask = bone_mask.copy()
    tibia_mask[:joint_row, :] = 0

    femur_contour = _largest_contour(femur_mask)
    tibia_contour = _largest_contour(tibia_mask)

    return SegmentationResult(
        femur_mask=femur_mask,
        tibia_mask=tibia_mask,
        joint_space_band=joint_space_band,
        femur_contour=femur_contour,
        tibia_contour=tibia_contour,
    )


def _largest_contour(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def overlay_segmentation(preprocessed: np.ndarray, seg: SegmentationResult,
                          sample_points=None) -> np.ndarray:
    """Return a BGR visualization image with bone masks & sample points drawn."""
    vis = cv2.cvtColor(preprocessed, cv2.COLOR_GRAY2BGR)

    femur_overlay = np.zeros_like(vis)
    femur_overlay[seg.femur_mask > 0] = (255, 120, 0)  # blue-ish (BGR) for femur
    tibia_overlay = np.zeros_like(vis)
    tibia_overlay[seg.tibia_mask > 0] = (0, 180, 255)  # orange for tibia

    vis = cv2.addWeighted(vis, 1.0, femur_overlay, 0.35, 0)
    vis = cv2.addWeighted(vis, 1.0, tibia_overlay, 0.35, 0)

    r0, r1 = seg.joint_space_band
    cv2.rectangle(vis, (0, r0), (vis.shape[1], r1), (0, 255, 0), 1)

    if sample_points:
        for (x, y_top, y_bot) in sample_points:
            cv2.line(vis, (x, y_top), (x, y_bot), (0, 0, 255), 2)
            cv2.circle(vis, (x, y_top), 3, (0, 0, 255), -1)
            cv2.circle(vis, (x, y_bot), 3, (0, 0, 255), -1)

    return vis
