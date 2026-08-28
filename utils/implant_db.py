"""
utils/implant_db.py
--------------------
Structured, static reference table of femoral & tibial implant component
sizes for total knee arthroplasty (TKA) sizing suggestions.

NOTE: The dimensions below are illustrative placeholder values spanning a
realistic clinical range (they are NOT taken from any specific
manufacturer's published sizing chart). Before real use, replace this
table with the actual sizing chart(s) of the implant system(s) your
institution uses.
"""

from dataclasses import dataclass
from typing import List
import math

# Illustrative sizing chart: size label -> (femoral ML width mm, tibial ML width mm)
IMPLANT_SIZE_CHART = [
    {"size": "1",  "femoral_ml_mm": 55.0, "tibial_ml_mm": 60.0},
    {"size": "2",  "femoral_ml_mm": 59.0, "tibial_ml_mm": 64.0},
    {"size": "3",  "femoral_ml_mm": 63.0, "tibial_ml_mm": 68.0},
    {"size": "4",  "femoral_ml_mm": 67.0, "tibial_ml_mm": 72.0},
    {"size": "5",  "femoral_ml_mm": 71.0, "tibial_ml_mm": 76.0},
    {"size": "6",  "femoral_ml_mm": 75.0, "tibial_ml_mm": 80.0},
    {"size": "7",  "femoral_ml_mm": 79.0, "tibial_ml_mm": 84.0},
    {"size": "8",  "femoral_ml_mm": 83.0, "tibial_ml_mm": 88.0},
]


def recommend_implant_sizes(femoral_width_mm, tibial_width_mm, top_n=3):
    """
    Rank implant sizes by combined closeness of femoral & tibial
    measured widths to the chart's ML dimensions. Returns a ranked list
    of dicts: {size, femoral_ml_mm, tibial_ml_mm, femoral_diff_mm,
    tibial_diff_mm, score}.
    """
    if femoral_width_mm is None or tibial_width_mm is None:
        return []

    scored = []
    for row in IMPLANT_SIZE_CHART:
        f_diff = row["femoral_ml_mm"] - femoral_width_mm
        t_diff = row["tibial_ml_mm"] - tibial_width_mm
        score = math.sqrt(f_diff ** 2 + t_diff ** 2)
        scored.append({
            **row,
            "femoral_diff_mm": round(f_diff, 1),
            "tibial_diff_mm": round(t_diff, 1),
            "score": round(score, 2),
        })

    scored.sort(key=lambda r: r["score"])
    return scored[:top_n]
