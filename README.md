# Knee OA Analysis & Patient-Specific Implant Sizing — Prototype

AI-assisted platform for (1) medial meniscus thickness measurement & knee
osteoarthritis (OA) risk analysis, and (2) femoral/tibial measurement &
implant size recommendation for total knee arthroplasty (TKA) planning.

This is a **working end-to-end prototype/scaffold**: login → patient
management → 8-stage image analysis pipeline → results → saved history.
Segmentation and OA risk currently use heuristic / classically-trained
placeholder methods on **synthetic assumptions**, clearly marked in code,
so the full pipeline and UI can be demonstrated before investing in a
trained deep-learning model on real, labelled clinical data.

> ⚠️ **Not a diagnostic device.** For research / clinical decision-support
> demonstration only. All outputs must be reviewed by a qualified medical
> professional before any clinical use.

---

## 1. Features

- 🔐 **Login & sign-up** — PBKDF2-hashed passwords (stdlib `hashlib` + `secrets`), no plaintext storage.
- 👤 **Patient management**
  - **Existing patient** → search by Patient ID (MRN) or name → opens their profile with full analysis **history** and trend chart.
  - **New patient** → short intake form → immediately routed into image upload & analysis for that patient.
- 🩻 **8-stage analysis pipeline**
  1. Upload (DICOM `.dcm`, or JPG/PNG)
  2. Preprocessing (denoise, CLAHE contrast enhancement, resize)
  3. Bone / joint-space segmentation (heuristic: Otsu threshold + morphology + contours)
  4. Medial meniscus thickness measurement (sampled across joint space, converted to mm via pixel spacing)
  5. OA risk analysis (RandomForest classifier — see note below on training data)
  6. Femoral & tibial bone measurement (width / AP proxy, mm)
  7. Implant size recommendation (nearest-match against a structured implant sizing chart)
  8. Results — visual overlay, charts, and OA-severity-based **exercise & diet guidance**
- 💾 Every completed analysis is saved to that patient's history (SQLite) and shown on a trend chart across visits.
- 📊 Interactive Plotly charts + image overlay showing detected femur/tibia and sample measurement lines.

## 2. Project structure

```
knee_oa_app/
├── app.py                     # Streamlit UI & page routing (login/dashboard/patient/analysis/results)
├── auth.py                    # Password hashing & login/signup logic
├── database.py                # SQLite schema & CRUD (users, patients, analyses)
├── requirements.txt
├── .streamlit/config.toml     # Theme
├── data/                      # SQLite DB file lives here at runtime (auto-created)
└── utils/
    ├── image_processing.py    # Load/preprocess images, heuristic segmentation, overlay drawing
    ├── analysis.py            # Meniscus thickness, OA risk model, bone measurement, lifestyle advice
    └── implant_db.py          # Implant sizing chart + nearest-match logic
```

## 3. Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. On first run it auto-creates
`data/knee_oa.db`. Create an account from the **Create account** tab, then
log in.

## 4. Important honesty notes about the current implementation

This was built as a **fast, demonstrable scaffold**, matching the original
brief that placeholder/heuristic methods and synthetic data are
acceptable at this stage. Before any real research or clinical use:

| Component | Current state | What real deployment needs |
|---|---|---|
| Bone/meniscus segmentation | Classical CV heuristic (thresholding + contours) approximates femur/tibia region and joint gap. Does **not** segment meniscus tissue itself, only the femur–tibia gap as a proxy. | A trained deep learning segmentation model (e.g. MONAI/PyTorch UNet or SegResNet) trained on expert-annotated femur/tibia/meniscus masks. |
| OA risk model | `RandomForestClassifier` trained at runtime on a **synthetic** dataset that encodes a plausible (not clinically validated) relationship between age/sex/thickness and severity. | Retrain on a real cohort with clinically labelled OA severity (e.g. Kellgren–Lawrence grades) and validated meniscus measurements. |
| Bone AP (anteroposterior) dimensions | Rough proxy derived from a single AP-view bounding box — not a true AP measurement. | Lateral view or cross-sectional (CT/MRI) imaging for accurate AP dimensions. |
| Implant sizing chart | Illustrative static table, not from any real manufacturer. | Replace with your institution's actual implant system sizing chart(s). |
| Pixel spacing | Read from DICOM `PixelSpacing` tag when available; otherwise a default assumption is used and shown in the UI. | Always source from image metadata; flag/reject images without reliable calibration. |

All of these are isolated in `utils/image_processing.py`, `utils/analysis.py`,
and `utils/implant_db.py` so they can be swapped out independently without
touching the UI or database layers.

## 5. Roadmap / suggested next steps

1. Collect/curate labelled knee imaging data (femur, tibia, meniscus masks; OA severity labels).
2. Train a MONAI/PyTorch segmentation model; replace `segment_bones()`.
3. Replace the synthetic OA classifier training data with real cohort data; consider adding more features (e.g. joint space narrowing, osteophyte detection).
4. Source a real implant sizing chart from your target implant vendor(s) and load it into `implant_db.py`.
5. Add role-based access control (e.g. admin can manage users; clinicians restricted to their own patients) if needed for multi-user deployment.
6. Add audit logging and stricter validation before any real patient data is stored.
