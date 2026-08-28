"""
app.py
------
Knee OA Analysis & Patient-Specific Implant Sizing -- Streamlit prototype.

Run with:
    streamlit run app.py

Navigation model
-----------------
This app uses a single-page-app pattern driven by st.session_state rather
than Streamlit's native multipage folder, so that every page can be
gated behind login and behind "which patient is active" state.

Pages: login -> dashboard -> (new_patient | patient_history) -> analysis -> results
"""

import io
from datetime import datetime

import streamlit as st
import numpy as np
import cv2
import pandas as pd
import plotly.graph_objects as go

import database as db
import auth
from utils import image_processing as ip
from utils import analysis as an
from utils import implant_db as idb


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Knee OA & Implant Sizing Platform",
    page_icon="🦵",
    layout="wide",
)

db.init_db()

DEFAULT_STATE = {
    "user": None,
    "page": "login",
    "active_patient": None,   # dict from database.patients
    "pending_result": None,   # dict built by the analysis pipeline, before save
    "pending_vis": None,      # visualization image (numpy array) before save
}
for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def goto(page):
    st.session_state.page = page


# ---------------------------------------------------------------------------
# Shared styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.9rem;
        font-weight: 700;
        color: #1a3c6e;
        margin-bottom: 0;
    }
    .sub-header {
        color: #5a6b7d;
        font-size: 1rem;
        margin-top: 0;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background: #f4f7fb;
        border: 1px solid #dde5ef;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .severity-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        color: white;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SEVERITY_COLOR = {
    "Normal": "#2e9e5b",
    "Mild OA": "#e2a63b",
    "Moderate OA": "#e2703b",
    "Severe OA": "#c73e3e",
    "Indeterminate": "#8a8a8a",
}


def severity_badge(label):
    color = SEVERITY_COLOR.get(label, "#8a8a8a")
    return f'<span class="severity-badge" style="background:{color}">{label}</span>'


# ---------------------------------------------------------------------------
# PAGE: Login / Sign up
# ---------------------------------------------------------------------------

def page_login():
    st.markdown('<p class="main-header">🦵 Knee OA & Implant Sizing Platform</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">AI-assisted medial meniscus assessment and patient-specific '
        'knee implant sizing — clinical decision-support & research prototype.</p>',
        unsafe_allow_html=True,
    )

    tab_login, tab_signup = st.tabs(["🔐 Login", "🆕 Create account"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                ok, msg, user = auth.verify_login(username, password)
                if ok:
                    st.session_state.user = user
                    st.session_state.page = "dashboard"
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with tab_signup:
        with st.form("signup_form"):
            full_name = st.text_input("Full name")
            new_username = st.text_input("Choose a username")
            new_password = st.text_input("Choose a password", type="password")
            confirm_password = st.text_input("Confirm password", type="password")
            role = st.selectbox("Role", ["clinician", "researcher", "admin"])
            submitted = st.form_submit_button("Create account", use_container_width=True)
            if submitted:
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = auth.register_user(new_username, new_password, full_name, role)
                    if ok:
                        st.success(f"{msg} You can now log in from the Login tab.")
                    else:
                        st.error(msg)

    st.caption(
        "Prototype only — not a diagnostic device. All measurements are for research and "
        "clinical decision-support purposes and must be verified by a qualified professional."
    )


# ---------------------------------------------------------------------------
# PAGE: Dashboard (choose existing patient / new patient)
# ---------------------------------------------------------------------------

def page_dashboard():
    user = st.session_state.user
    col1, col2 = st.columns([5, 1])
    with col1:
        st.markdown('<p class="main-header">🦵 Dashboard</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="sub-header">Signed in as <b>{user["username"]}</b> ({user["role"]})</p>',
                     unsafe_allow_html=True)
    with col2:
        if st.button("Log out", use_container_width=True):
            st.session_state.user = None
            st.session_state.active_patient = None
            goto("login")
            st.rerun()

    st.divider()

    tab_existing, tab_new = st.tabs(["🔎 Existing patient", "➕ New patient"])

    with tab_existing:
        st.write("Search by Patient ID (MRN) or name to load their history.")
        query = st.text_input("Search patients", placeholder="e.g. MRN00123 or 'Meena'")
        results = db.search_patients(query) if query else db.list_all_patients()

        if not results:
            st.info("No patients found yet. Add one from the 'New patient' tab.")
        else:
            for p in results[:25]:
                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns([3, 1, 1, 1.4])
                    c1.markdown(f"**{p['full_name']}**  \nMRN: `{p['mrn']}`")
                    c2.markdown(f"Age: {p['age']}")
                    c3.markdown(f"Sex: {p['sex']}")
                    if c4.button("Open →", key=f"open_{p['id']}", use_container_width=True):
                        st.session_state.active_patient = p
                        goto("patient_home")
                        st.rerun()

    with tab_new:
        st.write("Register a new patient. As soon as you submit, you'll be taken straight "
                 "into image upload & analysis for this patient.")
        with st.form("new_patient_form"):
            c1, c2 = st.columns(2)
            full_name = c1.text_input("Full name *")
            mrn = c2.text_input("Patient ID / MRN *", placeholder="Unique identifier")
            c3, c4 = st.columns(2)
            age = c3.number_input("Age", min_value=0, max_value=120, value=55)
            sex = c4.selectbox("Sex", ["F", "M"])
            contact = st.text_input("Contact number / email (optional)")
            notes = st.text_area("Clinical notes (optional)", height=80)
            submitted = st.form_submit_button("Save & start analysis →", use_container_width=True)

            if submitted:
                if not full_name.strip() or not mrn.strip():
                    st.error("Full name and Patient ID are required.")
                elif db.mrn_exists(mrn.strip()):
                    st.error("A patient with this Patient ID already exists. Search for them instead.")
                else:
                    patient_id = db.create_patient(
                        mrn.strip(), full_name.strip(), int(age), sex, contact.strip(),
                        notes.strip(), user["username"]
                    )
                    st.session_state.active_patient = db.get_patient_by_id(patient_id)
                    goto("analysis")
                    st.rerun()


# ---------------------------------------------------------------------------
# PAGE: Patient home (profile + history, entry point to a new analysis)
# ---------------------------------------------------------------------------

def page_patient_home():
    p = st.session_state.active_patient
    if not p:
        goto("dashboard")
        st.rerun()
        return

    top = st.columns([5, 1])
    with top[0]:
        st.markdown(f'<p class="main-header">👤 {p["full_name"]}</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="sub-header">MRN {p["mrn"]} · Age {p["age"]} · Sex {p["sex"]}</p>',
            unsafe_allow_html=True,
        )
    with top[1]:
        if st.button("← Dashboard", use_container_width=True):
            goto("dashboard")
            st.rerun()

    if p.get("notes"):
        st.info(f"Clinical notes: {p['notes']}")

    st.button("➕ New analysis for this patient", type="primary", on_click=lambda: goto("analysis"))

    st.divider()
    st.subheader("📈 Analysis history")

    history = db.get_patient_history(p["id"])
    if not history:
        st.info("No previous analyses for this patient yet. Start a new analysis above.")
        return

    # Trend chart across visits
    dates = [h["created_at"][:10] for h in reversed(history)]
    avg_thickness = [h["meniscus_avg_mm"] for h in reversed(history)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=avg_thickness, mode="lines+markers",
                              name="Avg. medial meniscus thickness (mm)",
                              line=dict(color="#1a3c6e", width=3)))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                       yaxis_title="mm", xaxis_title="Visit date",
                       title="Medial meniscus thickness trend")
    st.plotly_chart(fig, use_container_width=True)

    for h in history:
        with st.expander(f"🗓️ {h['created_at'][:16].replace('T', ' ')} — "
                          f"{severity_badge(h['oa_risk_label'])}", expanded=False):
            st.markdown(severity_badge(h["oa_risk_label"]), unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avg meniscus thickness", f"{h['meniscus_avg_mm']} mm")
            c2.metric("OA risk confidence", f"{h['oa_risk_prob']*100:.1f}%")
            c3.metric("Femoral width", f"{h['femoral_width_mm']} mm")
            c4.metric("Tibial width", f"{h['tibial_width_mm']} mm")

            if h["implant_recommendation"]:
                st.write("**Implant size recommendations:**")
                st.dataframe(pd.DataFrame(h["implant_recommendation"]), hide_index=True,
                             use_container_width=True)

            if h["lifestyle_advice"]:
                st.write("**Lifestyle guidance given:**")
                for item in h["lifestyle_advice"]:
                    st.markdown(f"- {item}")


# ---------------------------------------------------------------------------
# PAGE: Analysis (upload -> pipeline)
# ---------------------------------------------------------------------------

PIPELINE_STAGES = [
    "1. Upload",
    "2. Preprocess",
    "3. Bone / meniscus segmentation",
    "4. Meniscus thickness measurement",
    "5. OA risk analysis",
    "6. Bone measurement",
    "7. Implant size recommendation",
    "8. Results",
]


def page_analysis():
    p = st.session_state.active_patient
    if not p:
        goto("dashboard")
        st.rerun()
        return

    top = st.columns([5, 1])
    with top[0]:
        st.markdown('<p class="main-header">🩻 New Analysis</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="sub-header">Patient: <b>{p["full_name"]}</b> (MRN {p["mrn"]})</p>',
                     unsafe_allow_html=True)
    with top[1]:
        if st.button("← Patient", use_container_width=True):
            goto("patient_home")
            st.rerun()

    st.caption(" → ".join(PIPELINE_STAGES))
    st.divider()

    uploaded = st.file_uploader(
        "Upload knee image (DICOM .dcm, or JPG/PNG X-ray/MRI slice)",
        type=["dcm", "dicom", "png", "jpg", "jpeg"],
    )

    with st.expander("⚙️ Advanced options"):
        medial_fraction = st.slider(
            "Medial compartment width (fraction of joint width sampled)",
            0.2, 1.0, 0.5, 0.05,
        )
        n_samples = st.slider("Number of thickness sample points", 5, 30, 15)
        manual_spacing = st.number_input(
            "Override pixel spacing (mm/pixel) — leave 0 to auto-detect / use default",
            min_value=0.0, max_value=2.0, value=0.0, step=0.01,
        )

    if uploaded is None:
        st.info("Upload an image to run the analysis pipeline.")
        return

    if st.button("▶ Run analysis pipeline", type="primary"):
        with st.status("Running pipeline...", expanded=True) as status:
            file_bytes = uploaded.read()

            st.write("**Stage 1-2 — Loading & preprocessing image**")
            gray, meta = ip.load_image(file_bytes, uploaded.name)
            if manual_spacing > 0:
                meta["pixel_spacing_mm"] = manual_spacing
            pre = ip.preprocess(gray)
            st.write(f"Detected modality: `{meta['modality']}` · "
                     f"Pixel spacing: `{meta['pixel_spacing_mm']} mm/px`")

            st.write("**Stage 3 — Bone & joint-space segmentation (heuristic)**")
            seg = ip.segment_bones(pre)

            st.write("**Stage 4 — Medial meniscus thickness measurement**")
            profile, sample_points = an.measure_meniscus_thickness(
                seg, meta["pixel_spacing_mm"], n_samples=n_samples, medial_fraction=medial_fraction
            )
            summary = an.summarize_meniscus_profile(profile)

            st.write("**Stage 5 — OA risk analysis**")
            oa_label, oa_prob, oa_probs = an.predict_oa_risk(p["age"], p["sex"], profile)

            st.write("**Stage 6 — Femoral / tibial bone measurement**")
            bones = an.measure_bone_dimensions(seg, meta["pixel_spacing_mm"])

            st.write("**Stage 7 — Implant size recommendation**")
            implants = idb.recommend_implant_sizes(
                bones["femoral_width_mm"], bones["tibial_width_mm"]
            )

            lifestyle = an.get_lifestyle_advice(oa_label)

            vis = ip.overlay_segmentation(pre, seg, sample_points)

            status.update(label="Pipeline complete ✅", state="complete")

        result = {
            "image_name": uploaded.name,
            "modality": meta["modality"],
            "pixel_spacing_mm": meta["pixel_spacing_mm"],
            "meniscus_profile": profile,
            "meniscus_avg_mm": summary["avg_mm"],
            "meniscus_min_mm": summary["min_mm"],
            "meniscus_max_mm": summary["max_mm"],
            "oa_risk_label": oa_label,
            "oa_risk_prob": oa_prob,
            "oa_risk_probs": oa_probs,
            "femoral_width_mm": bones["femoral_width_mm"],
            "femoral_ap_mm": bones["femoral_ap_mm"],
            "tibial_width_mm": bones["tibial_width_mm"],
            "tibial_ap_mm": bones["tibial_ap_mm"],
            "implant_recommendation": implants,
            "lifestyle_advice": lifestyle,
        }
        st.session_state.pending_result = result
        st.session_state.pending_vis = vis
        goto("results")
        st.rerun()


# ---------------------------------------------------------------------------
# PAGE: Results
# ---------------------------------------------------------------------------

def page_results():
    p = st.session_state.active_patient
    result = st.session_state.pending_result
    vis = st.session_state.pending_vis

    if not p or not result:
        goto("dashboard")
        st.rerun()
        return

    st.markdown('<p class="main-header">📊 Results</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="sub-header">{p["full_name"]} (MRN {p["mrn"]}) — {result["image_name"]}</p>',
        unsafe_allow_html=True,
    )

    col_img, col_summary = st.columns([1.1, 1])

    with col_img:
        st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                  caption="Detected femur (blue) / tibia (orange) with meniscus sample lines (red)",
                  use_container_width=True)

    with col_summary:
        st.markdown(f"### OA Risk: {severity_badge(result['oa_risk_label'])}", unsafe_allow_html=True)
        st.caption(f"Model confidence: {result['oa_risk_prob']*100:.1f}%")

        probs_df = pd.DataFrame(
            {"Category": list(result["oa_risk_probs"].keys()),
             "Probability": list(result["oa_risk_probs"].values())}
        )
        fig = go.Figure(go.Bar(
            x=probs_df["Probability"], y=probs_df["Category"], orientation="h",
            marker_color=[SEVERITY_COLOR.get(c, "#888") for c in probs_df["Category"]],
        ))
        fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), xaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg thickness", f"{result['meniscus_avg_mm']} mm")
        c2.metric("Min", f"{result['meniscus_min_mm']} mm")
        c3.metric("Max", f"{result['meniscus_max_mm']} mm")

    st.divider()

    tab_menisc, tab_bones, tab_implant, tab_lifestyle = st.tabs(
        ["🧩 Meniscus profile", "🦴 Bone measurements", "🔩 Implant sizing", "🥗 Lifestyle guidance"]
    )

    with tab_menisc:
        prof_df = pd.DataFrame(result["meniscus_profile"])
        if not prof_df.empty:
            fig2 = go.Figure(go.Scatter(x=prof_df["location_pct"], y=prof_df["thickness_mm"],
                                         mode="lines+markers", line=dict(color="#c73e3e")))
            fig2.update_layout(height=320, xaxis_title="Position across medial joint space (%)",
                                yaxis_title="Thickness (mm)", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig2, use_container_width=True)
            st.dataframe(prof_df, hide_index=True, use_container_width=True)
        else:
            st.warning("No valid thickness samples were found — try adjusting advanced options.")

    with tab_bones:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Femur**")
            st.metric("Femoral width (ML)", f"{result['femoral_width_mm']} mm")
            st.metric("Femoral AP (proxy)", f"{result['femoral_ap_mm']} mm")
        with c2:
            st.markdown("**Tibia**")
            st.metric("Tibial width (ML)", f"{result['tibial_width_mm']} mm")
            st.metric("Tibial AP (proxy)", f"{result['tibial_ap_mm']} mm")
        st.caption(
            "AP (anteroposterior) values are a simplified proxy derived from a single AP view; "
            "a lateral or cross-sectional series is needed for a clinically accurate AP measurement."
        )

    with tab_implant:
        if result["implant_recommendation"]:
            st.write("Ranked closest-matching implant sizes (lower score = closer match):")
            st.dataframe(pd.DataFrame(result["implant_recommendation"]), hide_index=True,
                         use_container_width=True)
        else:
            st.warning("Could not compute implant recommendations from current measurements.")

    with tab_lifestyle:
        st.write(f"Suggestions based on estimated status: {severity_badge(result['oa_risk_label'])}",
                 unsafe_allow_html=True)
        for item in result["lifestyle_advice"]:
            st.markdown(f"- {item}")
        st.caption("General guidance only — not a substitute for individualized medical advice.")

    st.divider()
    col_save, col_discard = st.columns(2)
    with col_save:
        if st.button("💾 Save to patient history", type="primary", use_container_width=True):
            db.save_analysis(p["id"], st.session_state.user["username"], result)
            st.success("Saved to patient history.")
            st.session_state.pending_result = None
            st.session_state.pending_vis = None
            goto("patient_home")
            st.rerun()
    with col_discard:
        if st.button("🗑️ Discard result", use_container_width=True):
            st.session_state.pending_result = None
            st.session_state.pending_vis = None
            goto("analysis")
            st.rerun()

    st.info(
        "⚠️ Research / decision-support prototype. All AI-generated measurements should be "
        "verified by a qualified radiologist or orthopedic specialist before clinical use."
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

PAGES = {
    "login": page_login,
    "dashboard": page_dashboard,
    "patient_home": page_patient_home,
    "analysis": page_analysis,
    "results": page_results,
}


def main():
    if st.session_state.user is None:
        page_login()
        return

    if st.session_state.page not in PAGES or st.session_state.page == "login":
        st.session_state.page = "dashboard"

    with st.sidebar:
        st.markdown("### 🦵 Knee OA Platform")
        if st.session_state.user:
            st.write(f"**{st.session_state.user['username']}**")
            st.caption(st.session_state.user["role"])
        if st.session_state.active_patient:
            st.divider()
            st.markdown("**Active patient**")
            st.write(st.session_state.active_patient["full_name"])
            st.caption(f"MRN {st.session_state.active_patient['mrn']}")
        st.divider()
        st.caption(f"Session time: {datetime.now().strftime('%H:%M:%S')}")

    PAGES[st.session_state.page]()


if __name__ == "__main__":
    main()
