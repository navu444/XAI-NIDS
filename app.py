import os
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

warnings.filterwarnings("ignore", message="X does not have valid feature names")

st.set_page_config(
    page_title="XAI-IDS | SOC Triage Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "LightGBM_cw_top20.joblib")
MAPIE_PATH = os.path.join(BASE_DIR, "models", "mapie_lgb_top20_alpha05.joblib")
FEATS_PATH = os.path.join(BASE_DIR, "results", "selected_features.json")
META_PATH  = os.path.join(BASE_DIR, "data_processed", "metadata.json")
DEMO_PATH  = os.path.join(BASE_DIR, "data_processed", "soc_demo_sample.parquet")


@st.cache_resource
def load_artifacts():
    with open(META_PATH) as f:
        meta = json.load(f)
    with open(FEATS_PATH) as f:
        feat_info = json.load(f)

    label_mapping = {int(k): v for k, v in meta["label_mapping"].items()}
    class_names = [label_mapping[i] for i in range(len(label_mapping))]
    features = feat_info["features"]

    clf = joblib.load(MODEL_PATH)
    cp_model = joblib.load(MAPIE_PATH)
    explainer = shap.TreeExplainer(clf)
    return clf, cp_model, explainer, features, class_names


def run_conformal_inference(cp_model, clf, X_df, class_names, alpha=0.05):
    t0 = time.perf_counter()
    probs = clf.predict_proba(X_df)

    # Support both MAPIE >= 1.0 (predict_set) and MAPIE 0.8/0.9 (predict)
    if hasattr(cp_model, "predict_set"):
        y_pred, y_ps = cp_model.predict_set(X_df)
    else:
        y_pred, y_ps = cp_model.predict(X_df, alpha=alpha)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_ps = np.asarray(y_ps, dtype=bool)
    if y_ps.ndim == 3:
        y_ps = y_ps[:, :, 0]

    set_sizes = y_ps.sum(axis=1)
    pred_labels = [class_names[int(i)] for i in y_pred]
    max_probs = probs.max(axis=1)

    pred_sets = [
        ", ".join([class_names[j] for j in range(len(class_names)) if y_ps[i, j]]) or "EMPTY (ABSTAIN)"
        for i in range(len(X_df))
    ]
    triage_status = np.where(set_sizes == 1, "AUTO_ACCEPT", "SOC_REVIEW")

    out = pd.DataFrame({
        "Flow_ID": np.arange(len(X_df)),
        "Triage_Status": triage_status,
        "Pred_Label": pred_labels,
        "Max_Prob": np.round(max_probs, 4),
        "Set_Size": set_sizes,
        "Prediction_Set": pred_sets,
    })
    return out, probs, y_ps, elapsed_ms


def compute_local_shap(explainer, x_row_df, pred_idx):
    t0 = time.perf_counter()
    sv = explainer.shap_values(x_row_df)
    shap_ms = (time.perf_counter() - t0) * 1000.0

    if isinstance(sv, list):
        vals = np.asarray(sv[pred_idx][0], dtype=float)
    else:
        vals = np.asarray(sv[0, :, pred_idx], dtype=float)
    return vals, shap_ms


# --- Load Core Artifacts ---
try:
    clf, cp_model, explainer, FEATURES, CLASS_NAMES = load_artifacts()
except Exception as e:
    st.error(f"Could not load model/metadata artifacts. Check your folder paths.\n\nError: {e}")
    st.stop()

# --- Header ---
st.title("🛡️ XAI-IDS: Explainable & Uncertainty-Aware SOC Dashboard")
st.caption(
    "Offline CPU-friendly flow-log triage | LightGBM (ClassWeighted, Top-20 TreeSHAP features) + "
    "MAPIE Split Conformal Prediction (Target Coverage: 95%, α = 0.05)"
)

# --- Sidebar: Data Source & Filters ---
st.sidebar.header("1. Flow Log Source")
source_mode = st.sidebar.radio(
    "Select Input",
    ["Preloaded CIC-IDS2017 Demo Slice", "Upload Flow Logs (CSV / Parquet)"]
)

raw_df = None
if source_mode == "Preloaded CIC-IDS2017 Demo Slice":
    if os.path.exists(DEMO_PATH):
        raw_df = pd.read_parquet(DEMO_PATH)
        st.sidebar.success(f"Loaded {len(raw_df):,} flows from demo slice.")
    else:
        st.sidebar.error("soc_demo_sample.parquet not found in data_processed/.")
        st.stop()
else:
    uploaded = st.sidebar.file_uploader("Upload CSV or Parquet with Top-20 features", type=["csv", "parquet"])
    if uploaded is None:
        st.info("Upload a CSV or Parquet file containing the 20 selected CIC-IDS2017 flow features, or switch to the preloaded demo slice in the sidebar.")
        st.stop()
    raw_df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_parquet(uploaded)
    raw_df.columns = raw_df.columns.str.strip()

# Validate required features
missing_feats = [f for f in FEATURES if f not in raw_df.columns]
if missing_feats:
    st.error(f"Uploaded file is missing required features: {missing_feats}")
    st.stop()

X_input = raw_df[FEATURES].astype(np.float32)

# Run live inference + conformal prediction
results_df, probs_all, y_ps_all, total_inf_ms = run_conformal_inference(
    cp_model, clf, X_input, CLASS_NAMES, alpha=0.05
)

# Attach ground truth if present (for offline evaluation / demo)
has_true_label = "True_Label" in raw_df.columns
if has_true_label:
    results_df.insert(1, "True_Label", raw_df["True_Label"].values)
    name_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    true_idx = np.array([name_to_idx.get(v, -1) for v in raw_df["True_Label"].values])
    valid_mask = true_idx >= 0
    emp_coverage = y_ps_all[np.arange(len(X_input))[valid_mask], true_idx[valid_mask]].mean() if valid_mask.any() else None
else:
    emp_coverage = None

# --- Top KPI Strip ---
n_total = len(results_df)
n_accept = int((results_df["Triage_Status"] == "AUTO_ACCEPT").sum())
n_review = int((results_df["Triage_Status"] == "SOC_REVIEW").sum())
ms_per_flow = total_inf_ms / max(n_total, 1)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Flows Analyzed", f"{n_total:,}")
c2.metric("Auto-Accepted (|C|=1)", f"{n_accept:,}", f"{n_accept/n_total*100:.1f}%")
c3.metric("Flagged for SOC Review", f"{n_review:,}", f"{n_review/n_total*100:.1f}% abstained", delta_color="inverse")
c4.metric("Empirical Coverage", f"{emp_coverage*100:.2f}%" if emp_coverage is not None else "N/A (Unlabeled)")
c5.metric("Inference Latency", f"{ms_per_flow:.3f} ms/flow", f"{total_inf_ms:.0f} ms batch")

st.divider()

# --- Main Tabs ---
tab_triage, tab_shap, tab_overview = st.tabs([
    "📋 Alert Triage Queue",
    "🔍 Per-Alert TreeSHAP Inspector",
    "📊 Traffic & Conformal Overview"
])

# === TAB 1: TRIAGE QUEUE ===
with tab_triage:
    f1, f2, f3 = st.columns(3)
    status_filter = f1.multiselect(
        "Filter by Triage Status",
        ["SOC_REVIEW", "AUTO_ACCEPT"],
        default=["SOC_REVIEW", "AUTO_ACCEPT"]
    )
    class_filter = f2.multiselect(
        "Filter by Predicted Class",
        CLASS_NAMES,
        default=CLASS_NAMES
    )
    max_rows = f3.slider("Max rows to display", 50, min(1500, n_total), min(300, n_total), step=50)

    filtered = results_df[
        results_df["Triage_Status"].isin(status_filter) &
        results_df["Pred_Label"].isin(class_filter)
    ]

    st.write(f"Showing **{min(len(filtered), max_rows):,}** of **{len(filtered):,}** matching flows.")
    st.dataframe(filtered.head(max_rows), use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Export Filtered Triage Alerts (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="xai_ids_triage_alerts.csv",
        mime="text/csv"
    )

# === TAB 2: PER-ALERT TREESHAP INSPECTOR ===
with tab_shap:
    st.subheader("Inspect Individual Flow Alert")

    col_pick1, col_pick2 = st.columns([1, 2])
    quick_mode = col_pick1.radio(
        "Quick Filter",
        ["All Flows", "SOC_REVIEW (Uncertain) Only", "Detected Attacks Only"]
    )

    if quick_mode == "SOC_REVIEW (Uncertain) Only":
        candidate_ids = results_df[results_df["Triage_Status"] == "SOC_REVIEW"]["Flow_ID"].tolist()
    elif quick_mode == "Detected Attacks Only":
        candidate_ids = results_df[results_df["Pred_Label"] != "Benign"]["Flow_ID"].tolist()
    else:
        candidate_ids = results_df["Flow_ID"].tolist()

    if not candidate_ids:
        st.warning("No flows match this quick filter.")
    else:
        selected_id = col_pick2.selectbox("Select Flow_ID to Audit", candidate_ids, index=0)
        row_info = results_df.loc[results_df["Flow_ID"] == selected_id].iloc[0]
        pred_name = row_info["Pred_Label"]
        pred_idx = CLASS_NAMES.index(pred_name)

        # Verdict Banner
        if row_info["Triage_Status"] == "SOC_REVIEW":
            st.warning(
                f"⚠️ **ESCALATE TO SOC REVIEW (ABSTAIN)** — Conformal Prediction Set: `{row_info['Prediction_Set']}` "
                f"(Size: {row_info['Set_Size']}) | Top Model Guess: **{pred_name}** ({row_info['Max_Prob']*100:.2f}%)"
            )
        else:
            st.success(
                f"✅ **AUTO-ACCEPTED SINGLETON** — Conformal Prediction Set: `{row_info['Prediction_Set']}` "
                f"| Predicted: **{pred_name}** ({row_info['Max_Prob']*100:.2f}%)"
            )

        if has_true_label:
            st.caption(f"Ground-Truth Label (Evaluation Mode): **{row_info['True_Label']}**")

        # Compute On-Demand TreeSHAP
        x_single = X_input.iloc[[selected_id]]
        shap_vals, shap_ms = compute_local_shap(explainer, x_single, pred_idx)

        shap_df = pd.DataFrame({
            "Feature": FEATURES,
            "Flow_Value": x_single.iloc[0].values,
            "SHAP_Value": shap_vals,
            "Abs_SHAP": np.abs(shap_vals)
        }).sort_values("Abs_SHAP", ascending=False)

        left_col, right_col = st.columns([3, 2])

        with left_col:
            top_n = shap_df.head(12).iloc[::-1]
            bar_colors = ["#DC2626" if v > 0 else "#2563EB" for v in top_n["SHAP_Value"]]
            fig_shap = go.Figure(go.Bar(
                x=top_n["SHAP_Value"],
                y=[f"{f} = {v:.2g}" for f, v in zip(top_n["Feature"], top_n["Flow_Value"])],
                orientation="h",
                marker_color=bar_colors
            ))
            fig_shap.update_layout(
                title=f"Top-12 TreeSHAP Feature Contributions for '{pred_name}' ({shap_ms:.1f} ms)",
                xaxis_title="SHAP Value (Red = pushes toward class, Blue = pushes away)",
                height=440,
                margin=dict(l=10, r=10, t=45, b=30)
            )
            st.plotly_chart(fig_shap, use_container_width=True)

        with right_col:
            prob_df = pd.DataFrame({
                "Class": CLASS_NAMES,
                "Probability": probs_all[selected_id],
                "In_Conformal_Set": ["Yes" if y_ps_all[selected_id, i] else "No" for i in range(len(CLASS_NAMES))]
            }).sort_values("Probability", ascending=True)

            fig_prob = px.bar(
                prob_df,
                x="Probability",
                y="Class",
                color="In_Conformal_Set",
                color_discrete_map={"Yes": "#16A34A", "No": "#94A3B8"},
                orientation="h",
                title="Class Probabilities & Conformal Set Membership"
            )
            fig_prob.update_layout(height=440, margin=dict(l=10, r=10, t=45, b=30))
            st.plotly_chart(fig_prob, use_container_width=True)

# === TAB 3: OVERVIEW CHARTS ===
with tab_overview:
    ov1, ov2 = st.columns(2)

    with ov1:
        triage_by_class = results_df.groupby(["Pred_Label", "Triage_Status"]).size().reset_index(name="Count")
        fig_dist = px.bar(
            triage_by_class,
            x="Pred_Label",
            y="Count",
            color="Triage_Status",
            barmode="stack",
            color_discrete_map={"AUTO_ACCEPT": "#16A34A", "SOC_REVIEW": "#D97706"},
            title="Predicted Class Distribution by Triage Outcome"
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with ov2:
        set_counts = results_df["Set_Size"].value_counts().sort_index().reset_index()
        set_counts.columns = ["Set_Size", "Flows"]
        set_counts["Set_Size"] = set_counts["Set_Size"].astype(str)
        fig_sets = px.bar(
            set_counts,
            x="Set_Size",
            y="Flows",
            title="Conformal Prediction Set Size Distribution (α = 0.05)",
            color_discrete_sequence=["#2563EB"]
        )
        st.plotly_chart(fig_sets, use_container_width=True)