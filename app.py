"""
Emotion Recognition in Mental Health Support Forum Conversations
------------------------------------------------------------------
Streamlit app: classify the expressed emotion of each message in a
peer-support forum thread, visualize how it evolves across the thread
("emotional trajectory"), and compare the ML models behind it.

Run:
    streamlit run app.py
"""

import os
import sys
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from emotion_taxonomy import EMOTION_LABELS, EMOTION_COLORS, DISCLAIMER  # noqa: E402
import trajectory as traj  # noqa: E402

HERE = os.path.dirname(__file__)
MODELS_DIR = os.path.join(HERE, "models")
DATA_DIR = os.path.join(HERE, "data")

st.set_page_config(
    page_title="Forum Emotion Trajectory",
    page_icon="\U0001F4AC",
    layout="wide",
)

# ---------------------------------------------------------------------
# Loading (cached so the app doesn't reload models on every interaction)
# ---------------------------------------------------------------------

@st.cache_resource
def load_vectorizer():
    path = os.path.join(MODELS_DIR, "vectorizer.joblib")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_resource
def load_all_models():
    all_dir = os.path.join(MODELS_DIR, "all_models")
    models = {}
    if os.path.isdir(all_dir):
        for fname in os.listdir(all_dir):
            if fname.endswith(".joblib"):
                name = fname[:-len(".joblib")].replace("_", " ")
                models[name] = joblib.load(os.path.join(all_dir, fname))
    return models


@st.cache_data
def load_leaderboard():
    path = os.path.join(MODELS_DIR, "leaderboard.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_confusion_matrices():
    path = os.path.join(MODELS_DIR, "confusion_matrices.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_sample_threads():
    path = os.path.join(DATA_DIR, "sample_forum_threads.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def predict_with_confidence(model, vectorizer, texts):
    """Returns (predicted_labels, confidence_0_to_1_or_None)."""
    X = vectorizer.transform(texts)
    preds = model.predict(X)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        conf = proba.max(axis=1)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if scores.ndim == 1:  # binary edge case, not expected here
            scores = np.vstack([-scores, scores]).T
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        soft = exp / exp.sum(axis=1, keepdims=True)
        conf = soft.max(axis=1)
    else:
        conf = np.full(len(texts), np.nan)

    return preds, conf


def parse_pasted_conversation(raw_text: str) -> pd.DataFrame:
    """
    Turns pasted text into a DataFrame of messages.
    Accepts either plain lines ("one message per line") or
    "role: message" lines (role becomes author_role).
    """
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    rows = []
    for i, line in enumerate(lines, start=1):
        role = ""
        text = line
        if ":" in line[:20]:  # look for a short "role:" prefix only
            possible_role, rest = line.split(":", 1)
            if 1 <= len(possible_role.split()) <= 3 and rest.strip():
                role, text = possible_role.strip(), rest.strip()
        rows.append({"message_order": i, "author_role": role, "text": text})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

st.sidebar.title("\U0001F4AC Forum Emotion Trajectory")
st.sidebar.caption("ML \u00d7 Emotional Spectrum Evaluation project")

vectorizer = load_vectorizer()
all_models = load_all_models()
leaderboard = load_leaderboard()

if vectorizer is None or not all_models:
    st.sidebar.error(
        "No trained models found. Run `python models/train_models.py` first "
        "(see README.md)."
    )
    st.stop()

best_model_name = leaderboard["best_model"] if leaderboard else list(all_models)[0]
model_choice = st.sidebar.selectbox(
    "Model used for prediction",
    options=list(all_models.keys()),
    index=list(all_models.keys()).index(best_model_name)
    if best_model_name in all_models else 0,
    help="Defaults to the best-performing model from training (see the "
         "'Model Comparison' tab). You can switch models to compare "
         "predictions.",
)
if model_choice == best_model_name:
    st.sidebar.success(f"\u2b50 {model_choice} (best by macro-F1)")

st.sidebar.divider()
st.sidebar.info(DISCLAIMER)

# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------

tab_analyze, tab_compare, tab_about = st.tabs(
    ["\U0001F4C8 Analyze a Thread", "\U0001F3C6 Model Comparison", "\u2139\ufe0f About"]
)

# ============================== TAB 1 =================================
with tab_analyze:
    st.header("Analyze a support-thread conversation")
    st.caption(
        "Paste a conversation, upload a CSV, or load a bundled sample thread. "
        "Each message is classified independently, then plotted in order to "
        "show the thread's emotional trajectory."
    )

    input_mode = st.radio(
        "Input method",
        ["Paste text", "Upload CSV", "Load sample thread"],
        horizontal=True,
    )

    thread_df = None

    if input_mode == "Paste text":
        st.caption(
            'One message per line. Optionally prefix with a short role, '
            'e.g. `seeker: I had a rough day.` / `peer: sending you strength.`'
        )
        raw = st.text_area(
            "Conversation",
            height=220,
            placeholder=(
                "seeker: I've been feeling really down since the breakup.\n"
                "peer: Sending you so much strength, you are not alone in this.\n"
                "seeker: Thank you, that actually helps.\n"
                "peer: We're all here for you, please keep talking to us.\n"
                "seeker: I think things might finally be turning around for me."
            ),
        )
        if st.button("Analyze conversation", type="primary"):
            if raw.strip():
                thread_df = parse_pasted_conversation(raw)
            else:
                st.warning("Paste at least one message first.")

    elif input_mode == "Upload CSV":
        st.caption("CSV needs a `text` column. Optional: `message_order`, `author_role`.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            df_up = pd.read_csv(uploaded)
            if "text" not in df_up.columns:
                st.error("CSV must contain a `text` column.")
            else:
                if "message_order" not in df_up.columns:
                    df_up["message_order"] = range(1, len(df_up) + 1)
                if "author_role" not in df_up.columns:
                    df_up["author_role"] = ""
                thread_df = df_up

    else:  # Load sample thread
        samples = load_sample_threads()
        if samples is None:
            st.warning("No sample data found. Run data/generate_synthetic_data.py.")
        else:
            thread_ids = samples["thread_id"].unique().tolist()
            chosen = st.selectbox("Sample thread", thread_ids)
            thread_df = samples[samples["thread_id"] == chosen].sort_values("message_order")

    # -------- Run prediction + visualize --------
    if thread_df is not None and len(thread_df) > 0:
        model = all_models[model_choice]
        preds, conf = predict_with_confidence(model, vectorizer, thread_df["text"].tolist())

        result = thread_df.reset_index(drop=True).copy()
        result["predicted_emotion"] = preds
        result["confidence"] = conf
        result = traj.add_valence(result, "predicted_emotion")
        result["rolling_valence"] = traj.rolling_valence(result, window=3)

        st.subheader("Message-by-message predictions")
        show_cols = [c for c in ["message_order", "author_role", "text",
                                  "predicted_emotion", "confidence"] if c in result.columns]
        st.dataframe(
            result[show_cols].style.format({"confidence": "{:.0%}"})
            if "confidence" in show_cols else result[show_cols],
            use_container_width=True,
            hide_index=True,
        )

        summary = traj.summarize_thread(result, "predicted_emotion")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Messages", summary["n_messages"])
        c2.metric("Dominant emotion", summary["dominant_emotion"])
        c3.metric("Avg. valence (-1 to +1)", summary["avg_valence"])
        c4.metric("Volatility", summary["volatility"],
                   help="Mean absolute swing in valence between consecutive messages.")

        shift = summary["net_shift"]
        shift_word = "improved" if shift > 0.05 else ("declined" if shift < -0.05 else "stayed roughly flat")
        st.caption(
            f"Second half vs. first half of the thread: valence {shift_word} "
            f"(net shift = {shift:+.2f})."
        )

        st.subheader("Emotional trajectory")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=result["message_order"], y=result["valence"],
            mode="markers", name="Per-message valence",
            marker=dict(
                size=11,
                color=[EMOTION_COLORS.get(e, "#999") for e in result["predicted_emotion"]],
            ),
            text=result["predicted_emotion"],
            hovertemplate="Message %{x}<br>Emotion: %{text}<br>Valence: %{y:.2f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=result["message_order"], y=result["rolling_valence"],
            mode="lines", name="Rolling average (window=3)",
            line=dict(color="#495057", width=2, dash="dash"),
        ))
        fig.update_layout(
            xaxis_title="Message order",
            yaxis_title="Valence (negative \u2192 positive)",
            yaxis_range=[-1.1, 1.1],
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Emotion distribution")
            dist = pd.Series(summary["distribution"]).reset_index()
            dist.columns = ["emotion", "proportion"]
            fig2 = px.bar(
                dist, x="emotion", y="proportion", color="emotion",
                color_discrete_map=EMOTION_COLORS,
            )
            fig2.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig2, use_container_width=True)

        with col_b:
            st.subheader("Emotion transitions")
            tm = traj.transition_matrix(result, "predicted_emotion")
            fig3 = px.imshow(
                tm, text_auto=True, color_continuous_scale="Blues",
                labels=dict(x="Next message emotion", y="Current message emotion", color="Count"),
            )
            fig3.update_layout(height=350)
            st.plotly_chart(fig3, use_container_width=True)

        st.caption(DISCLAIMER)

# ============================== TAB 2 =================================
with tab_compare:
    st.header("Model comparison (the ML part of this project)")

    if leaderboard is None:
        st.warning("No leaderboard.json found. Run models/train_models.py.")
    else:
        lb = leaderboard["leaderboard"]
        metrics_df = pd.DataFrame(lb).T[
            ["accuracy", "macro_precision", "macro_recall", "macro_f1", "train_time_sec"]
        ].sort_values("macro_f1", ascending=False)
        metrics_df.index.name = "model"

        st.subheader("Leaderboard")
        st.dataframe(
            metrics_df.style.highlight_max(
                subset=["accuracy", "macro_precision", "macro_recall", "macro_f1"],
                color="#d3f9d8",
            ).format("{:.3f}"),
            use_container_width=True,
        )
        st.success(f"\u2b50 Best model by macro-F1: **{leaderboard['best_model']}**")

        st.subheader("Accuracy vs. macro-F1 by model")
        plot_df = metrics_df.reset_index().melt(
            id_vars="model", value_vars=["accuracy", "macro_f1"],
            var_name="metric", value_name="score",
        )
        fig4 = px.bar(plot_df, x="model", y="score", color="metric", barmode="group")
        fig4.update_layout(height=380, yaxis_range=[0, 1])
        st.plotly_chart(fig4, use_container_width=True)

        st.subheader("Confusion matrix")
        cms = load_confusion_matrices()
        if cms:
            cm_model = st.selectbox("Model", list(cms.keys()), key="cm_model")
            cm_info = cms[cm_model]
            cm_df = pd.DataFrame(cm_info["matrix"], index=cm_info["labels"], columns=cm_info["labels"])
            fig5 = px.imshow(
                cm_df, text_auto=True, color_continuous_scale="Purples",
                labels=dict(x="Predicted", y="Actual", color="Count"),
            )
            fig5.update_layout(height=500)
            st.plotly_chart(fig5, use_container_width=True)

        with st.expander("Per-class precision / recall / F1 (best model)"):
            per_class = lb[leaderboard["best_model"]]["per_class"]
            st.dataframe(pd.DataFrame(per_class).T, use_container_width=True)

# ============================== TAB 3 =================================
with tab_about:
    st.header("About this project")
    st.markdown(
        """
**Emotion Recognition in Mental Health Support Forum Conversations**

This project has two linked parts, matching the two subjects it's submitted for:

- **ML component**: multiple classical ML models (Logistic Regression, Linear
  SVM, Multinomial Naive Bayes, Random Forest) are trained on the same TF-IDF
  text features and compared on accuracy / precision / recall / macro-F1.
  The best model (by macro-F1) is used by default in the *Analyze a Thread* tab.
- **Emotional Spectrum Evaluation component**: predicted emotions are turned
  into a numeric *valence* trajectory across a thread, plus volatility,
  net shift (early vs. late thread), dominant emotion, and an emotion
  transition matrix — i.e., how the emotional tone of a peer-support
  conversation evolves over time.

### Emotion taxonomy
"""
    )
    st.write(", ".join(EMOTION_LABELS))
    st.markdown(
        """
Categories are collapsed from GoEmotions' 27 fine-grained Reddit-comment
labels into 9 categories that are meaningful for peer-support text (see
`src/emotion_taxonomy.py`).

### Dataset
The bundled demo runs on a small synthetic dataset (`data/generate_synthetic_data.py`)
so everything works with no setup. For real coursework results, build
`data/processed_emotions.csv` from the actual **GoEmotions** dataset
(58k labeled Reddit comments) using `data/download_dataset.py`, then re-run
`models/train_models.py`. See README.md.
"""
    )
    st.warning(DISCLAIMER)
