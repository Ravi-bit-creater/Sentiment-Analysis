import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Sentiment Dashboard",
    page_icon="💬",
    layout="wide"
)

# -------- Dark Theme CSS --------
st.markdown("""
<style>
/* Main background */
.stApp { background-color: #0e1117; color: #e6e6e6; }

/* Title */
h1, h2, h3 { color: #e6e6e6; }

/* Text area + inputs */
textarea, input { background: #161b22 !important; color: #e6e6e6 !important; }

/* Buttons */
.stButton>button {
    background: #1f6feb;
    color: white;
    border-radius: 10px;
    border: 0px;
    padding: 0.5rem 1rem;
}
.stButton>button:hover { background: #1158c7; }

/* Sidebar */
section[data-testid="stSidebar"] { background-color: #0b0f14; }

/* Info boxes */
div[data-testid="stAlert"] { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# -------- Load model artifacts --------
vectorizer = joblib.load("tfidf_vectorizer.joblib")
model = joblib.load("logreg_sentiment_model.joblib")

# -------- Sidebar Navigation --------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "✍️ Text Prediction", "📂 Dataset Upload", "📊 Analytics"])

# -------- Header --------
st.title("💬 Sentiment Analysis Dashboard")
st.caption("Real-time sentiment insights for brand/customer feedback")
st.divider()

# -------- Page Routing --------
if page == "🏠 Home":
    st.subheader("Welcome 👋")
    st.write("""
    ✅ Use **Text Prediction** for single comment sentiment  
    ✅ Use **Dataset Upload** for bulk sentiment analysis  
    ✅ Use **Analytics** to view charts & insights
    """)

elif page == "✍️ Text Prediction":
    st.subheader("✍️ Single Text Sentiment Prediction")

    # Session history store
    if "history" not in st.session_state:
        st.session_state.history = []

    def pretty_label(label):
        label = str(label)
        if label.lower().startswith("pos"):
            return f"{label} 😊"
        if label.lower().startswith("neg"):
            return f"{label} 😡"
        if "mixed" in label.lower():
            return f"{label} 😐"
        return label

    text = st.text_area(
        "Enter a comment / review",
        height=130,
        placeholder="Example: fav airline"
    )

    col1, col2 = st.columns([1,1])

    with col1:
        predict_btn = st.button("✅ Predict")
    with col2:
        clear_btn = st.button("🧹 Clear History")

    if clear_btn:
        st.session_state.history = []
        st.success("History cleared!")

    if predict_btn:
        if text.strip() == "":
            st.warning("Please enter some text.")
        else:
            vec = vectorizer.transform([text])
            pred = model.predict(vec)[0]

            # confidence
            conf = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vec)[0]
                conf = float(np.max(proba))

            st.success(f"Predicted Sentiment: **{pretty_label(pred)}**")
            if conf is not None:
                st.info(f"Confidence: **{conf*100:.1f}%**")

            # Save to history
            st.session_state.history.append({
                "text": text,
                "prediction": str(pred),
                "confidence": None if conf is None else round(conf, 3)
            })

    # Show prediction history
    if len(st.session_state.history) > 0:
        st.subheader("📌 Recent Predictions")
        df_hist = pd.DataFrame(st.session_state.history)
        st.dataframe(df_hist, use_container_width=True)



elif page == "📂 Dataset Upload":
    st.subheader("📂 Upload Dataset for Bulk Sentiment Analysis")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        df_up = pd.read_csv(uploaded)

        st.write(f"✅ Total rows in uploaded file: **{len(df_up)}**")
        st.write("📌 Preview (first 10 rows only):")
        st.dataframe(df_up.head(10), use_container_width=True)

        text_col = st.selectbox("Select the column that contains text", df_up.columns)

        run_bulk = st.button("🚀 Run Bulk Prediction")

        if run_bulk:
            # ✅ Use FULL dataset, NOT head(10)
            texts = df_up[text_col].astype(str).fillna("").tolist()

            vecs = vectorizer.transform(texts)
            preds = model.predict(vecs)

            # confidence (optional)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vecs)
                confs = np.max(proba, axis=1)
                df_up["confidence"] = np.round(confs, 3)

            df_up["predicted_sentiment"] = preds

            # ✅ store for analytics
            st.session_state["bulk_df"] = df_up

            st.success(f"✅ Bulk prediction completed for **{len(df_up)} rows**!")

            st.write("📌 Results preview:")
            st.dataframe(df_up.head(15), use_container_width=True)

            # chart
            st.subheader("📊 Sentiment Distribution")
            counts = df_up["predicted_sentiment"].value_counts()
            st.bar_chart(counts)

            # download
            csv_out = df_up.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Results CSV",
                data=csv_out,
                file_name="bulk_sentiment_results.csv",
                mime="text/csv"
            )

elif page == "📊 Analytics":
    st.subheader("📊 Sentiment Analytics Dashboard")

    if "bulk_df" not in st.session_state:
        st.warning("⚠️ No bulk results found. Go to **Dataset Upload** and run Bulk Prediction first.")
    else:
        df_res = st.session_state["bulk_df"].copy()

        st.write("✅ This dashboard is generated from your uploaded dataset predictions.")

        # --- Filter ---
        sentiments = ["All"] + sorted(df_res["predicted_sentiment"].astype(str).unique().tolist())
        chosen = st.selectbox("Filter by sentiment", sentiments)

        if chosen != "All":
            df_view = df_res[df_res["predicted_sentiment"].astype(str) == chosen]
        else:
            df_view = df_res

        # --- KPIs ---
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", len(df_res))
        c2.metric("Filtered Records", len(df_view))
        top_sent = df_res["predicted_sentiment"].value_counts().idxmax()
        c3.metric("Top Sentiment", str(top_sent))

        st.divider()

        # --- Charts ---
        st.subheader("📊 Sentiment Distribution")
        counts = df_res["predicted_sentiment"].value_counts()
        st.bar_chart(counts)

        # Pie chart (matplotlib)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.pie(counts.values, labels=counts.index.astype(str), autopct="%1.1f%%")
        ax.set_title("Sentiment Share")
        st.pyplot(fig)

        st.divider()

        # --- Table preview ---
        st.subheader("📌 Data Preview")
        st.dataframe(df_view.head(30), use_container_width=True)

        # --- Simple Top Words ---
        st.subheader("🔎 Top Keywords (Simple)")
        text_col_guess = None
        # find original text column (best guess)
        for col in df_res.columns:
            if col.lower() in ["text", "comment", "review", "sentence"]:
                text_col_guess = col
                break

        text_col = st.selectbox(
            "Select text column for keywords",
            options=df_res.columns,
            index=df_res.columns.get_loc(text_col_guess) if text_col_guess in df_res.columns else 0
        )

        all_text = " ".join(df_view[text_col].astype(str).tolist()).lower()
        for ch in [",", ".", "!", "?", ":", ";", "(", ")", "[", "]", "{", "}", "'", '"', "#", "@"]:
            all_text = all_text.replace(ch, " ")

        words = [w for w in all_text.split() if len(w) > 2]
        top_words = pd.Series(words).value_counts().head(15)

        st.write("Top 15 words:")
        st.dataframe(top_words.reset_index().rename(columns={"index": "word", 0: "count"}), use_container_width=True)

        st.divider()

        # --- Download filtered ---
        csv_out = df_view.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Results CSV",
            data=csv_out,
            file_name="filtered_sentiment_results.csv",
            mime="text/csv"
        )