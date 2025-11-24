
import io
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from pipeline import analyze_feedback, auto_k

st.set_page_config(page_title="Customer Insights MVP", layout="wide")

st.title("Customer Insights — MVP")
st.caption("Upload a CSV of customer feedback. We'll cluster themes, estimate sentiment, and summarize.")

with st.sidebar:
    st.header("Upload")
    f = st.file_uploader("CSV file", type=["csv"])
    k_override = st.number_input("Number of themes (k)", min_value=6, max_value=14, value=6, step=1, help="0 = auto")
    run_btn = st.button("Analyze")

if run_btn and not f:
    st.warning("Please upload a CSV to analyze.")
    st.stop()

if f:
    df = pd.read_csv(f)
    st.success(f"Loaded {len(df):,} rows")
    st.write("Preview:", df.head())

    if run_btn:
        k = None if k_override == 0 else int(k_override)
        with st.spinner("Analyzing feedback… this typically takes under a minute for ~1k rows."):
            summary, processed = analyze_feedback(df, k=k)

        st.subheader("Top Themes")
        topN = summary.head(10)
        fig = plt.figure(figsize=(10,5))
        plt.bar(topN["theme_name"], topN["volume"])
        plt.xticks(rotation=30, ha="right")
        plt.title("Top Themes by Volume")
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Theme Summary")
        st.dataframe(summary)

        st.subheader("Processed Feedback (sample)")
        st.dataframe(processed.sample(min(300, len(processed)), random_state=7))

        # Downloads
        st.subheader("Downloads")
        @st.cache_data
        def to_csv_bytes(df):
            return df.to_csv(index=False).encode("utf-8")

        st.download_button("Download theme summary (CSV)", data=to_csv_bytes(summary), file_name="insights_summary.csv")
        st.download_button("Download processed feedback (CSV)", data=to_csv_bytes(processed), file_name="insights_processed.csv")
