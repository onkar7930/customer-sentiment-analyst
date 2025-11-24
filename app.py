
import io
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from pipeline import analyze_feedback, auto_k

WEBHOOK_URL = "https://ongupta.app.n8n.cloud/webhook/d0cc914a-1c7d-465c-92eb-a3adf7887bf6"

st.set_page_config(page_title="Customer Insights Agent", layout="centered")

# Header with title
st.title("Customer Insights Agent")
st.caption("Upload a CSV of customer feedback. I'll extract top priority pain points, and send you a summary.")
st.caption("[Ensure the CSV has a column named 'text' containing the text data.]")

st.divider()

# Centered form instead of sidebar
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    report_title = st.text_input("Enter report title")
    to_email = st.text_input("Enter your email to receive results")
    st.subheader("Upload")
    f = st.file_uploader("CSV file", type=["csv"])
    k_override = 5#st.number_input("Number of themes (k)", min_value=3, max_value=14, value=4, step=1, help="0 = auto")
    run_btn = st.button("Analyze", use_container_width=True)

if run_btn and not f:
    st.warning("Please upload a CSV to analyze.")
    st.stop()

if run_btn and not to_email:
    st.warning("Please enter your email to receive results.")
    st.stop()

if run_btn and not report_title:
    report_title = "Customer Insights Report"

if f:
    df = pd.read_csv(f)
    st.success(f"Loaded {len(df):,} rows")
    st.write("Preview:", df.head())

    if run_btn:
        k = None if k_override == 0 else int(k_override)
        with st.spinner("Analyzing feedback… this typically takes under a minute for ~1k rows."):
            summary, processed = analyze_feedback(df, k=k)

        # Show success message about email delivery
        st.success(f"Analysis started! Your report will be sent to **{to_email}** shortly.")
        st.info("Please check your inbox (and spam folder) for the detailed report.")

        # --- Results display commented out ---
        # st.subheader("Top Themes")
        # topN = summary.head(10)
        # fig = plt.figure(figsize=(10,5))
        # plt.bar(topN["theme_name"], topN["volume"])
        # plt.xticks(rotation=30, ha="right")
        # plt.title("Top Themes by Volume")
        # plt.tight_layout()
        # st.pyplot(fig)

        # st.subheader("Theme Summary")
        # st.dataframe(summary)

        # st.subheader("Processed Feedback (sample)")
        # st.dataframe(processed.sample(min(300, len(processed)), random_state=7))

        # # Downloads
        # st.subheader("Downloads")
        # @st.cache_data
        # def to_csv_bytes(df):
        #     return df.to_csv(index=False).encode("utf-8")

        # st.download_button("Download theme summary (CSV)", data=to_csv_bytes(summary), file_name="insights_summary.csv")
        # st.download_button("Download processed feedback (CSV)", data=to_csv_bytes(processed), file_name="insights_processed.csv")
        # --- End of commented results ---

        # Send summary to webhook
        try:
            import requests
            payload = {
                "num_rows": len(summary),
                "summary": str(summary),
                "to_email": to_email,
                "report_title": report_title
            }
            requests.post(WEBHOOK_URL, json=payload, timeout=30)
        except Exception as e:
            st.error(f"Error sending webhook: {e}")
