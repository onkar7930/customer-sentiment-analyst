# Customer Insights — Streamlit MVP

This is a minimal, **runnable MVP** that clusters customer feedback into themes and estimates sentiment.

## Quickstart

```bash
# 1) Create a virtual env (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Run the app
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501), upload your CSV (e.g., the one you generated earlier),
and click **Analyze**.

## CSV Requirements
- Required column: `text` (string). Everything else is optional.
- Larger datasets (1k–5k rows) work fine on a laptop.

## Notes
- The analysis uses TF-IDF + KMeans + a simple lexicon sentiment. You can later swap in embeddings/HDBSCAN and a stronger sentiment model.
- Use the **k** control (sidebar) to change the number of themes (6–14). 0 = auto.
