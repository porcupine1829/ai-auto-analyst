# AI Auto-Analyst — E-commerce & Marketing Analytics

A Streamlit portfolio project by **Jinit Patel** — Data Analyst | Python | SQL | Machine Learning & Generative AI, Mumbai.

Upload-and-explore style analytics for e-commerce & marketing data: KPI tracking
(revenue, orders, AOV, conversion, paid-only ROAS, paid CAC, LTV:CAC), Plotly
visuals (weekly revenue trend, category mix, conversion funnel, channel
efficiency, RFM segments, cohort retention), a Statistical Lab with effect
sizes, 95% confidence intervals and Benjamini–Hochberg-corrected q-values, and
insights that are each tied to a number actually computed from the data.

> **Honesty note:** the showcase dataset is **SYNTHETIC demo data** for 2025 —
> seeded (`numpy.random.default_rng(42)`) and generated in code in `app.py`.
> No external CSV is downloaded at runtime. The statistical methods are real;
> the business data is not client or employer data. You can also upload your
> own CSV in the app to profile real data locally.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Deploy free on Streamlit Community Cloud

1. Push this folder to a **GitHub** repository (e.g. `ai-auto-analyst`):
   ```bash
   git init
   git add app.py requirements.txt README.md .streamlit/config.toml
   git commit -m "AI Auto-Analyst — Streamlit version"
   git branch -M main
   git remote add origin https://github.com/<your-username>/ai-auto-analyst.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. Click **New app**.
4. Pick your repository (`<your-username>/ai-auto-analyst`), branch `main`,
   and set **Main file path** to `app.py`.
5. Click **Deploy**. Streamlit Community Cloud installs `requirements.txt`
   automatically and gives you a public `*.streamlit.app` URL you can put on
   your CV and LinkedIn.

No secrets or API keys are needed — the app runs entirely on the synthetic
data it generates, plus any CSV a visitor uploads in their own session.

## What's inside

| Section | What it does |
|---|---|
| Sidebar filters | Period (Full year / H1 / H2 / Q1–Q4) and channel multi-select; every KPI, chart and test recomputes |
| KPI strip | Revenue, orders, AOV, conversion, paid-only ROAS, paid CAC, LTV:CAC |
| Charts | Weekly revenue trend + 4-week moving average, category mix, funnel, RFM segments, cohort retention heatmap |
| Channel efficiency | ROAS vs CAC scatter for **paid** channels only; Email (owned, off-scale ROAS) is shown as a note below the chart, not plotted |
| Statistical Lab | Weekend vs weekday AOV, Email vs Google Ads conversion, repeat vs first-order AOV — Welch's t-test / two-proportion z-test, Cohen's d/h, 95% CIs, BH q-values, computed verdicts |
| Insights | Paid-channel efficiency, Simpson's-paradox check by category, correlation ≠ causation (with a holdout recommendation), Diwali/Q4 seasonality, funnel leak, category concentration |
| CSV profiler | Upload a CSV: shape, dtypes, missing %, and an auto-chart of the first categorical × numeric pair |

## Methods

Welch's t-test (no equal-variance assumption) for mean comparisons,
two-proportion z-test for conversion, effect sizes alongside p-values,
95% confidence intervals, and Benjamini–Hochberg correction across the
Statistical Lab's comparisons. Associations are reported as associations —
never as proof of causation.

---
Built by Jinit Patel · Python, Streamlit, pandas, NumPy, Plotly, SciPy
