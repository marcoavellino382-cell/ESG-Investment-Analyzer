# 🌱 ESG Investment Analyzer & Portfolio Optimizer

An end-to-end quantitative finance and AI application designed to evaluate corporate sustainability, optimize investment portfolios under ESG constraints, and audit sustainability reports (CSRD/ESRS) for potential greenwashing.

## 🚀 Key Features

1. **Materiality-Adjusted ESG Scoring (SASB-Inspired)**
   - Fetches live financial metrics and sustainability scores via `yfinance` (with a curated fallback dataset for seamless offline/demo resilience).
   - Recalculates ESG scores using **sector-specific materiality weights** (e.g., weighting *Environmental* at 55% for Energy companies vs. *Governance* at 50% for Financial Services) and highlights the **Materiality Delta** against simple arithmetic averages.

2. **Constrained Markowitz Portfolio Optimization**
   - Solves a constrained mean-variance optimization problem (`scipy.optimize` SLSQP) to maximize the **Sharpe Ratio** subject to a user-defined **minimum portfolio ESG score**.
   - Runs a 2,000-portfolio **Monte Carlo simulation** visualized via interactive Plotly charts to map the risk-return-sustainability trade-off.

3. **AI Sustainability Report Auditor (RAG)**
   - Parses corporate Sustainability Reports (PDF) and retrieves the most relevant disclosures on GHG emissions (Scope 1, 2, 3), Net Zero targets, gender diversity, and EU Taxonomy alignment.
   - Uses **Google Gemini (`gemini-2.5-flash`)** to extract verifiable KPIs with **exact page citations** and perform a **Greenwashing Risk Check** (includes a local keyword-extraction fallback when no API key is provided).

## 🏗️ Project Architecture

```text
esg-investment-analyzer/
├── app.py                  # Streamlit interactive dashboard & Plotly visualizations
├── requirements.txt        # Python dependencies
├── src/
│   ├── data_loader.py      # Market prices, fundamentals & ESG score ingestion
│   ├── esg_scorer.py       # Sector materiality weighting & MSCI-style rating engine
│   ├── portfolio_math.py   # Log-returns, covariance matrix & SLSQP ESG optimizer
│   └── rag_auditor.py      # PDF parser, domain retriever & LLM auditing pipeline
```

## 🛠️ Tech Stack
- **Language:** Python 3.11+
- **Quantitative & Data:** `pandas`, `numpy`, `scipy`, `yfinance`
- **AI & NLP:** `google-genai` (Gemini 2.5 Flash), `pypdf`
- **Frontend & Visualization:** `streamlit`, `plotly`


