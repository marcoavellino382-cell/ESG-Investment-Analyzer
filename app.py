import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import MarketDataLoader
from src.esg_scorer import MaterialityESGScorer
from src.portfolio_math import ESGPortfolioOptimizer
from src.rag_auditor import SustainabilityReportAuditor

# Configurazione della pagina
st.set_page_config(
    page_title="ESG Investment Analyzer",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Titolo e descrizione introduttiva
st.title("🌱 ESG Investment Analyzer & Portfolio Optimizer")
st.markdown(
    "Piattaforma quantitativa per l'analisi della sostenibilità aziendale: "
    "**Materiality-Adjusted Scoring (SASB)**, **Ottimizzazione di Markowitz con vincoli ESG** "
    "e **AI Audit su Bilanci di Sostenibilità (RAG)**."
)

# --- SIDEBAR: CONFIGURAZIONE PORTAFOGLIO E API ---
with st.sidebar:
    st.header("⚙️ Configurazione")
    
    default_tickers = "ENEL.MI, ISP.MI, RACE.MI, ENI.MI, AAPL, MSFT"
    tickers_input = st.text_area(
        "Inserisci i Ticker (separati da virgola)",
        value=default_tickers,
        help="Usa il suffisso .MI per azioni italiane (es. ENEL.MI) o ticker US standard (es. AAPL, MSFT)."
    )
    
    years_history = st.slider("Orizzonte Storico (Anni)", min_value=1, max_value=5, value=3)
    risk_free = st.number_input("Tasso Risk-Free (%)", min_value=0.0, max_value=10.0, value=3.5, step=0.1) / 100.0
    
    st.divider()
    st.subheader("🤖 Configurazione AI (Opzionale)")
    gemini_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Inserisci la tua chiave gratuita di Google AI Studio per abilitare l'analisi LLM completa sui PDF."
    )
    st.caption("Se lasci il campo vuoto, l'Auditor funzionerà comunque in modalità estrattiva locale.")

# Elaborazione lista ticker
tickers_list = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

if len(tickers_list) < 2:
    st.warning("⚠️ Inserisci almeno 2 ticker validi nella barra laterale per avviare l'analisi di portafoglio.")
    st.stop()

# Funzione con caching per evitare di riscaricare i dati ad ogni click
@st.cache_data(ttl=3600, show_spinner="Scaricamento dati finanziari ed ESG in corso...")
def load_and_score_data(tickers, years):
    loader = MarketDataLoader()
    scorer = MaterialityESGScorer()
    prices, raw_esg = loader.build_portfolio_dataset(tickers)
    scored_esg = scorer.score_dataframe(raw_esg)
    return prices, scored_esg

prices_df, esg_df = load_and_score_data(tickers_list, years_history)

# Allineamento dei ticker effettivamente scaricati con successo
valid_tickers = [t for t in tickers_list if t in prices_df.columns and not prices_df[t].dropna().empty]
prices_df = prices_df[valid_tickers].dropna()
esg_df = esg_df[esg_df["Ticker"].isin(valid_tickers)].set_index("Ticker").loc[valid_tickers].reset_index()

# --- CREAZIONE DELLE 3 SCHEDE PRINCIPALI ---
tab1, tab2, tab3 = st.tabs([
    "📊 1. ESG Scoring & Materialità",
    "📈 2. Ottimizzatore di Portafoglio (Markowitz)",
    "📄 3. AI Sustainability Report Auditor (RAG)"
])

# ==============================================================================
# TAB 1: ESG SCORING & MATERIALITÀ SETTORIALE
# ==============================================================================
with tab1:
    st.subheader("Valutazione ESG Ponderata per Materialità Settoriale")
    st.info(
        "A differenza dei rating standard, questo motore assegna pesi diversi ai pilastri **E, S, G** "
        "in base al settore di appartenenza (es. peso ambientale del 55% per l'Energia, governance al 50% per i Finanziari)."
    )

    # KPI sintetici in alto
    col1, col2, col3, col4 = st.columns(4)
    best_company = esg_df.loc[esg_df["Weighted_ESG"].idxmax()]
    worst_company = esg_df.loc[esg_df["Weighted_ESG"].idxmin()]
    
    col1.metric("Media ESG Portafoglio", f"{esg_df['Weighted_ESG'].mean():.1f} / 100")
    col2.metric("Best-in-Class", best_company["Ticker"], f"{best_company['Weighted_ESG']:.1f} ({best_company['ESG_Rating'].split()[0]})")
    col3.metric("Peggior Score", worst_company["Ticker"], f"{worst_company['Weighted_ESG']:.1f} ({worst_company['ESG_Rating'].split()[0]})")
    col4.metric("Titoli Analizzati", len(esg_df))

    # Tabella dettagliata
    st.dataframe(
        esg_df[[
            "Ticker", "Company", "Sector", "E_Score", "S_Score", "G_Score",
            "Applied_Weights", "Simple_ESG", "Weighted_ESG", "Materiality_Delta", "ESG_Rating", "Data_Source"
        ]],
        use_container_width=True,
        hide_index=True
    )

    # Grafici comparativi
    c_left, c_right = st.columns(2)

    with c_left:
        melted_esg = esg_df.melt(
            id_vars=["Ticker"],
            value_vars=["E_Score", "S_Score", "G_Score"],
            var_name="Pilastro",
            value_name="Punteggio"
        )
        fig_pillars = px.bar(
            melted_esg,
            x="Ticker",
            y="Punteggio",
            color="Pilastro",
            barmode="group",
            title="Confronto Pilastri Environmental, Social e Governance",
            color_discrete_map={"E_Score": "#2E7D32", "S_Score": "#1565C0", "G_Score": "#F9A825"}
        )
        fig_pillars.update_layout(yaxis_range=[0, 105])
        st.plotly_chart(fig_pillars, use_container_width=True)

    with c_right:
        fig_delta = px.bar(
            esg_df,
            x="Ticker",
            y="Materiality_Delta",
            color="Materiality_Delta",
            color_continuous_scale=["#C62828", "#EEEEEE", "#2E7D32"],
            title="Impatto della Materialità Settoriale (Weighted vs Simple Score)",
            labels={"Materiality_Delta": "Delta Punteggio"}
        )
        fig_delta.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_delta, use_container_width=True)

# ==============================================================================
# TAB 2: PORTFOLIO OPTIMIZER (MARKOWITZ + VINCOLO ESG)
# ==============================================================================
with tab2:
    st.subheader("Ottimizzazione Media-Varianza con Vincolo di Sostenibilità")
    
    optimizer = ESGPortfolioOptimizer(
        prices_df=prices_df,
        esg_scores=esg_df["Weighted_ESG"].values,
        risk_free_rate=risk_free
    )

    min_score_avail = float(esg_df["Weighted_ESG"].min())
    max_score_avail = float(esg_df["Weighted_ESG"].max())
    default_target = round((min_score_avail + max_score_avail) / 2.0, 1)

    target_esg = st.slider(
        "🎯 Imposta il Punteggio ESG Minimo Richiesto per il Portafoglio",
        min_value=round(min_score_avail, 1),
        max_value=round(max_score_avail, 1),
        value=default_target,
        step=0.5
    )

    opt_result = optimizer.optimize_sharpe_with_esg(min_esg_target=target_esg)

    if not opt_result["success"]:
        st.error(opt_result["message"])
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rendimento Annuo Atteso", f"{opt_result['expected_return']}%")
        m2.metric("Volatilità Annua (Rischio)", f"{opt_result['volatility']}%")
        m3.metric("Sharpe Ratio", f"{opt_result['sharpe_ratio']}")
        m4.metric("ESG Score Ottenuto", f"{opt_result['portfolio_esg']} / 100", f"Target: {target_esg}")

        col_chart, col_pie = st.columns([3, 2])

        with col_chart:
            mc_df = optimizer.simulate_monte_carlo(num_portfolios=2000)
            fig_ef = px.scatter(
                mc_df,
                x="Volatility (%)",
                y="Return (%)",
                color="ESG Score",
                color_continuous_scale="Viridis",
                title="Simulazione Monte Carlo & Portafoglio Ottimale ESG",
                opacity=0.65
            )
            fig_ef.add_trace(
                go.Scatter(
                    x=[opt_result["volatility"]],
                    y=[opt_result["expected_return"]],
                    mode="markers+text",
                    marker=dict(color="red", size=16, symbol="star"),
                    name="Ottimo Vincolato ESG",
                    text=["Ottimo ESG"],
                    textposition="top center"
                )
            )
            st.plotly_chart(fig_ef, use_container_width=True)

        with col_pie:
            weights_df = pd.DataFrame({
                "Ticker": list(opt_result["weights"].keys()),
                "Peso (%)": list(opt_result["weights"].values())
            })
            weights_df = weights_df[weights_df["Peso (%)"] >= 0.1]
            
            fig_pie = px.pie(
                weights_df,
                names="Ticker",
                values="Peso (%)",
                title="Allocazione Ottimale del Capitale",
                hole=0.4
            )
            st.plotly_chart(fig_pie, use_container_width=True)

# ==============================================================================
# TAB 3: AI SUSTAINABILITY REPORT AUDITOR (RAG)
# ==============================================================================
with tab3:
    st.subheader("AI Auditor su Bilanci di Sostenibilità (CSRD / ESRS)")
    st.markdown(
        "Carica il PDF del Bilancio di Sostenibilità (o Dichiarazione Non Finanziaria) di un'azienda. "
        "Il sistema estrarrà i KPI verificabili citando **il numero di pagina** e valuterà il rischio di *greenwashing*."
    )

    uploaded_pdf = st.file_uploader("Carica un Bilancio di Sostenibilità (PDF)", type=["pdf"])
    
    custom_question = st.text_input("Domanda specifica (opzionale)", placeholder="Es. Quali sono le emissioni Scope 1 e Scope 2 e quali target Net Zero sono dichiarati?")

    if uploaded_pdf is not None:
        if st.button("🔍 Avvia Audit ESG sul Documento", type="primary"):
            with st.spinner("Analisi del PDF ed estrazione KPI in corso..."):
                auditor = SustainabilityReportAuditor(api_key=gemini_api_key)
                audit_res = auditor.audit_report(uploaded_pdf, user_question=custom_question)

                if audit_res["success"]:
                    st.success(f"Analisi completata! Pagine consultate: {audit_res['sources']}")
                    st.markdown(audit_res["answer"])
                else:
                    st.error(audit_res["answer"])
    else:
        st.info("💡 **Suggerimento per la demo:** Scarica il PDF del Bilancio di Sostenibilità di Enel, Intesa Sanpaolo o Ferrari dai loro siti Investor Relations e caricalo qui sopra.")
