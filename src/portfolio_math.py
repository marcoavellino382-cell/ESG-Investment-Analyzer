import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, Tuple, List

class ESGPortfolioOptimizer:
    """
    Calcola le metriche di rischio/rendimento di un portafoglio e risolve
    il problema di ottimizzazione di Markowitz con vincolo minimo di punteggio ESG.
    """

    def __init__(self, prices_df: pd.DataFrame, esg_scores: np.ndarray, risk_free_rate: float = 0.035):
        """
        :param prices_df: DataFrame con i prezzi storici (colonne = ticker ordinati)
        :param esg_scores: Array numpy con i punteggi Weighted_ESG nello stesso ordine delle colonne di prices_df
        :param risk_free_rate: Tasso privo di rischio annualizzato (default 3.5%)
        """
        self.prices = prices_df
        self.tickers = list(prices_df.columns)
        self.num_assets = len(self.tickers)
        self.esg_scores = np.array(esg_scores, dtype=float)
        self.rf = risk_free_rate

        # Calcolo dei rendimenti giornalieri logaritmici e annualizzazione (252 giorni di borsa)
        self.daily_returns = np.log(self.prices / self.prices.shift(1)).dropna()
        self.mean_returns = self.daily_returns.mean() * 252
        self.cov_matrix = self.daily_returns.cov() * 252

    def portfolio_performance(self, weights: np.ndarray) -> Tuple[float, float, float, float]:
        """
        Restituisce: (Rendimento Annuo Atteso, Volatilità Annua, Sharpe Ratio, Punteggio ESG Ponderato)
        """
        weights = np.array(weights)
        port_return = float(np.sum(self.mean_returns * weights))
        port_volatility = float(np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights))))
        sharpe_ratio = (port_return - self.rf) / port_volatility if port_volatility > 0 else 0.0
        port_esg = float(np.dot(weights, self.esg_scores))
        
        return port_return, port_volatility, sharpe_ratio, port_esg

    def optimize_sharpe_with_esg(self, min_esg_target: float = 0.0) -> Dict:
        """
        Trova i pesi ottimali che massimizzano lo Sharpe Ratio rispettando:
        1. Somma dei pesi = 1 (investimento completo, no leva)
        2. Pesi compresi tra 0 e 1 (no short-selling)
        3. Punteggio ESG del portafoglio >= min_esg_target
        """
        # Verifica preliminare: è matematicamente possibile raggiungere il target ESG?
        max_possible_esg = float(np.max(self.esg_scores))
        if min_esg_target > max_possible_esg:
            return {
                "success": False,
                "message": f"Target ESG ({min_esg_target}) irrealizzabile. Il titolo migliore ha score {max_possible_esg:.1f}."
            }

        # Funzione obiettivo: minimizzare lo Sharpe Ratio negativo
        def neg_sharpe(weights):
            _, _, sharpe, _ = self.portfolio_performance(weights)
            return -sharpe

        # Vincoli
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},                     # Somma pesi = 100%
            {"type": "ineq", "fun": lambda w: np.dot(w, self.esg_scores) - min_esg_target}  # ESG >= target
        ]

        # Limiti per ogni singolo asset (0% <= peso <= 100%)
        bounds = tuple((0.0, 1.0) for _ in range(self.num_assets))
        
        # Punto di partenza: portafoglio equiponderato
        init_guess = np.array([1.0 / self.num_assets] * self.num_assets)

        result = minimize(
            neg_sharpe,
            init_guess,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints
        )

        if not result.success:
            return {
                "success": False,
                "message": "Ottimizzazione non converge con i vincoli attuali. Prova ad abbassare il target ESG."
            }

        opt_weights = result.x
        ret, vol, sharpe, esg = self.portfolio_performance(opt_weights)

        return {
            "success": True,
            "weights": dict(zip(self.tickers, np.round(opt_weights * 100, 2))),
            "expected_return": round(ret * 100, 2),
            "volatility": round(vol * 100, 2),
            "sharpe_ratio": round(sharpe, 2),
            "portfolio_esg": round(esg, 2)
        }

    def simulate_monte_carlo(self, num_portfolios: int = 2500) -> pd.DataFrame:
        """
        Genera portafogli casuali per visualizzare la nuvola rischio/rendimento/ESG
        nella dashboard interattiva.
        """
        np.random.seed(42)
        results = np.zeros((4, num_portfolios))

        for i in range(num_portfolios):
            weights = np.random.random(self.num_assets)
            weights /= np.sum(weights)

            ret, vol, sharpe, esg = self.portfolio_performance(weights)
            results[0, i] = ret * 100
            results[1, i] = vol * 100
            results[2, i] = sharpe
            results[3, i] = esg

        return pd.DataFrame({
            "Return (%)": results[0],
            "Volatility (%)": results[1],
            "Sharpe Ratio": results[2],
            "ESG Score": results[3]
        })

