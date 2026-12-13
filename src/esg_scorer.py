import pandas as pd
import numpy as np
from typing import Dict, Tuple

class MaterialityESGScorer:
    """
    Calcola il punteggio ESG ponderato in base alla materialità settoriale (ispirato a SASB)
    e assegna un rating qualitativo (AAA - CCC) più lo scostamento rispetto alla media semplice.
    """

    def __init__(self):
        # Pesi (E, S, G) per settore. La somma di ogni tupla deve essere 1.0
        self.sector_weights: Dict[str, Tuple[float, float, float]] = {
            "Energy":                 (0.55, 0.25, 0.20),
            "Utilities":              (0.50, 0.25, 0.25),
            "Basic Materials":        (0.50, 0.30, 0.20),
            "Industrials":            (0.40, 0.35, 0.25),
            "Consumer Cyclical":      (0.35, 0.40, 0.25),
            "Consumer Defensive":     (0.35, 0.40, 0.25),
            "Healthcare":             (0.20, 0.50, 0.30),
            "Technology":             (0.25, 0.40, 0.35),
            "Communication Services": (0.20, 0.45, 0.35),
            "Financial Services":     (0.15, 0.35, 0.50),
            "Real Estate":            (0.45, 0.25, 0.30),
        }
        # Pesi standard se il settore non è mappato
        self.default_weights: Tuple[float, float, float] = (0.33, 0.33, 0.34)

    def get_weights_for_sector(self, sector: str) -> Tuple[float, float, float]:
        """Restituisce i pesi (w_E, w_S, w_G) per il settore indicato."""
        return self.sector_weights.get(sector, self.default_weights)

    @staticmethod
    def assign_esg_rating(score: float) -> str:
        """Converte un punteggio numerico (0-100) in una classe di rating stile MSCI."""
        if score >= 85:
            return "AAA (Leader)"
        elif score >= 75:
            return "AA (Leader)"
        elif score >= 65:
            return "A (Average)"
        elif score >= 55:
            return "BBB (Average)"
        elif score >= 45:
            return "BB (Average)"
        elif score >= 30:
            return "B (Laggard)"
        else:
            return "CCC (Laggard)"

    def score_dataframe(self, esg_df: pd.DataFrame) -> pd.DataFrame:
        """
        Arricchisce il DataFrame con:
        - Pesi applicati (w_E, w_S, w_G)
        - Simple_ESG_Score (media aritmetica)
        - Weighted_ESG_Score (media pesata per materialità)
        - Materiality_Delta (differenza tra score pesato e semplice)
        - ESG_Rating (classe letterale)
        """
        df = esg_df.copy()

        weighted_scores = []
        simple_scores = []
        weights_applied = []
        ratings = []

        for _, row in df.iterrows():
            e = float(row["E_Score"])
            s = float(row["S_Score"])
            g = float(row["G_Score"])
            sector = str(row["Sector"])

            w_e, w_s, w_g = self.get_weights_for_sector(sector)

            simple = round((e + s + g) / 3.0, 2)
            weighted = round((e * w_e) + (s * w_s) + (g * w_g), 2)

            simple_scores.append(simple)
            weighted_scores.append(weighted)
            weights_applied.append(f"E:{int(w_e*100)}% S:{int(w_s*100)}% G:{int(w_g*100)}%")
            ratings.append(self.assign_esg_rating(weighted))

        df["Applied_Weights"] = weights_applied
        df["Simple_ESG"] = simple_scores
        df["Weighted_ESG"] = weighted_scores
        df["Materiality_Delta"] = (df["Weighted_ESG"] - df["Simple_ESG"]).round(2)
        df["ESG_Rating"] = ratings

        return df
