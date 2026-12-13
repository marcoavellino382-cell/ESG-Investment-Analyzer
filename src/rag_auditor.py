import os
import re
from typing import List, Dict, Optional
from pypdf import PdfReader
from google import genai
from dotenv import load_dotenv

load_dotenv()

class SustainabilityReportAuditor:
    """
    Motore RAG leggero per analizzare i PDF dei Bilanci di Sostenibilità,
    estrarre KPI ESG chiave (emissioni Scope 1-2-3, target Net Zero, parità di genere)
    e rilevare potenziali segnali di greenwashing citando le pagine esatte.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    def extract_pages_from_pdf(self, pdf_file) -> List[Dict]:
        """
        Legge un file PDF (percorso stringa o file caricato da Streamlit)
        e restituisce una lista di dizionari con numero di pagina e testo pulito.
        """
        reader = PdfReader(pdf_file)
        pages_data = []

        for idx, page in enumerate(reader.pages):
            raw_text = page.extract_text() or ""
            # Pulizia base degli spazi multipli e a capo superflui
            clean_text = re.sub(r'\s+', ' ', raw_text).strip()
            if len(clean_text) > 50:  # Ignora pagine quasi vuote o solo copertine
                pages_data.append({
                    "page": idx + 1,
                    "text": clean_text
                })
        return pages_data

    def retrieve_relevant_chunks(self, pages_data: List[Dict], query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieval leggero basato su punteggio di rilevanza per parole chiave ESG.
        Evita dipendenze pesanti (es. ChromaDB/FAISS) rendendo il deploy su Streamlit Cloud istantaneo.
        """
        # Parole chiave di dominio ESG + parole della query utente
        esg_boost_terms = [
            "scope 1", "scope 2", "scope 3", "emission", "emissioni", "co2", "net zero",
            "tassonomia", "taxonomy", "gender", "genere", "donne", "women", "governance",
            "rinnovabili", "renewable", "water", "acqua", "infortuni", "safety", "esrs", "csrd"
        ]
        query_terms = [w.lower() for w in re.findall(r'\w+', query) if len(w) > 3]
        all_terms = set(query_terms + esg_boost_terms)

        scored_pages = []
        for item in pages_data:
            text_lower = item["text"].lower()
            score = sum(text_lower.count(term) for term in query_terms) * 3
            score += sum(1 for term in esg_boost_terms if term in text_lower)
            
            if score > 0:
                scored_pages.append((score, item))

        # Ordina per rilevanza decrescente e prendi i migliori top_k
        scored_pages.sort(key=lambda x: x[0], reverse=True)
        
        # Se nessuna parola chiave fa match, restituisce comunque le prime pagine informative
        if not scored_pages:
            return pages_data[:top_k]

        return [item for _, item in scored_pages[:top_k]]

    def audit_report(self, pdf_file, user_question: str = "") -> Dict:
        """
        Esegue l'audit completo del PDF:
        1. Estrae il testo per pagina
        2. Seleziona i contesti più pertinenti
        3. Genera un'analisi strutturata con Gemini (o fallback estrattivo se manca API Key)
        """
        pages_data = self.extract_pages_from_pdf(pdf_file)
        if not pages_data:
            return {
                "success": False,
                "answer": "Impossibile estrarre testo dal PDF. Assicurati che non sia un documento scansionato come immagine.",
                "sources": []
            }

        default_prompt = (
            "Estrai i principali KPI quantitativi su: 1) Emissioni GHG (Scope 1, 2, 3) e target Net Zero, "
            "2) Diversità di genere e sicurezza sul lavoro, 3) Allineamento alla Tassonomia UE. "
            "Segnala inoltre se le affermazioni sono supportate da numeri verificabili o se appaiono vaghe (rischio greenwashing)."
        )
        effective_query = user_question.strip() if user_question.strip() else default_prompt
        relevant_chunks = self.retrieve_relevant_chunks(pages_data, effective_query, top_k=5)

        # Costruzione del contesto con citazione esplicita delle pagine
        context_blocks = []
        for chunk in relevant_chunks:
            # Limitiamo ogni chunk a 2500 caratteri per restare ampiamente nei limiti di token
            snippet = chunk["text"][:2500]
            context_blocks.append(f"[PAGINA {chunk['page']}]: {snippet}")
        context_str = "\n\n".join(context_blocks)

        # Modalità Fallback (senza API Key)
        if not self.client:
            fallback_msg = (
                "⚠️ **Modalità Estrattiva Locale (Nessuna GEMINI_API_KEY configurata).**\n\n"
                "Ho individuato le pagine più rilevanti del bilancio di sostenibilità in base ai KPI ESG. "
                "Inserisci una API Key gratuita di Google AI Studio nella barra laterale per attivare la sintesi AI e il Greenwashing Check.\n\n"
                "**Estratti principali trovati:**\n"
            )
            for c in relevant_chunks[:3]:
                fallback_msg += f"- **Pagina {c['page']}**: *\"{c['text'][:300]}...\"*\n"

            return {
                "success": True,
                "answer": fallback_msg,
                "sources": [c["page"] for c in relevant_chunks]
            }

        # Chiamata a Gemini 2.5 Flash (veloce, preciso ed economico/gratuito)
        system_prompt = f"""
        Sei un analista ESG senior specializzato nella normativa europea (CSRD/ESRS) e nel rilevamento del greenwashing.
        Analizza esclusivamente gli estratti del Bilancio di Sostenibilità forniti qui sotto per rispondere alla richiesta dell'utente.
        
        Regole obbligatorie:
        1. Cita sempre il numero di pagina tra parentesi quadre, es. [Pagina 12], accanto a ogni dato estratto.
        2. Se un dato non è presente negli estratti, dichiaralo esplicitamente senza inventare numeri.
        3. Usa elenchi puntati chiari e grassetto per i valori numerici chiave.
        4. Concludi con una breve valutazione 'Greenwashing Risk Check' (Basso / Medio / Alto) basata sulla presenza o assenza di target numerici verificabili.

        ESTRATTI DEL DOCUMENTO:
        {context_str}

        RICHIESTA UTENTE:
        {effective_query}
        """

        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=system_prompt
            )
            return {
                "success": True,
                "answer": response.text,
                "sources": [c["page"] for c in relevant_chunks]
            }
        except Exception as e:
            return {
                "success": False,
                "answer": f"Errore durante la chiamata al modello AI: {str(e)}",
                "sources": [c["page"] for c in relevant_chunks]
            }
