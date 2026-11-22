import socket
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

VERSION = "1.0"                                      # version du service
HOTE = socket.gethostname()                          # nom du conteneur qui repond
modele = joblib.load("models/model.pkl")             # charge une seule fois, au demarrage
COLONNES = list(modele.feature_names_in_)            # les variables vues a l'entrainement
N_PLUIE = sum(c.startswith("pluie_j") for c in COLONNES)
N_DEBIT = sum(c.startswith("debit_j") for c in COLONNES)

app = FastAPI(title="API de prevision du debit - Talaint (Souss-Massa)")


class Situation(BaseModel):                          # les entrees attendues
    pluie_mm: list[float] = Field(description=f"pluie des {N_PLUIE} derniers jours, du plus recent (aujourd'hui) au plus ancien")
    debit_m3s: list[float] = Field(description=f"debit des {N_DEBIT} derniers jours, du plus recent au plus ancien")
    mois: int = Field(ge=1, le=12)


@app.get("/health")
def health():                                        # le service est-il pret ?
    return {"statut": "ok", "version": VERSION, "hote": HOTE}


@app.post("/predict")
def predict(s: Situation):
    if len(s.pluie_mm) != N_PLUIE or len(s.debit_m3s) != N_DEBIT:
        raise HTTPException(422, f"attendu : {N_PLUIE} valeurs de pluie et {N_DEBIT} valeurs de debit")
    ligne = {f"pluie_j{i}": v for i, v in enumerate(s.pluie_mm)}
    ligne.update({f"debit_j{i}": v for i, v in enumerate(s.debit_m3s)})
    ligne["mois"] = s.mois
    X = pd.DataFrame([ligne])[COLONNES]
    q = float(modele.predict(X)[0])
    return {"debit_prevu_m3s": round(q, 4), "version": VERSION, "hote": HOTE}
