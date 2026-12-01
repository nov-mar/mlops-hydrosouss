"""Interface HydroSouss : affiche et EXPLIQUE les resultats du projet.

Lancement (depuis la racine du projet, avec .venv active) :
    streamlit run interface.py

Elle ne calcule rien d'important : elle lit les fichiers produits par le pipeline
(reports/metrics.json, reports/xai/, models/model.pkl, data/prepare/test.csv, MODEL_CARD.md).
Si un fichier manque, elle dit quelle commande lancer.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import yaml
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parent
st.set_page_config(page_title="HydroSouss", page_icon="💧", layout="wide")


# ---------------------------------------------------------------- utilitaires
def nom_lisible(col):
    """debit_j0 -> 'débit d'aujourd'hui', pluie_j3 -> 'pluie d'il y a 3 jours'..."""
    if col == "mois":
        return "mois de l'année"
    genre, _, j = col.partition("_j")
    mot = "débit" if genre == "debit" else "pluie"
    if j == "0":
        return f"{mot} d'aujourd'hui"
    if j == "1":
        return f"{mot} d'hier"
    if j == "2":
        return f"{mot} d'avant-hier"
    return f"{mot} d'il y a {j} jours"


def lire_json(rel):
    p = RACINE / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


FICHIERS = {
    "reports/metrics.json": "dvc repro",
    "models/model.pkl": "dvc repro",
    "data/prepare/test.csv": "dvc repro",
    "reports/xai/importance.json": "python src/expliquer.py",
}
manquants = [(f, c) for f, c in FICHIERS.items() if not (RACINE / f).exists()]
if manquants:
    st.title("💧 HydroSouss")
    st.error("Certains résultats n'existent pas encore. Lancez les commandes suivantes "
             "dans le dossier du projet, puis rechargez cette page :")
    for c in dict.fromkeys(c for _, c in manquants):          # chaque commande une seule fois
        st.code(c, language="powershell")
        st.caption("Pour produire : " + ", ".join(f for f, cc in manquants if cc == c))
    st.stop()


@st.cache_resource
def charger_modele():
    return joblib.load(RACINE / "models" / "model.pkl")


@st.cache_resource
def charger_explainer():
    import shap
    return shap.TreeExplainer(charger_modele())


@st.cache_data
def charger_test():
    return pd.read_csv(RACINE / "data" / "prepare" / "test.csv",
                       index_col="date", parse_dates=["date"])


@st.cache_data
def predictions_test():
    t = charger_test()
    X, y = t.drop(columns="debit_demain"), t["debit_demain"]
    return pd.DataFrame({"Observé": y,
                         "Prévu par le modèle": charger_modele().predict(X),
                         "Persistance (demain = aujourd'hui)": X["debit_j0"]})


mets = lire_json("reports/metrics.json")
params = yaml.safe_load((RACINE / "params.yaml").read_text(encoding="utf-8"))
seuil = params["validation"]["seuil_r2"]

# ------------------------------------------------------------------ navigation
st.sidebar.title("💧 HydroSouss")
PAGES = ["1. Résumé", "2. Observé et prévu", "3. Pourquoi ces prévisions ?",
         "4. Faire une prévision", "5. Fiche du modèle", "6. Chaîne de déploiement"]
page = st.sidebar.radio("Aller à", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption("Données : Portail Open Data Maroc (data.gov.ma), Agence du Bassin "
                   "Hydraulique de Souss Massa, licence ODbL. Station de Talaint.")


# ------------------------------------------------------------------- 1. résumé
def page_resume():
    st.title("HydroSouss : prévoir le débit de demain à la station de Talaint")
    st.markdown("**Question posée :** connaissant la pluie et le débit d'aujourd'hui, "
                "quel sera le débit moyen de l'oued **demain** ? Le modèle (une forêt "
                "aléatoire) est comparé à une méthode très simple : la **persistance**, "
                "qui répond « demain = aujourd'hui ».")
    r2, r2p, mae, maep = mets["r2"], mets["r2_persistance"], mets["mae"], mets["mae_persistance"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Note du modèle (R²)", f"{r2:.2f}", f"{r2 - r2p:+.2f} par rapport à la persistance")
    c2.metric("Note de la persistance (R²)", f"{r2p:.2f}")
    c3.metric("Erreur moyenne du modèle", f"{mae:.4f} m³/s",
              f"{mae - maep:+.4f} par rapport à la persistance", delta_color="inverse")
    c4.metric("Erreur moyenne de la persistance", f"{maep:.4f} m³/s")

    if r2 >= r2p and mae <= maep:
        st.success("✅ Le modèle fait **mieux** que la persistance sur les deux mesures.")
    elif r2 < r2p and mae > maep:
        st.error("❌ Le modèle fait **moins bien** que la persistance, sur la note et sur "
                 "l'erreur moyenne. Il ne justifie donc pas son utilisation tel quel : "
                 "c'est un modèle de démonstration pour la chaîne de déploiement.")
    else:
        st.warning("⚠️ Résultat mitigé : le modèle bat la persistance sur une mesure "
                   "mais pas sur l'autre.")

    st.subheader("Règle de qualité automatique")
    if r2 >= seuil:
        st.info(f"Seuil de qualité : R² ≥ **{seuil}**. Le modèle l'atteint ({r2:.2f}), "
                "donc il est accepté dans le registre MLflow.")
    else:
        st.info(f"Seuil de qualité : R² ≥ **{seuil}**. Le modèle ne l'atteint pas ({r2:.2f}) : "
                "le workflow s'arrête et le modèle n'est pas enregistré.")

    with st.expander("Que veulent dire ces chiffres ?"):
        st.markdown(
            "- **R² (la note)** : 1 = prévisions parfaites ; 0 = pas mieux que prédire "
            "toujours la moyenne. Il pèse surtout les **grosses crues**, rares mais très "
            "écartées de la moyenne.\n"
            "- **Erreur moyenne (MAE)** : de combien, en m³/s, la prévision se trompe en "
            "moyenne un jour ordinaire. Plus petit = mieux.\n"
            "- **Persistance** : « demain sera comme aujourd'hui ». C'est la barre à "
            "dépasser : un modèle compliqué qui ne la dépasse pas n'apporte rien.\n"
            "- **Jeu de test** : les années les plus récentes, que le modèle n'a jamais "
            "vues pendant son apprentissage.")


# ------------------------------------------------------------ 2. observé / prévu
def page_courbe():
    st.title("Débit observé et débit prévu")
    d = predictions_test()
    fenetre = st.radio("Période affichée",
                       ["Toute la période de test", "Autour de la plus forte crue"],
                       horizontal=True)
    if fenetre.startswith("Autour"):
        centre = d["Observé"].idxmax()
        d_aff = d.loc[centre - pd.Timedelta(days=45): centre + pd.Timedelta(days=45)]
        st.caption(f"Plus forte crue du jeu de test : {centre.date()} "
                   f"({d['Observé'].max():.2f} m³/s).")
    else:
        d_aff = d
    avec_pers = st.checkbox("Ajouter la persistance (demain = aujourd'hui)", value=False)
    cols = ["Observé", "Prévu par le modèle"] + (["Persistance (demain = aujourd'hui)"] if avec_pers else [])
    st.line_chart(d_aff[cols])
    st.caption("Débit moyen journalier en m³/s. Plus les deux courbes sont proches, "
               "meilleure est la prévision. Une ligne droite entre deux points signifie "
               "que les jours entre les deux n'ont pas de mesure.")

    obs, prev = d["Observé"], d["Prévu par le modèle"]
    ecoul = d[obs > 0]                                        # jours ou l'oued coule
    st.subheader("Que fait le modèle les jours d'écoulement et de crue ?")
    st.markdown(f"Sur les **{len(d)} jours** du jeu de test, l'oued ne coule que **{len(ecoul)} jours** "
                f"({len(ecoul) / len(d) * 100:.0f} %). Le reste du temps, le débit est nul. "
                "Avec si peu de jours d'écoulement, la note (R²) dépend de quelques événements seulement : "
                "elle est fragile.")
    if len(ecoul) >= 4:
        crues = ecoul.nlargest(max(3, len(ecoul) // 4), "Observé")      # le quart le plus fort (3 jours minimum)
        ratio = float(crues["Prévu par le modèle"].sum() / crues["Observé"].sum())
        st.markdown(f"Sur les **{len(crues)} jours de plus fort débit** (de {crues['Observé'].min():.2f} à "
                    f"{crues['Observé'].max():.2f} m³/s), le modèle prévoit au total "
                    f"**{ratio * 100:.0f} %** du volume réellement observé.")
        if ratio < 0.8:
            st.warning("Il **sous-estime les crues**. C'est une limite classique d'une forêt aléatoire : "
                       "elle ne prédit jamais de valeurs plus fortes que celles vues pendant "
                       "l'apprentissage, et elle lisse les pics. C'est un point important pour un usage d'alerte.")
    fausses = d[(obs == 0) & (prev > 0.05)]
    if len(fausses):
        j = fausses["Prévu par le modèle"].idxmax()
        st.warning(f"**Fausses alertes :** {len(fausses)} jour(s) où l'oued est à sec mais où le modèle prévoit "
                   f"plus de 0,05 m³/s (maximum : {fausses.loc[j, 'Prévu par le modèle']:.2f} m³/s, le {j.date()}).")
    else:
        st.info("Aucune fausse alerte : le modèle ne prévoit jamais d'écoulement notable les jours secs.")


# ------------------------------------------------------------- 3. explications
def page_explications():
    st.title("Pourquoi le modèle prévoit-il cela ?")
    imp = lire_json("reports/xai/shap_importance.json")
    perm = lire_json("reports/xai/importance.json")
    if imp:
        top = max(imp, key=imp.get)
        st.success(f"La variable qui pèse le plus dans les prévisions est le **{nom_lisible(top)}**.")
        s = pd.Series(imp).sort_values()
        s.index = [nom_lisible(i) for i in s.index]
        st.subheader("Importance moyenne de chaque information (SHAP)")
        st.bar_chart(s)
        st.caption("Plus la barre est longue, plus l'information a influencé les prévisions.")
        if top.startswith("debit_j"):
            st.info("Le modèle s'appuie surtout sur le **débit récent** : c'est ce qui explique "
                    "qu'il ressemble beaucoup à la persistance, et qu'il ait du mal à la dépasser.")
    xai = RACINE / "reports" / "xai"
    if perm:
        with st.expander("Même question, avec une autre méthode (permutation)"):
            p = pd.DataFrame(perm)["permutation"].sort_values()
            p.index = [nom_lisible(i) for i in p.index]
            st.bar_chart(p)
            st.caption("On mélange une colonne au hasard et on mesure de combien la note "
                       "baisse : plus elle baisse, plus la colonne est utile. Deux méthodes "
                       "qui s'accordent donnent plus de confiance.")
    st.subheader("Expliquer une prévision précise")
    t1, t2, t3 = st.tabs(["Un jour de crue", "Un jour sec", "Autre méthode (LIME)"])
    with t1:
        if (xai / "shap_crue.png").exists():
            st.image(str(xai / "shap_crue.png"))
            st.caption("Chaque barre montre ce qui a poussé la prévision vers le haut (rouge) "
                       "ou vers le bas (bleu), à partir d'une valeur de départ moyenne.")
    with t2:
        if (xai / "shap_sec.png").exists():
            st.image(str(xai / "shap_sec.png"))
            st.caption("Un jour sec : le débit est quasi nul et la prévision aussi.")
    with t3:
        html = xai / "lime_crue.html"
        if html.exists():
            if hasattr(st, "iframe"):                       # Streamlit recent
                st.iframe(html, height=420)
            else:                                           # anciennes versions
                components.html(html.read_text(encoding="utf-8"), height=420, scrolling=True)
        st.caption("LIME explique la même prévision autrement. Si les deux méthodes "
                   "désignent les mêmes variables, l'explication est plus fiable.")
    with st.expander("Que veulent dire SHAP, LIME et permutation ?"):
        st.markdown(
            "- **SHAP** : répartit la prévision entre les informations d'entrée, comme on "
            "partage une addition entre convives.\n"
            "- **LIME** : remplace, autour d'un cas, le modèle compliqué par un modèle simple "
            "qu'on sait lire.\n"
            "- **Permutation** : mesure ce qui se passe quand on brouille une information.\n\n"
            "⚠️ Ces méthodes décrivent **comment le modèle raisonne**, pas ce qui "
            "provoque réellement les crues.")


# ------------------------------------------------------------------ 4. prévision
def page_prevision():
    st.title("Faire une prévision")
    st.caption("Entrez la situation d'aujourd'hui. Le modèle est un modèle de démonstration : "
               "ne l'utilisez pas pour une décision réelle.")
    m = charger_modele()
    cols = list(m.feature_names_in_)
    n_p = sum(c.startswith("pluie_j") for c in cols)
    n_d = sum(c.startswith("debit_j") for c in cols)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Pluie (mm)**")
        pluies = [st.slider(nom_lisible(f"pluie_j{i}").capitalize(), 0.0, 150.0, 0.0, 0.5,
                            key=f"p{i}") for i in range(n_p)]
    with g2:
        st.markdown("**Débit (m³/s)**")
        debits = [st.number_input(nom_lisible(f"debit_j{i}").capitalize(), 0.0, 20.0,
                                  0.0, 0.01, key=f"d{i}") for i in range(n_d)]
        mois = st.selectbox("Mois", list(range(1, 13)), index=0)
    ligne = {f"pluie_j{i}": v for i, v in enumerate(pluies)}
    ligne.update({f"debit_j{i}": v for i, v in enumerate(debits)})
    ligne["mois"] = mois
    X = pd.DataFrame([ligne])[cols]
    q = float(m.predict(X)[0])
    a, b = st.columns(2)
    a.metric("Débit prévu pour demain", f"{q:.3f} m³/s")
    b.metric("Persistance (débit d'aujourd'hui)", f"{debits[0]:.3f} m³/s")

    st.subheader("Qu'est-ce qui a influencé cette prévision ?")
    try:
        e = charger_explainer()(X)[0]
        contrib = pd.Series(e.values, index=[nom_lisible(c) for c in cols])
        contrib = contrib.reindex(contrib.abs().sort_values().index).tail(8)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(contrib.index, contrib.values,
                color=["#2e8b57" if v >= 0 else "#c0392b" for v in contrib.values])
        ax.set_xlabel("Effet sur la prévision (m³/s)")
        ax.axvline(0, color="grey", linewidth=0.8)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption(f"Valeur de départ moyenne : {float(np.ravel(e.base_values)[0]):.3f} m³/s. "
                   "Vert = pousse la prévision vers le haut, rouge = vers le bas.")
    except Exception as ex:                                  # explication facultative
        st.info(f"Explication indisponible ({type(ex).__name__}).")


# ------------------------------------------------------------- 5. fiche modèle
def page_fiche():
    st.title("Fiche d'identité du modèle (Model Card)")
    p = RACINE / "MODEL_CARD.md"
    if p.exists():
        st.markdown(p.read_text(encoding="utf-8"))
    else:
        st.warning("MODEL_CARD.md n'existe pas encore. Lancez : python src/generer_card.py")


# ------------------------------------------------------------------ 6. chaîne
def service_actif(url):
    try:
        return requests.get(url, timeout=1).status_code < 500
    except Exception:
        return False


def page_chaine():
    st.title("La chaîne de déploiement")
    st.markdown("Le projet ne s'arrête pas au modèle : il montre comment le **mettre en "
                "service proprement**.")
    st.table(pd.DataFrame([
        ("Git / GitHub", "Historique du code", "Dépôt public"),
        ("DVC", "Historique des données et rejeu des calculs", "`dvc repro` ne relance que ce qui change"),
        ("MLflow", "Suivi des essais et registre des modèles", "Modèle `hydro-rf`, étiquette `production`"),
        ("FLAML (AutoML)", "Recherche automatique d'un modèle", "Comparé à notre forêt"),
        ("SHAP / LIME + Model Card", "Expliquer et documenter", "Pages 3 et 5 de cette interface"),
        ("Prefect", "Lancer tout automatiquement", f"S'arrête si R² < {seuil}"),
        ("GitHub Actions", "Revérifier à chaque envoi de code", "Vert ou rouge"),
        ("FastAPI + Docker + Kubernetes", "Le modèle comme service fiable", "Pods remplacés automatiquement"),
    ], columns=["Outil", "Rôle", "Dans ce projet"]).set_index("Outil"))

    st.subheader("Services en ce moment")
    ml = service_actif("http://127.0.0.1:5000/health")
    pf = service_actif("http://127.0.0.1:4200/api/health")
    c1, c2 = st.columns(2)
    c1.markdown(f"{'🟢' if ml else '⚪'} **MLflow** : "
                f"{'[ouvrir](http://127.0.0.1:5000)' if ml else 'arrêté'}")
    c2.markdown(f"{'🟢' if pf else '⚪'} **Prefect** : "
                f"{'[ouvrir](http://127.0.0.1:4200)' if pf else 'arrêté'}")
    if ml:
        try:
            import mlflow
            from mlflow import MlflowClient
            mlflow.set_tracking_uri("http://127.0.0.1:5000")
            v = MlflowClient().get_model_version_by_alias("hydro-rf", "production")
            st.success(f"Registre MLflow : `hydro-rf` version **{v.version}** en production.")
        except Exception:
            st.info("Registre MLflow : aucun modèle `hydro-rf` en production pour l'instant.")


{PAGES[0]: page_resume, PAGES[1]: page_courbe, PAGES[2]: page_explications,
 PAGES[3]: page_prevision, PAGES[4]: page_fiche, PAGES[5]: page_chaine}[page]()
