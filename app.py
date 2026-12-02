"""Démo Gradio : score de fraude d'un lot de transactions (MLP avec pondération des classes).

Fichiers nécessaires dans le dossier demo/ (créés par le notebook) :
  mlp_fraude.keras, scaler.joblib, config.json
Lancer :  python app.py   puis ouvrir http://127.0.0.1:7860
"""
import json
import joblib
import pandas as pd
import gradio as gr
from tensorflow import keras

# --- Chargement du modèle, du scaler et du seuil (choisi sur la validation) ---
model = keras.models.load_model("demo/mlp_fraude.keras")
scaler = joblib.load("demo/scaler.joblib")
cfg = json.load(open("demo/config.json"))
FEATURES = cfg["features"]            # ordre des 30 variables utilisé à l'entraînement
SEUIL_DEFAUT = float(cfg["threshold"])


def calculer_scores(df):
    """Normalise Time et Amount comme à l'entraînement, puis renvoie la probabilité de fraude."""
    X = df[FEATURES].copy()
    # Même ordre de colonnes que lors du fit du scaler dans le notebook : ["Amount", "Time"]
    X[["Amount", "Time"]] = scaler.transform(X[["Amount", "Time"]])
    return model.predict(X.values.astype("float32"), verbose=0).ravel()


def analyser(fichier, seuil):
    if fichier is None:
        raise gr.Error("Importez d'abord un fichier CSV.")
    chemin = fichier if isinstance(fichier, str) else fichier.name
    df = pd.read_csv(chemin)

    manquantes = [c for c in FEATURES if c not in df.columns]
    if manquantes:
        raise gr.Error(f"Colonnes manquantes : {manquantes[:5]}...")

    df["score_fraude"] = calculer_scores(df).astype(float).round(4)   # évite les décimales parasites (float32)
    df["alerte"] = df["score_fraude"] >= seuil

    resume = f"**{len(df)} transactions analysées — {int(df['alerte'].sum())} alertes** (seuil = {seuil:.3f})"
    if "Class" in df.columns:    # si le fichier contient les vraies étiquettes, on compare
        vraies = int(df["Class"].sum())
        detectees = int((df["alerte"] & (df["Class"] == 1)).sum())
        fausses = int((df["alerte"] & (df["Class"] == 0)).sum())
        resume += (f"\n\nFraudes réelles : {vraies} · détectées : {detectees} · "
                   f"ratées : {vraies - detectees} · fausses alertes : {fausses}")

    colonnes = ["score_fraude", "alerte", "Amount", "Time"] + (["Class"] if "Class" in df.columns else [])
    tableau = df.sort_values("score_fraude", ascending=False)[colonnes].head(50)
    return resume, tableau


with gr.Blocks(title="Détection de fraude par carte bancaire") as demo:
    gr.Markdown("# Détection de fraude par carte bancaire\n"
                "Importez un CSV de transactions (colonnes `Time`, `V1`…`V28`, `Amount`, "
                "et éventuellement `Class`). Le modèle est un MLP avec pondération des classes.")
    fichier = gr.File(label="Fichier CSV", file_types=[".csv"])
    seuil = gr.Slider(0.0, 1.0, value=SEUIL_DEFAUT, step=0.001,
                      label="Seuil de décision (plus bas = plus d'alertes)")
    bouton = gr.Button("Analyser")
    resume = gr.Markdown()
    tableau = gr.Dataframe(label="50 transactions les plus suspectes")
    bouton.click(analyser, inputs=[fichier, seuil], outputs=[resume, tableau])

if __name__ == "__main__":
    demo.launch()
