# 💳 Détection de fraude par carte bancaire (MLP et Autoencodeur)

**Projet Deep Learning — MIT Nabeul, 2025–2026**  
Réalisé par **Raboudi Chaima**  
Encadré par **Dridi Amani**

---

## 🎯 1. Objectif du projet

L'objectif de ce projet est de détecter les transactions bancaires frauduleuses sans bloquer inutilement les transactions légitimes, en comparant deux approches de Deep Learning : l'apprentissage supervisé avec un réseau de neurones MLP et la détection d'anomalies avec un autoencodeur.

Le critère principal d'évaluation est l'**AUC-PR** (Area Under the Precision-Recall Curve), particulièrement adaptée aux données déséquilibrées. En effet, un modèle qui prédit toujours « normal » obtient environ **99,83 % d'accuracy**, sans détecter aucune fraude.

## 📊 2. Données utilisées

Le projet utilise le jeu de données **Credit Card Fraud Detection**, disponible sur Kaggle :

🔗 [Credit Card Fraud Detection — ULB / Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

**Caractéristiques du dataset :**
- Nombre total de transactions : 284 807.
- Transactions normales : 284 315.
- Transactions frauduleuses : 492.
- Taux de fraude : environ 0,17 %.
- Nombre de variables : 30 caractéristiques et une variable cible (`Class`).

Les variables `V1` à `V28` sont anonymisées par Analyse en Composantes Principales (ACP). Les variables `Time` et `Amount` représentent respectivement le temps et le montant des transactions.

**Important :** Le fichier `creditcard.csv` (environ 150 Mo) n'est pas inclus dans ce dépôt en raison de sa taille. Les instructions de téléchargement sont disponibles dans `data/README.md`.

## ⚙️ 3. Méthodologie

Le projet suit les étapes suivantes :

1. Exploration et analyse des données.
2. Prétraitement et normalisation des variables avec `StandardScaler`.
3. Découpage stratifié des données :
   - Entraînement : 64 %.
   - Validation : 16 %.
   - Test : 20 %.
4. Entraînement et comparaison de plusieurs modèles.
5. Sélection du seuil de décision sur le jeu de validation.
6. Évaluation finale sur le jeu de test.

Le `StandardScaler` est ajusté uniquement sur les données d'entraînement afin d'éviter toute fuite de données.

### Modèles étudiés

- **Régression logistique :** modèle de référence (Baseline).
- **MLP avec class_weight :** réseau de neurones avec pondération des classes pour gérer le déséquilibre.
- **MLP avec SMOTE :** réseau de neurones entraîné avec un rééquilibrage des données par suréchantillonnage.
- **Autoencodeur :** modèle non supervisé entraîné uniquement sur les transactions normales afin de détecter les anomalies.
- **XGBoost :** modèle supplémentaire utilisé comme comparaison (Bonus).

### Sélection du seuil

Le seuil de classification est choisi sur le jeu de validation en privilégiant le meilleur rappel avec une précision d'au moins 80 %. Si cette condition n'est pas satisfaite, le meilleur seuil selon le F1-score est retenu.

Le jeu de test est utilisé uniquement pour l'évaluation finale, jamais pour choisir le modèle ou le seuil.

## 📈 4. Résultats et comparaison des modèles

Les résultats suivants sont obtenus sur le jeu de test, avec les seuils sélectionnés sur le jeu de validation.

| Modèle | AUC-PR | Précision | Rappel | Fraudes détectées / 98 | Fausses alertes |
|---|---:|---:|---:|---:|---:|
| Régression logistique | 0,712 | 0,777 | 0,816 | 80 | 23 |
| **MLP (class_weight)** | **0,755** | 0,709 | **0,847** | **83** | 34 |
| MLP (SMOTE) | 0,770 | 0,752 | 0,776 | 76 | 25 |
| Autoencodeur | 0,419 | 0,383 | 0,551 | 54 | 87 |
| XGBoost (Bonus) | 0,714 | 0,762 | 0,816 | 80 | 25 |

### 🏆 Modèle retenu : MLP avec class_weight

Le MLP avec pondération des classes est retenu car il présente la meilleure AUC-PR sur le jeu de validation (**0,745**).

Sur le jeu de test, il permet de :
- Détecter **83 fraudes sur 98**.
- Obtenir un rappel de **84,7 %**.
- Atteindre une précision de **70,9 %**.
- Générer **34 fausses alertes**.

Cela représente environ 0,41 fausse alerte par fraude détectée.

Bien que le MLP avec SMOTE obtienne une AUC-PR de test légèrement supérieure (0,770), le choix final est effectué à partir des performances sur la validation, et non sur le test. Avec seulement 98 fraudes dans le jeu de test, les différences de quelques cas doivent également être interprétées avec prudence.

### Visualisation des performances

![Courbes précision-rappel des cinq modèles](results/courbes_pr_xgboost.png)

*Figure : Comparaison des courbes précision-rappel des cinq modèles étudiés.*

## 🛠️ 5. Technologies utilisées

Les principales technologies et bibliothèques utilisées dans ce projet sont :

- **Python** : langage de programmation.
- **Pandas et NumPy** : manipulation et traitement des données.
- **Scikit-learn** : prétraitement, régression logistique et évaluation.
- **TensorFlow / Keras** : construction et entraînement des réseaux de neurones MLP et de l'autoencodeur.
- **Imbalanced-learn (SMOTE)** : gestion du déséquilibre des classes.
- **XGBoost** : modèle de comparaison supplémentaire.
- **Matplotlib et Seaborn** : visualisation des résultats.
- **Google Colab et Jupyter Notebook** : environnement de développement.

## 🚀 6. Installation et lancement

### Prérequis

- Python 3.10 ou version supérieure.
- pip.
- Jupyter Notebook ou Google Colab.
- Le dataset `creditcard.csv`.

### A. Récupération du projet

Cloner le dépôt GitHub :

```bash
git clone https://github.com/chaima-raboudi/Detection_Fraude_Carte_Bancaire.git
cd Detection_Fraude_Carte_Bancaire
```

### B. Installation des dépendances

```bash
pip install -r requirements.txt
```

### C. Exécution en local

1. Télécharger le fichier `creditcard.csv` depuis Kaggle.
2. Placer le fichier dans le dossier `data/`.
3. Ouvrir le notebook :

```bash
jupyter notebook notebooks/Detection_Fraude_Carte_Bancaire.ipynb
```

4. Dans le notebook, supprimer la cellule `drive.mount(...)` et remplacer le chemin Google Drive par le chemin local :

```python
data_path = "data/creditcard.csv"
```

### D. Exécution sur Google Colab

L'exécution sur Google Colab est la méthode utilisée pendant le développement du projet.

1. Télécharger `creditcard.csv` depuis Kaggle.
2. Placer le fichier dans Google Drive :

```text
MyDrive/Projet_Fraude_Bancaire/creditcard.csv
```

3. Importer le notebook `notebooks/Detection_Fraude_Carte_Bancaire.ipynb` dans Google Colab.
4. Autoriser l'accès à Google Drive.
5. Sélectionner **Exécution → Redémarrer la session et tout exécuter**.

Les graines aléatoires sont fixées à 42 afin de favoriser la reproductibilité des expériences.

## 📁 7. Structure du dépôt

```text
Detection_Fraude_Carte_Bancaire/
│
├── data/
│   └── README.md                 # Instructions de téléchargement du dataset
│
├── notebooks/
│   └── Detection_Fraude_Carte_Bancaire.ipynb
│                                  # Notebook complet du projet
│
├── results/
│   ├── courbes_pr_xgboost.png
│   ├── analyse_erreurs_montants.png
│   └── ...                       # Autres figures et résultats
│
├── docs/
│   └── rapport.pdf               # Rapport du projet
│
├── README.md                     # Présentation du projet
└── requirements.txt              # Dépendances Python
```

## ⚠️ 8. Limites du projet

Malgré les résultats obtenus, certaines limites doivent être prises en considération :

- Les variables principales sont anonymisées, ce qui limite leur interprétation.
- Le dataset couvre seulement deux jours de transactions.
- 1 081 doublons sont conservés, dont 19 transactions frauduleuses.
- Le nombre de fraudes reste faible dans les jeux de validation (79) et de test (98).
- Le modèle XGBoost n'a pas fait l'objet d'une optimisation approfondie.
- Les performances observées sur ce dataset ne garantissent pas les mêmes résultats sur des transactions bancaires réelles.

## 👩‍💻 9. Auteur

**Raboudi Chaima**  
Étudiante en Master Big Data et Data Science  
MIT Nabeul — 2025–2026

Projet réalisé dans le cadre du module **Deep Learning**.

Encadrante : **Dridi Amani**
