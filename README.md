# Bank Marketing — Machine Learning Dashboard

Application web interactive développée avec **Streamlit**, **Scikit-Learn** et **Plotly** dans le cadre du TP universitaire de Licence (parcours *Ingénierie de logiciels et de données / Intelligence artificielle*).

L'objectif est d'explorer le jeu de données **UCI Bank Marketing** (`bank-full.csv`) et de prédire si un client souscrira à un dépôt à terme (`y = yes / no`) à partir de **7 variables explicatives** (8 variables retenues au total sur les 17 initiales).

---

## Structure du projet

```text
TP_BankMarketing/
├── app.py                  # Application Streamlit multi-pages (version fonctionnelle)
├── classes.py              # Version orientée objet (Bonus POO : BankDataset, DataVisualizer, BankModel)
├── data/
│   └── bank-full.csv       # Dataset UCI Bank Marketing (séparateur ";")
├── requirements.txt        # Dépendances Python
└── README.md               # Documentation du projet
```

---

## Installation

1. **Cloner ou ouvrir le dossier du projet** :

```bash
cd TP_BankMarketing
```

2. **Créer et activer un environnement virtuel Python (Python 3.10+)** :

```bash
python3 -m venv .venv
source .venv/bin/activate        # Sous Linux / macOS
# .venv\Scripts\activate         # Sous Windows
```

3. **Installer les dépendances** :

```bash
pip install -r requirements.txt
```

---

## Lancement

Assurez-vous que le fichier `data/bank-full.csv` est présent, puis exécutez :

```bash
streamlit run app.py
```

L'application s'ouvrira automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

---

## Fonctionnalités (6 pages)

1. **Accueil** : Présentation du projet, contexte métier et métriques clés (`45 211` clients, `17` variables totales, `8` variables retenues).
2. **Données** : Import optionnel d'un CSV (`sep=";"`), aperçu des 10 premières lignes, dimensions, statistiques descriptives, valeurs manquantes (et modalités `"unknown"`), filtre interactif sur l'âge et répartition de la variable cible `y`.
3. **Visualisation** : 4 graphiques interactifs Plotly Express :
   - Donut de répartition des souscriptions (`hole=0.45`)
   - Histogramme de l'âge par tranches (`18–25`, `26–35`, `36–45`, `46–55`, `56–65`, `66+`)
   - Taux de souscription moyen par profession
   - Boxplot du solde bancaire selon la souscription (plage `[-2000, 8000]`)
4. **Apprentissage** : Entraînement sans *data leakage* via `Pipeline` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) de 3 modèles (`Logistic Regression`, `Decision Tree`, `Random Forest`) avec réglage d'hyperparamètres, gestion du déséquilibre (`class_weight="balanced"`) et sauvegarde dans `st.session_state`.
5. **Évaluation** : Comparaison multi-modèles (Accuracy, Precision, Recall, F1), graphique en barres groupées, matrice de confusion interactive (`px.imshow`) et `classification_report`.
6. **Prédiction** : Formulaire client permettant de prédire la souscription et d'afficher la probabilité associée.

---

## Choix méthodologiques

- **Exclusion des variables de fuite et de contact** (`duration`, `contact`, `day`, `month`, `campaign`, `pdays`, `previous`, `poutcome`, `default`) : notamment `duration`, qui n'est connue qu'après l'appel et créerait une fuite d'information (*data leakage*) en production.
- **Séparation stricte train/test (80% / 20%, stratifiée)** : le prétraitement (`ColumnTransformer`) est encapsulé dans un `Pipeline` scikit-learn afin d'être ajusté uniquement sur `X_train`.

---

## Auteur

Étudiant(e) en Licence — Parcours *Ingénierie de logiciels et de données / Intelligence artificielle* (TP Bank Marketing).
