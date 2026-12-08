"""
Version orientée objet (Bonus POO) pour le TP Bank Marketing.

Fournit trois classes encapsulées avec attributs privés :
- BankDataset : chargement, description et préparation train/test
- DataVisualizer : génération des 4 graphiques Plotly Express
- BankModel : entraînement via Pipeline scikit-learn, prédiction et évaluation
"""

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUM_COLS = ["age", "balance"]
CAT_COLS = ["job", "marital", "education", "housing", "loan"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "y"


class BankDataset:
    """Encapsule le chargement, l'exploration et le découpage du dataset Bank Marketing."""

    def __init__(self, path: str | Path) -> None:
        """Initialise le chemin du fichier CSV et le DataFrame privé."""
        self._path = Path(path)
        self._df: pd.DataFrame | None = None

    @property
    def df(self) -> pd.DataFrame | None:
        """Retourne une copie du DataFrame chargé si disponible."""
        return self._df.copy() if self._df is not None else None

    def load(self) -> pd.DataFrame:
        """Charge le fichier CSV (séparateur ';') et vérifie les colonnes requises."""
        if not self._path.exists():
            raise FileNotFoundError(f"Dataset introuvable : {self._path}")

        self._df = pd.read_csv(self._path, sep=";")
        missing = sorted(set(FEATURES + [TARGET]) - set(self._df.columns))
        if missing:
            raise ValueError(f"Colonnes manquantes dans le CSV : {', '.join(missing)}")
        return self._df

    def describe(self) -> pd.DataFrame:
        """Retourne les statistiques descriptives complètes du dataset."""
        if self._df is None:
            self.load()
        assert self._df is not None
        return self._df.describe(include="all").T

    def prepare(
        self, test_size: float = 0.2, random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Sépare les 7 variables retenues et la cible binaire (0/1) de façon stratifiée."""
        if self._df is None:
            self.load()
        assert self._df is not None

        X = self._df[FEATURES].copy()
        y = (
            self._df[TARGET].astype(str).str.strip().str.lower() == "yes"
        ).astype(int)
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )


class DataVisualizer:
    """Génère les 4 visualisations interactives Plotly à partir d'un DataFrame."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Stocke une copie encapsulée des données prêtes pour la visualisation."""
        self._df = df[FEATURES + [TARGET]].copy()
        self._df["y_label"] = self._df[TARGET].map(
            {"yes": "Oui (yes)", "no": "Non (no)"}
        ).fillna(self._df[TARGET])

    def pie(self) -> go.Figure:
        """Retourne un graphique Donut (hole=0.45) de la distribution des souscriptions."""
        counts = self._df["y_label"].value_counts().reset_index()
        counts.columns = ["Souscription", "Nombre"]
        return px.pie(
            counts,
            names="Souscription",
            values="Nombre",
            hole=0.45,
            title="Distribution des souscriptions (y)",
        )

    def histogram(self) -> go.Figure:
        """Retourne un diagramme en barres de l'âge découpé en 6 tranches."""
        bins = [17, 25, 35, 45, 55, 65, 120]
        labels = ["18–25", "26–35", "36–45", "46–55", "56–65", "66+"]
        df_tmp = self._df.copy()
        df_tmp["tranche_age"] = pd.cut(df_tmp["age"], bins=bins, labels=labels)
        grouped = (
            df_tmp.groupby(["tranche_age", "y_label"], observed=False)
            .size()
            .reset_index(name="Clients")
        )
        return px.bar(
            grouped,
            x="tranche_age",
            y="Clients",
            color="y_label",
            barmode="group",
            title="Distribution de l'âge par tranches",
        )

    def bar(self) -> go.Figure:
        """Retourne le taux de souscription moyen par profession."""
        df_tmp = self._df.copy()
        df_tmp["y_num"] = (
            df_tmp[TARGET].astype(str).str.strip().str.lower() == "yes"
        ).astype(int)
        rates = (
            df_tmp.groupby("job")["y_num"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index()
        )
        rates.columns = ["Profession", "Taux de souscription (%)"]
        return px.bar(
            rates,
            x="Profession",
            y="Taux de souscription (%)",
            title="Taux de souscription par profession",
        )

    def boxplot(self) -> go.Figure:
        """Retourne un boxplot du solde selon la souscription (plage [-2000, 8000])."""
        fig = px.box(
            self._df,
            x="y_label",
            y="balance",
            color="y_label",
            title="Solde bancaire selon la souscription",
        )
        fig.update_layout(yaxis_range=[-2000, 8000])
        return fig


class BankModel:
    """Encapsule un Pipeline scikit-learn (prétraitement + classifieur)."""

    def __init__(self, model_name: str, **params: Any) -> None:
        """Configure le nom du modèle, ses hyperparamètres et construit le Pipeline."""
        self._model_name = model_name
        self._params = params
        self._is_trained = False
        self._model = self._build_pipeline()

    @property
    def model(self) -> Pipeline:
        """Expose le Pipeline scikit-learn encapsulé."""
        return self._model

    def _build_classifier(self) -> Any:
        """Instancie le classifieur correspondant avec class_weight='balanced'."""
        if self._model_name == "Logistic Regression":
            return LogisticRegression(
                C=float(self._params.get("C", 1.0)),
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )
        if self._model_name == "Decision Tree":
            return DecisionTreeClassifier(
                max_depth=int(self._params.get("max_depth", 5)),
                class_weight="balanced",
                random_state=42,
            )
        if self._model_name == "Random Forest":
            return RandomForestClassifier(
                n_estimators=int(self._params.get("n_estimators", 100)),
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
        raise ValueError(f"Modèle non supporté : {self._model_name}")

    def _build_pipeline(self) -> Pipeline:
        """Assemble le ColumnTransformer (sans data leakage) et le classifieur."""
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUM_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ],
            remainder="drop",
        )
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", self._build_classifier()),
            ]
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BankModel":
        """Entraîne le Pipeline uniquement sur les données d'apprentissage."""
        self._model.fit(X_train, y_train)
        self._is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> Any:
        """Retourne les prédictions de classe (0/1) après vérification d'entraînement."""
        if not self._is_trained:
            raise RuntimeError("Le modèle doit être entraîné avant d'appeler predict().")
        return self._model.predict(X)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
        """Calcule et retourne le dictionnaire des métriques sur le jeu de test."""
        y_pred = self.predict(X_test)
        return {
            "Accuracy": float(accuracy_score(y_test, y_pred)),
            "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "F1": float(f1_score(y_test, y_pred, zero_division=0)),
        }
