"""
Application Streamlit — Analyse et prédiction des souscriptions bancaires (Bank Marketing).

TP universitaire de Licence (Ingénierie de logiciels et de données / IA).
Architecture fonctionnelle structurée avec Pipeline scikit-learn pour éviter
tout data leakage et sauvegarde des modèles entraînés dans st.session_state.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ==============================================================================
# CONSTANTES GLOBALES
# ==============================================================================

DATA_PATH = Path(__file__).parent / "data" / "bank-full.csv"

# Variables retenues : 7 explicatives + 1 cible = 8 variables sur 17 au total.
# Les variables post-appel ou de campagne (duration, contact, day, month,
# campaign, pdays, previous, poutcome, default) sont volontairement exclues.
NUM_COLS = ["age", "balance"]
CAT_COLS = ["job", "marital", "education", "housing", "loan"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "y"

MODEL_NAMES = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
]

# Configuration de la page Streamlit (doit être le premier appel st.*)
st.set_page_config(
    page_title="Bank Marketing - Machine Learning",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# CHARGEMENT DES DONNÉES & PRÉTRAITEMENT
# ==============================================================================


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Charge le dataset CSV avec séparateur point-virgule et mise en cache."""
    return pd.read_csv(path, sep=";")


def get_dataset() -> pd.DataFrame | None:
    """Récupère le dataset actif (uploadé ou local) avec gestion d'erreurs."""
    if "uploaded_df" in st.session_state and st.session_state.uploaded_df is not None:
        return st.session_state.uploaded_df

    if not DATA_PATH.exists():
        st.error(
            f"Fichier introuvable : `{DATA_PATH}`. "
            "Veuillez placer `bank-full.csv` dans le dossier `data/` ou "
            "importer un fichier CSV valide dans l'onglet **Données**."
        )
        return None

    try:
        return load_data(str(DATA_PATH))
    except Exception as exc:
        st.error(f"Erreur lors de la lecture du fichier CSV : {exc}")
        return None


def validate_columns(df: pd.DataFrame) -> bool:
    """Vérifie que les 8 colonnes attendues sont présentes dans le DataFrame."""
    required = set(FEATURES + [TARGET])
    missing = sorted(required - set(df.columns))
    if missing:
        st.error(
            "Le fichier CSV ne contient pas toutes les colonnes requises : "
            + ", ".join(missing)
        )
        return False
    return True


def build_preprocessor() -> ColumnTransformer:
    """Construit le préprocesseur scikit-learn (StandardScaler + OneHotEncoder)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="drop",
    )


def build_model(model_name: str, **params: Any) -> Any:
    """Instancie le classifieur demandé avec ses hyperparamètres et gestion du déséquilibre."""
    if model_name == "Logistic Regression":
        c_val = float(params.get("C", 1.0))
        return LogisticRegression(
            C=c_val,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    if model_name == "Decision Tree":
        max_depth = int(params.get("max_depth", 5))
        return DecisionTreeClassifier(
            max_depth=max_depth,
            class_weight="balanced",
            random_state=42,
        )
    if model_name == "Random Forest":
        n_estimators = int(params.get("n_estimators", 100))
        return RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Modèle inconnu : {model_name}")


def init_session_state() -> None:
    """Initialise les clés de st.session_state nécessaires au partage inter-pages."""
    if "models" not in st.session_state:
        st.session_state.models = {}
    if "metrics" not in st.session_state:
        st.session_state.metrics = {}
    if "confusion_matrices" not in st.session_state:
        st.session_state.confusion_matrices = {}
    if "reports" not in st.session_state:
        st.session_state.reports = {}
    if "uploaded_df" not in st.session_state:
        st.session_state.uploaded_df = None


def prepare_train_test(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare les variables retenues et encode la cible binaire (no=0, yes=1)."""
    X = df[FEATURES].copy()
    y = (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ==============================================================================
# PAGES DE L'APPLICATION
# ==============================================================================


def page_accueil(df: pd.DataFrame | None) -> None:
    """Page 1 : Présentation générale et indicateurs clés du dataset."""
    st.title("Bank Marketing - Machine Learning")
    st.subheader("Machine Learning Dashboard")

    st.markdown(
        """
        Bienvenue dans cette application interactive dédiée à l'analyse des campagnes
        de marketing bancaire et à la **prédiction des souscriptions à un dépôt à terme**.

        À partir du dataset **UCI Bank Marketing**, ce tableau de bord vous permet de :
        - Explorer les caractéristiques socio-démographiques et financières des clients ;
        - Visualiser les tendances clés grâce à des graphiques interactifs **Plotly** ;
        - Entraîner et comparer **3 algorithmes de classification** via un `Pipeline` scikit-learn sans fuite de données (*data leakage*) ;
        - Simuler la probabilité de souscription d'un nouveau client en temps réel.
        """
    )

    st.divider()

    nb_clients = f"{len(df):,}".replace(",", " ") if df is not None else "45 211"
    nb_total_vars = str(df.shape[1]) if df is not None else "17"
    nb_retained_vars = str(len(FEATURES) + 1)  # 7 features + 1 cible = 8

    col1, col2, col3 = st.columns(3)
    col1.metric("Clients", nb_clients)
    col2.metric("Variables totales", nb_total_vars)
    col3.metric("Variables retenues", nb_retained_vars)

    st.info(
        f"**Variables retenues ({len(FEATURES)} explicatives + 1 cible)** : "
        f"`{', '.join(FEATURES)}` → cible `{TARGET}` (`yes` / `no`). "
        "Les variables liées au déroulement de l'appel (`duration`, `contact`, etc.) "
        "sont écartées afin de garantir un modèle réaliste utilisable avant l'appel."
    )


def page_donnees(df: pd.DataFrame | None) -> None:
    """Page 2 : Chargement optionnel, exploration statistique et filtrage."""
    st.title("Exploration des Données")

    uploaded_file = st.file_uploader(
        "Charger un autre fichier CSV (séparateur `;`) — optionnel",
        type=["csv"],
    )
    if uploaded_file is not None:
        try:
            new_df = pd.read_csv(uploaded_file, sep=";")
            if validate_columns(new_df):
                st.session_state.uploaded_df = new_df
                df = new_df
                st.success(
                    f"Fichier `{uploaded_file.name}` chargé avec succès ({len(df)} lignes)."
                )
        except Exception as exc:
            st.error(f"Impossible de lire le fichier importé : {exc}")

    if df is None or not validate_columns(df):
        return

    # Dimensions via st.metric
    col_lignes, col_cols = st.columns(2)
    col_lignes.metric("Nombre de lignes", f"{df.shape[0]:,}".replace(",", " "))
    col_cols.metric("Nombre de colonnes", df.shape[1])

    st.subheader("Aperçu des 10 premières lignes")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistiques descriptives")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.subheader("Valeurs manquantes")
    null_counts = df.isnull().sum().rename("Valeurs manquantes (NaN)")
    unknown_counts = (df == "unknown").sum().rename('Occurrences "unknown"')
    missing_summary = pd.concat([null_counts, unknown_counts], axis=1)
    st.dataframe(missing_summary, use_container_width=True)
    st.info(
        "Note : Ce jeu de données ne contient généralement pas de `NaN` explicites, "
        'car les valeurs manquantes sont encodées sous la modalité `"unknown"` '
        "(notamment dans `job`, `education`, `contact` et `poutcome`)."
    )

    st.subheader("Filtre interactif sur l'âge")
    age_min = int(df["age"].min())
    age_max = int(df["age"].max())
    age_range = st.slider(
        "Sélectionner une tranche d'âge",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
    )
    df_filtered = df[(df["age"] >= age_range[0]) & (df["age"] <= age_range[1])]
    st.caption(
        f"{len(df_filtered):,}".replace(",", " ")
        + f" client(s) âgé(s) de {age_range[0]} à {age_range[1]} ans."
    )
    st.dataframe(df_filtered.head(100), use_container_width=True)

    st.subheader("Répartition de la variable cible (y)")
    yes_count = int((df[TARGET].astype(str).str.strip().str.lower() == "yes").sum())
    yes_pct = (yes_count / len(df)) * 100 if len(df) > 0 else 0.0

    c1, c2 = st.columns(2)
    c1.metric('Souscriptions ("yes")', f"{yes_count:,}".replace(",", " "))
    c2.metric("Taux de souscription", f"{yes_pct:.2f} %")


def page_visualisation(df: pd.DataFrame | None) -> None:
    """Page 3 : 4 visualisations interactives avec Plotly Express."""
    st.title("Visualisations Interactives")

    if df is None or not validate_columns(df):
        return

    df_viz = df[FEATURES + [TARGET]].copy()
    df_viz["y_label"] = df_viz[TARGET].map({"yes": "Oui (yes)", "no": "Non (no)"}).fillna(
        df_viz[TARGET]
    )

    # 1. Donut de distribution des souscriptions
    st.subheader("1. Distribution des souscriptions (Donut)")
    target_counts = df_viz["y_label"].value_counts().reset_index()
    target_counts.columns = ["Souscription", "Nombre"]
    fig_pie = px.pie(
        target_counts,
        names="Souscription",
        values="Nombre",
        hole=0.45,
        title="Répartition globale des souscriptions (y)",
        color="Souscription",
        color_discrete_map={"Non (no)": "#636EFA", "Oui (yes)": "#00CC96"},
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # 2. Histogramme de l'âge par tranches
    st.subheader("2. Distribution de l'âge par tranches")
    bins = [17, 25, 35, 45, 55, 65, 120]
    labels = ["18–25", "26–35", "36–45", "46–55", "56–65", "66+"]
    df_viz["tranche_age"] = pd.cut(df_viz["age"], bins=bins, labels=labels)
    age_grouped = (
        df_viz.groupby(["tranche_age", "y_label"], observed=False)
        .size()
        .reset_index(name="Clients")
    )
    fig_age = px.bar(
        age_grouped,
        x="tranche_age",
        y="Clients",
        color="y_label",
        barmode="group",
        title="Répartition des clients par tranche d'âge et souscription",
        labels={"tranche_age": "Tranche d'âge", "y_label": "Souscription"},
    )
    st.plotly_chart(fig_age, use_container_width=True)

    # 3. Taux de souscription par profession
    st.subheader("3. Taux de souscription par profession")
    df_viz["y_num"] = (
        df_viz[TARGET].astype(str).str.strip().str.lower() == "yes"
    ).astype(int)
    job_rates = (
        df_viz.groupby("job")["y_num"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .reset_index()
    )
    job_rates.columns = ["Profession", "Taux de souscription (%)"]
    fig_job = px.bar(
        job_rates,
        x="Profession",
        y="Taux de souscription (%)",
        title="Taux de souscription moyen par profession (%)",
        color="Taux de souscription (%)",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig_job, use_container_width=True)

    # 4. Boxplot du solde selon la souscription (limité à [-2000, 8000])
    st.subheader("4. Distribution du solde bancaire selon la souscription")
    fig_box = px.box(
        df_viz,
        x="y_label",
        y="balance",
        color="y_label",
        title="Solde annuel moyen selon la souscription (zoom sur [-2000, 8000] €)",
        labels={"y_label": "Souscription", "balance": "Solde bancaire (€)"},
    )
    fig_box.update_layout(yaxis_range=[-2000, 8000])
    st.plotly_chart(fig_box, use_container_width=True)


def page_apprentissage(df: pd.DataFrame | None) -> None:
    """Page 4 : Entraînement des 3 modèles via Pipeline scikit-learn."""
    st.title("Apprentissage des Modèles")

    if df is None or not validate_columns(df):
        return

    model_name = st.selectbox("Choisir un algorithme de classification", MODEL_NAMES)

    # Hyperparamètre spécifique selon l'algorithme sélectionné
    params: dict[str, Any] = {}
    if model_name == "Logistic Regression":
        params["C"] = st.slider(
            "Paramètre de régularisation inverse C",
            min_value=0.01,
            max_value=10.0,
            value=1.0,
            step=0.01,
        )
    elif model_name == "Decision Tree":
        params["max_depth"] = st.slider(
            "Profondeur maximale de l'arbre (max_depth)",
            min_value=1,
            max_value=30,
            value=5,
            step=1,
        )
    elif model_name == "Random Forest":
        params["n_estimators"] = st.slider(
            "Nombre d'arbres (n_estimators)",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
        )

    if st.button("Entraîner le modèle", type="primary"):
        with st.spinner(f"Entraînement du modèle {model_name} en cours..."):
            # Séparation train/test stratifiée avant tout ajustement du préprocesseur
            X_train, X_test, y_train, y_test = prepare_train_test(df)

            # Le Pipeline garantit que StandardScaler et OneHotEncoder ne voient que X_train
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("classifier", build_model(model_name, **params)),
                ]
            )
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            metrics = {
                "Accuracy": float(accuracy_score(y_test, y_pred)),
                "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "F1": float(f1_score(y_test, y_pred, zero_division=0)),
            }

            st.session_state.models[model_name] = pipeline
            st.session_state.metrics[model_name] = metrics
            st.session_state.confusion_matrices[model_name] = confusion_matrix(
                y_test, y_pred
            )
            st.session_state.reports[model_name] = classification_report(
                y_test,
                y_pred,
                target_names=["Non (no)", "Oui (yes)"],
                zero_division=0,
            )

        st.success(f"Modèle **{model_name}** entraîné et sauvegardé avec succès !")

    st.divider()
    st.subheader("Modèles déjà entraînés")
    if not st.session_state.models:
        st.info("Aucun modèle entraîné pour le moment.")
    else:
        for trained_name, m in st.session_state.metrics.items():
            st.write(
                f"✅ **{trained_name}** — "
                f"Accuracy : `{m['Accuracy']:.3f}` | "
                f"Precision : `{m['Precision']:.3f}` | "
                f"Recall : `{m['Recall']:.3f}` | "
                f"F1 : `{m['F1']:.3f}`"
            )


def page_evaluation() -> None:
    """Page 5 : Comparaison des performances, matrice de confusion et rapport détaillé."""
    st.title("Évaluation et Comparaison des Modèles")

    if not st.session_state.models:
        st.warning(
            "Aucun modèle n'a encore été entraîné. Rendez-vous dans l'onglet "
            "**Apprentissage** pour entraîner au moins un modèle."
        )
        return

    # Tableau comparatif
    st.subheader("Tableau comparatif des métriques")
    metrics_df = pd.DataFrame(st.session_state.metrics).T.reset_index()
    metrics_df = metrics_df.rename(columns={"index": "Modèle"})
    st.dataframe(
        metrics_df.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
            }
        ),
        use_container_width=True,
    )

    # Graphique en barres groupées
    st.subheader("Comparaison graphique des modèles")
    metrics_melted = metrics_df.melt(
        id_vars="Modèle",
        value_vars=["Accuracy", "Precision", "Recall", "F1"],
        var_name="Métrique",
        value_name="Score",
    )
    fig_comp = px.bar(
        metrics_melted,
        x="Métrique",
        y="Score",
        color="Modèle",
        barmode="group",
        title="Comparaison des performances sur le jeu de test (20%)",
        range_y=[0, 1],
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # Matrice de confusion & classification_report pour le modèle choisi
    st.subheader("Analyse détaillée d'un modèle")
    selected_model = st.selectbox(
        "Sélectionner un modèle entraîné",
        list(st.session_state.models.keys()),
    )

    col_cm, col_rep = st.columns(2)
    with col_cm:
        cm = st.session_state.confusion_matrices[selected_model]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Non", "Oui"],
            y=["Non", "Oui"],
            labels={"x": "Prédiction", "y": "Réalité", "color": "Effectif"},
            title=f"Matrice de confusion — {selected_model}",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_rep:
        st.markdown(f"**Rapport de classification — {selected_model}**")
        st.code(st.session_state.reports[selected_model], language="text")


def page_prediction(df: pd.DataFrame | None) -> None:
    """Page 6 : Formulaire de prédiction pour un nouveau profil client."""
    st.title("Prédiction de Souscription Client")

    if not st.session_state.models:
        st.warning(
            "Aucun modèle n'est disponible pour la prédiction. "
            "Veuillez d'abord entraîner un modèle dans la page **Apprentissage**."
        )
        return

    if df is None or not validate_columns(df):
        return

    trained_names = list(st.session_state.models.keys())
    selected_model_name = st.selectbox("Modèle utilisé pour la prédiction", trained_names)
    model = st.session_state.models[selected_model_name]

    # Extraction des modalités présentes dans le dataset
    job_options = sorted(df["job"].dropna().astype(str).unique().tolist())
    marital_options = sorted(df["marital"].dropna().astype(str).unique().tolist())
    education_options = sorted(df["education"].dropna().astype(str).unique().tolist())

    with st.form("prediction_form"):
        st.subheader("Caractéristiques du client")
        c1, c2 = st.columns(2)

        with c1:
            age = st.number_input("Âge", min_value=18, max_value=100, value=35, step=1)
            job = st.selectbox("Profession", job_options)
            marital = st.selectbox("Situation matrimoniale", marital_options)
            education = st.selectbox("Niveau d'études", education_options)

        with c2:
            balance = st.number_input(
                "Solde bancaire (€)", min_value=-10000, max_value=200000, value=1500, step=100
            )
            housing = st.selectbox("Crédit immobilier (housing)", ["no", "yes"])
            loan = st.selectbox("Prêt personnel (loan)", ["no", "yes"])

        submitted = st.form_submit_button("Prédire la souscription", type="primary")

    if submitted:
        # DataFrame respectant exactement l'ordre des colonnes FEATURES
        input_df = pd.DataFrame(
            [
                {
                    "age": int(age),
                    "balance": float(balance),
                    "job": job,
                    "marital": marital,
                    "education": education,
                    "housing": housing,
                    "loan": loan,
                }
            ]
        )[FEATURES]

        pred_class = int(model.predict(input_df)[0])
        proba_yes = float(model.predict_proba(input_df)[0][1])

        st.subheader("Résultat de la prédiction")
        if pred_class == 1:
            st.success(
                f"Souscription probable (**Oui / yes**) — Probabilité estimée : **{proba_yes * 100:.1f} %**"
            )
        else:
            st.error(
                f"Souscription peu probable (**Non / no**) — Probabilité de souscription : **{proba_yes * 100:.1f} %**"
            )

        st.progress(min(max(proba_yes, 0.0), 1.0))


# ==============================================================================
# POINT D'ENTRÉE PRINCIPAL
# ==============================================================================


def main() -> None:
    """Configure la navigation latérale et route vers la page sélectionnée."""
    init_session_state()
    df = get_dataset()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Aller à la page :",
        [
            "Accueil",
            "Données",
            "Visualisation",
            "Apprentissage",
            "Évaluation",
            "Prédiction",
        ],
    )

    st.sidebar.divider()
    st.sidebar.caption(
        f"Modèles entraînés en mémoire : {len(st.session_state.models)} / {len(MODEL_NAMES)}"
    )

    if page == "Accueil":
        page_accueil(df)
    elif page == "Données":
        page_donnees(df)
    elif page == "Visualisation":
        page_visualisation(df)
    elif page == "Apprentissage":
        page_apprentissage(df)
    elif page == "Évaluation":
        page_evaluation()
    elif page == "Prédiction":
        page_prediction(df)


if __name__ == "__main__":
    main()
