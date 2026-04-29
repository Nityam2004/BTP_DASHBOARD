"""Streamlit dashboard for a prescriptive bio-oil upgrading framework.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")


RANDOM_STATE = 42
N_SAMPLES = 200
IITG_LOGO_URL = "https://www.mpscworld.com/wp-content/uploads/2020/05/iit-logo.png"

NUMERIC_FEATURES = [
    "Temperature_C",
    "Pressure_MPa",
    "Initial_Density_g_ml",
    "Initial_HV_MJ_kg",
    "Initial_Viscosity_cSt",
]
FEEDSTOCK_TYPES = ["Pine", "Oak", "Lignin", "Cellulose", "Hemicellulose"]
CATALYST_TYPES = ["NiMo/Al2O3", "CoMo/Al2O3", "Ru/C", "Pt/C", "Pd/C"]
TARGET_COLUMNS = [
    "Final_Density_g_ml",
    "Final_Viscosity_cSt",
    "Final_HV_MJ_kg",
]
TARGET_LABELS = {
    "Final_Density_g_ml": "Final Density",
    "Final_Viscosity_cSt": "Final Kinematic Viscosity",
    "Final_HV_MJ_kg": "Final Heating Value",
}
FEATURE_LABELS = {
    "Temperature_C": "Temperature (deg C)",
    "Pressure_MPa": "Pressure (MPa)",
    "Initial_Density_g_ml": "Initial Density (g/ml)",
    "Initial_HV_MJ_kg": "Initial Heating Value (MJ/kg)",
    "Initial_Viscosity_cSt": "Initial Viscosity (cSt)",
}


@dataclass(frozen=True)
class ModelBundle:
    model: RandomForestRegressor
    raw_data: pd.DataFrame
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.DataFrame
    y_test: pd.DataFrame
    feature_columns: list[str]
    model_scores: dict[str, float]


st.set_page_config(
    page_title="Prescriptive Bio-Oil Upgrading Framework",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --ink: #14213d;
                --muted: #5f6c7b;
                --line: #dbe4ee;
                --panel: #f8fafc;
                --accent: #0f766e;
                --accent-2: #b45309;
            }

            .block-container {
                padding-top: 1.6rem;
                padding-bottom: 1.0rem;
            }

            .app-title {
                padding: 1.1rem 1.25rem;
                border: 1px solid var(--line);
                border-left: 7px solid var(--accent);
                background: linear-gradient(90deg, #ffffff 0%, #f7fbff 100%);
                border-radius: 8px;
                margin-bottom: 1.1rem;
            }

            .app-title h1 {
                color: var(--ink);
                font-size: 2.15rem;
                line-height: 1.15;
                margin: 0;
                letter-spacing: 0;
            }

            .app-title p {
                color: var(--muted);
                font-size: 0.98rem;
                margin: 0.35rem 0 0 0;
            }

            .section-card {
                border: 1px solid var(--line);
                border-radius: 8px;
                background: #ffffff;
                padding: 1.0rem 1.1rem;
                margin: 0.35rem 0 1.0rem 0;
            }

            .logo-placeholder {
                border: 1px dashed #94a3b8;
                border-radius: 8px;
                background: #f8fafc;
                padding: 1.0rem;
                text-align: center;
                color: #334155;
                font-weight: 700;
                margin-bottom: 1.0rem;
            }

            div[data-testid="stMetric"] {
                border: 1px solid var(--line);
                border-radius: 8px;
                background: #ffffff;
                padding: 1.0rem 1.1rem;
                box-shadow: 0 10px 28px rgba(15, 23, 42, 0.055);
            }

            div[data-testid="stMetric"] label {
                color: #334155;
                font-weight: 650;
            }

            div[data-testid="stMetricValue"] {
                color: var(--ink);
                font-size: 1.8rem;
            }

            .footer {
                border-top: 1px solid var(--line);
                color: #64748b;
                font-size: 0.9rem;
                margin-top: 1.5rem;
                padding-top: 0.9rem;
                text-align: center;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    encoded = pd.get_dummies(
        df[NUMERIC_FEATURES + ["Feedstock_Type", "Catalyst_Type"]],
        columns=["Feedstock_Type", "Catalyst_Type"],
        dtype=float,
    )

    expected_columns = (
        NUMERIC_FEATURES
        + [f"Feedstock_Type_{name}" for name in FEEDSTOCK_TYPES]
        + [f"Catalyst_Type_{name}" for name in CATALYST_TYPES]
    )
    return encoded.reindex(columns=expected_columns, fill_value=0.0)


def friendly_feature_names(columns: list[str]) -> list[str]:
    names = []
    for col in columns:
        if col in FEATURE_LABELS:
            names.append(FEATURE_LABELS[col])
        elif col.startswith("Feedstock_Type_"):
            names.append(f"Feedstock: {col.replace('Feedstock_Type_', '')}")
        elif col.startswith("Catalyst_Type_"):
            names.append(f"Catalyst: {col.replace('Catalyst_Type_', '')}")
        else:
            names.append(col)
    return names


@st.cache_data(show_spinner=False)
def generate_synthetic_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    feedstock_effect = {
        "Pine": 0.35,
        "Oak": 0.15,
        "Lignin": 0.75,
        "Cellulose": -0.20,
        "Hemicellulose": -0.35,
    }
    catalyst_activity = {
        "NiMo/Al2O3": 1.00,
        "CoMo/Al2O3": 0.85,
        "Ru/C": 1.22,
        "Pt/C": 1.15,
        "Pd/C": 1.08,
    }

    df = pd.DataFrame(
        {
            "Temperature_C": rng.uniform(300, 450, n_samples),
            "Pressure_MPa": rng.uniform(5, 20, n_samples),
            "Initial_Density_g_ml": rng.uniform(0.95, 1.20, n_samples),
            "Initial_HV_MJ_kg": rng.uniform(15, 25, n_samples),
            "Initial_Viscosity_cSt": rng.uniform(50, 600, n_samples),
            "Feedstock_Type": rng.choice(FEEDSTOCK_TYPES, n_samples),
            "Catalyst_Type": rng.choice(CATALYST_TYPES, n_samples),
        }
    )

    severity = (
        0.018 * (df["Temperature_C"] - 300)
        + 0.105 * (df["Pressure_MPa"] - 5)
        + df["Catalyst_Type"].map(catalyst_activity)
        + df["Feedstock_Type"].map(feedstock_effect)
    )
    severity = np.asarray(severity, dtype=float)

    density = (
        df["Initial_Density_g_ml"].to_numpy()
        - 0.027 * severity
        - 0.0045 * (df["Initial_HV_MJ_kg"] - 20)
        + rng.normal(0, 0.018, n_samples)
    )
    viscosity = (
        df["Initial_Viscosity_cSt"].to_numpy()
        * np.exp(-0.32 * severity)
        + 7.5
        + rng.normal(0, 5.0, n_samples)
    )
    heating_value = (
        df["Initial_HV_MJ_kg"].to_numpy()
        + 1.34 * severity
        + 0.018 * (df["Temperature_C"].to_numpy() - 375)
        + 0.075 * df["Pressure_MPa"].to_numpy()
        + rng.normal(0, 0.55, n_samples)
    )

    df["Final_Density_g_ml"] = np.clip(density, 0.74, 1.08)
    df["Final_Viscosity_cSt"] = np.clip(viscosity, 3.0, 260.0)
    df["Final_HV_MJ_kg"] = np.clip(heating_value, 18.0, 42.0)
    return df


@st.cache_resource(show_spinner="Training MORFR development model...")
def train_model() -> ModelBundle:
    df = generate_synthetic_dataset()
    x = encode_features(df)
    y = df[TARGET_COLUMNS]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE
    )
    model = RandomForestRegressor(
        n_estimators=550,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    test_predictions = model.predict(x_test)
    scores = {
        target: float(r2_score(y_test[target], test_predictions[:, idx]))
        for idx, target in enumerate(TARGET_COLUMNS)
    }

    return ModelBundle(
        model=model,
        raw_data=df,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        feature_columns=list(x.columns),
        model_scores=scores,
    )


def make_input_frame(
    temperature: float,
    pressure: float,
    initial_density: float,
    initial_hv: float,
    initial_viscosity: float,
    feedstock: str,
    catalyst: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Temperature_C": [temperature],
            "Pressure_MPa": [pressure],
            "Initial_Density_g_ml": [initial_density],
            "Initial_HV_MJ_kg": [initial_hv],
            "Initial_Viscosity_cSt": [initial_viscosity],
            "Feedstock_Type": [feedstock],
            "Catalyst_Type": [catalyst],
        }
    )


def predict_with_interval(
    model: RandomForestRegressor, x_row: pd.DataFrame, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tree_predictions = np.asarray([tree.predict(x_row)[0] for tree in model.estimators_])
    prediction = model.predict(x_row)[0]
    lower = np.quantile(tree_predictions, alpha / 2, axis=0)
    upper = np.quantile(tree_predictions, 1 - alpha / 2, axis=0)
    return prediction, lower, upper, tree_predictions


def format_metric_value(index: int, value: float) -> str:
    if index == 0:
        return f"{value:.3f} g/ml"
    if index == 1:
        return f"{value:.1f} cSt"
    return f"{value:.2f} MJ/kg"


def build_sensitivity_chart(
    bundle: ModelBundle,
    pressure: float,
    initial_density: float,
    initial_hv: float,
    initial_viscosity: float,
    feedstock: str,
    catalyst: str,
    current_temperature: float,
    current_prediction: float,
) -> go.Figure:
    temp_grid = np.linspace(300, 450, 80)
    records = [
        {
            "Temperature_C": temp,
            "Pressure_MPa": pressure,
            "Initial_Density_g_ml": initial_density,
            "Initial_HV_MJ_kg": initial_hv,
            "Initial_Viscosity_cSt": initial_viscosity,
            "Feedstock_Type": feedstock,
            "Catalyst_Type": catalyst,
        }
        for temp in temp_grid
    ]
    x_grid = encode_features(pd.DataFrame(records))
    hv_predictions = bundle.model.predict(x_grid)[:, 2]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=temp_grid,
            y=hv_predictions,
            mode="lines",
            line=dict(color="#0f766e", width=3),
            name="Predicted heating value",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_temperature],
            y=[current_prediction],
            mode="markers",
            marker=dict(size=12, color="#b45309", line=dict(width=2, color="white")),
            name="Current point",
        )
    )
    fig.update_layout(
        title="Temperature Sensitivity of Final Heating Value",
        xaxis_title="Temperature (deg C)",
        yaxis_title="Final Heating Value (MJ/kg)",
        height=430,
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_shap_explainer(bundle: ModelBundle, output_index: int) -> shap.TreeExplainer:
    return shap.TreeExplainer(bundle.model)


def get_shap_values_for_output(
    explainer: shap.TreeExplainer, values: np.ndarray | list[np.ndarray], output_index: int
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output layouts across SHAP versions and multi-output models."""
    raw_values = values
    expected_value = explainer.expected_value

    if isinstance(raw_values, list):
        shap_values = np.asarray(raw_values[output_index])
    else:
        shap_values = np.asarray(raw_values)
        if shap_values.ndim == 3:
            if shap_values.shape[-1] == len(TARGET_COLUMNS):
                shap_values = shap_values[:, :, output_index]
            elif shap_values.shape[0] == len(TARGET_COLUMNS):
                shap_values = shap_values[output_index]
            else:
                raise ValueError(f"Unexpected SHAP value shape: {shap_values.shape}")

    if isinstance(expected_value, (list, np.ndarray)):
        base_value = float(np.asarray(expected_value).reshape(-1)[output_index])
    else:
        base_value = float(expected_value)

    return shap_values, base_value


def render_global_shap(bundle: ModelBundle, output_index: int) -> None:
    feature_names = friendly_feature_names(bundle.feature_columns)
    background = bundle.x_train.sample(
        min(160, len(bundle.x_train)), random_state=RANDOM_STATE
    )
    explainer = build_shap_explainer(bundle, output_index)
    raw_values = explainer.shap_values(background)
    shap_values, _ = get_shap_values_for_output(explainer, raw_values, output_index)

    plt.figure(figsize=(10, 5.8))
    shap.summary_plot(
        shap_values,
        background,
        feature_names=feature_names,
        max_display=12,
        show=False,
        plot_size=None,
    )
    plt.title(f"Global SHAP Summary - {TARGET_LABELS[TARGET_COLUMNS[output_index]]}")
    st.pyplot(plt.gcf(), clear_figure=True)


def render_local_waterfall(
    bundle: ModelBundle, x_row: pd.DataFrame, output_index: int
) -> None:
    feature_names = friendly_feature_names(bundle.feature_columns)
    explainer = build_shap_explainer(bundle, output_index)
    raw_values = explainer.shap_values(x_row)
    shap_values, base_value = get_shap_values_for_output(explainer, raw_values, output_index)

    if shap_values.ndim != 2 or shap_values.shape[0] != 1:
        raise ValueError(f"Expected one local SHAP row, received shape {shap_values.shape}")

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=base_value,
        data=x_row.iloc[0].to_numpy(dtype=float),
        feature_names=feature_names,
    )
    plt.figure(figsize=(10, 5.8))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(f"Local Waterfall - {TARGET_LABELS[TARGET_COLUMNS[output_index]]}")
    st.pyplot(plt.gcf(), clear_figure=True)


def optimize_process(
    bundle: ModelBundle,
    target_column: str,
    target_value: float,
    initial_density: float,
    initial_hv: float,
    initial_viscosity: float,
    fixed_feedstock: str | None,
    fixed_catalyst: str | None,
) -> pd.DataFrame:
    temp_grid = np.linspace(300, 450, 31)
    pressure_grid = np.linspace(5, 20, 31)
    feedstocks = [fixed_feedstock] if fixed_feedstock else FEEDSTOCK_TYPES
    catalysts = [fixed_catalyst] if fixed_catalyst else CATALYST_TYPES

    records = []
    for temp, pressure, feedstock, catalyst in itertools.product(
        temp_grid, pressure_grid, feedstocks, catalysts
    ):
        records.append(
            {
                "Temperature_C": temp,
                "Pressure_MPa": pressure,
                "Initial_Density_g_ml": initial_density,
                "Initial_HV_MJ_kg": initial_hv,
                "Initial_Viscosity_cSt": initial_viscosity,
                "Feedstock_Type": feedstock,
                "Catalyst_Type": catalyst,
            }
        )

    candidates = pd.DataFrame(records)
    predictions = bundle.model.predict(encode_features(candidates))
    candidates["Predicted_Density_g_ml"] = predictions[:, 0]
    candidates["Predicted_Viscosity_cSt"] = predictions[:, 1]
    candidates["Predicted_HV_MJ_kg"] = predictions[:, 2]

    prediction_lookup = {
        "Final_Density_g_ml": "Predicted_Density_g_ml",
        "Final_Viscosity_cSt": "Predicted_Viscosity_cSt",
        "Final_HV_MJ_kg": "Predicted_HV_MJ_kg",
    }
    predicted_column = prediction_lookup[target_column]
    candidates["Target_Prediction"] = candidates[predicted_column]
    candidates["Target_Error"] = (candidates["Target_Prediction"] - target_value).abs()
    candidates["Severity_Index"] = (
        (candidates["Temperature_C"] - 300) / 150
        + (candidates["Pressure_MPa"] - 5) / 15
    )

    if target_column == "Final_HV_MJ_kg":
        feasible = candidates[candidates["Target_Prediction"] >= target_value].copy()
    else:
        feasible = candidates[candidates["Target_Prediction"] <= target_value].copy()

    if feasible.empty:
        return candidates.sort_values(["Target_Error", "Severity_Index"]).head(5)

    target_sort_ascending = target_column != "Final_HV_MJ_kg"
    return feasible.sort_values(
        ["Target_Error", "Severity_Index", "Target_Prediction"],
        ascending=[True, True, target_sort_ascending],
    ).head(5)


@st.cache_resource(show_spinner=False)
def build_rag_index(_bundle: ModelBundle) -> tuple[TfidfVectorizer, np.ndarray, list[dict[str, str]]]:
    df = _bundle.raw_data
    density_range = (
        df["Final_Density_g_ml"].min(),
        df["Final_Density_g_ml"].max(),
    )
    viscosity_range = (
        df["Final_Viscosity_cSt"].min(),
        df["Final_Viscosity_cSt"].max(),
    )
    hv_range = (
        df["Final_HV_MJ_kg"].min(),
        df["Final_HV_MJ_kg"].max(),
    )

    documents = [
        {
            "title": "Project overview",
            "text": (
                "The Prescriptive Bio-Oil Upgrading Framework predicts upgraded bio-oil "
                "properties after hydrodeoxygenation using a multi-output Random Forest "
                "Regressor trained on 200 literature-anchored synthetic development rows."
            ),
        },
        {
            "title": "Input variables",
            "text": (
                "Inputs are temperature from 300 to 450 deg C, pressure from 5 to 20 MPa, "
                "initial density from 0.95 to 1.20 g/ml, initial heating value from 15 to "
                "25 MJ/kg, initial viscosity from 50 to 600 cSt, feedstock type, and "
                "catalyst type."
            ),
        },
        {
            "title": "Prediction targets",
            "text": (
                "The model predicts final density in g/ml, final kinematic viscosity in cSt, "
                "and final heating value in MJ/kg as simultaneous multi-output targets."
            ),
        },
        {
            "title": "Uncertainty method",
            "text": (
                "The 90 percent confidence interval is a Quantile Regression Forest proxy. "
                "The app collects predictions from every individual Random Forest tree and "
                "uses the 5th and 95th percentiles as an aleatoric uncertainty interval."
            ),
        },
        {
            "title": "SHAP explainability",
            "text": (
                "SHAP explains how each process and material feature contributes to a selected "
                "output. The local waterfall plot explains one current prediction, while the "
                "global summary plot shows feature importance patterns over the training data."
            ),
        },
        {
            "title": "Optimization method",
            "text": (
                "Inverse modeling performs a grid search over temperature, pressure, feedstock, "
                "and catalyst candidates. It ranks process conditions that reach the target "
                "heating value while preferring lower process severity and lower viscosity."
            ),
        },
        {
            "title": "Synthetic data ranges",
            "text": (
                f"The generated dataset has density values from {density_range[0]:.3f} to "
                f"{density_range[1]:.3f} g/ml, viscosity values from {viscosity_range[0]:.1f} "
                f"to {viscosity_range[1]:.1f} cSt, and heating values from {hv_range[0]:.2f} "
                f"to {hv_range[1]:.2f} MJ/kg."
            ),
        },
        {
            "title": "Model diagnostics",
            "text": (
                f"Hold-out R2 scores are density {_bundle.model_scores['Final_Density_g_ml']:.3f}, "
                f"viscosity {_bundle.model_scores['Final_Viscosity_cSt']:.3f}, and heating value "
                f"{_bundle.model_scores['Final_HV_MJ_kg']:.3f}. These diagnostics are for the "
                "development synthetic model and should be revalidated with experimental data."
            ),
        },
        {
            "title": "Chemical intuition",
            "text": (
                "Higher HDO severity, generally from higher temperature, pressure, and catalyst "
                "activity, tends to reduce oxygenated heavy compounds, reduce viscosity and "
                "density, and increase the final heating value of upgraded bio-oil."
            ),
        },
        {
            "title": "Catalysts and feedstocks",
            "text": (
                "The current development app supports Pine, Oak, Lignin, Cellulose, and "
                "Hemicellulose feedstocks with NiMo/Al2O3, CoMo/Al2O3, Ru/C, Pt/C, and Pd/C "
                "catalysts."
            ),
        },
    ]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([doc["title"] + " " + doc["text"] for doc in documents])
    return vectorizer, matrix, documents


def retrieve_rag_context(
    question: str,
    vectorizer: TfidfVectorizer,
    matrix: np.ndarray,
    documents: list[dict[str, str]],
    top_k: int = 3,
) -> list[dict[str, str | float]]:
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).ravel()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "title": documents[index]["title"],
            "text": documents[index]["text"],
            "score": float(scores[index]),
        }
        for index in top_indices
        if scores[index] > 0
    ]


def answer_with_rag(question: str, retrieved_docs: list[dict[str, str | float]]) -> str:
    if not retrieved_docs:
        return (
            "I could not find a strong match in the dashboard knowledge base. Try asking about "
            "inputs, outputs, uncertainty, SHAP, optimization, catalysts, feedstocks, or model diagnostics."
        )

    joined_context = " ".join(str(doc["text"]) for doc in retrieved_docs)
    return (
        f"Based on the retrieved project context: {joined_context} "
        "For dissertation or publication use, treat this as a dashboard-grounded explanation "
        "and validate final claims against experimental or literature data."
    )


def main() -> None:
    inject_css()
    bundle = train_model()

    st.markdown(
        """
        <div class="app-title">
            <h1>Prescriptive Bio-Oil Upgrading Framework</h1>
            <p>Multi-output Random Forest Regressor for HDO property prediction, uncertainty, explainability, and inverse process design.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.image(IITG_LOGO_URL, caption="Indian Institute of Technology Guwahati")
    st.sidebar.header("Process Parameters")
    temperature = st.sidebar.slider("Temperature (deg C)", 300, 450, 375, 5)
    pressure = st.sidebar.slider("Pressure (MPa)", 5.0, 20.0, 12.5, 0.5)
    initial_density = st.sidebar.number_input(
        "Initial Density (g/ml)", min_value=0.95, max_value=1.20, value=1.08, step=0.01
    )
    initial_hv = st.sidebar.number_input(
        "Initial Heating Value (MJ/kg)", min_value=15.0, max_value=25.0, value=20.0, step=0.25
    )
    initial_viscosity = st.sidebar.number_input(
        "Initial Viscosity (cSt)", min_value=50.0, max_value=600.0, value=325.0, step=5.0
    )
    feedstock = st.sidebar.selectbox("Feedstock Type", FEEDSTOCK_TYPES, index=0)
    catalyst = st.sidebar.selectbox("Catalyst Type", CATALYST_TYPES, index=0)

    input_raw = make_input_frame(
        temperature,
        pressure,
        initial_density,
        initial_hv,
        initial_viscosity,
        feedstock,
        catalyst,
    )
    input_encoded = encode_features(input_raw).reindex(
        columns=bundle.feature_columns, fill_value=0.0
    )
    prediction, ci_lower, ci_upper, tree_predictions = predict_with_interval(
        bundle.model, input_encoded
    )

    density_delta = ((initial_density - prediction[0]) / initial_density) * 100
    viscosity_delta = ((initial_viscosity - prediction[1]) / initial_viscosity) * 100
    hv_delta = ((prediction[2] - initial_hv) / initial_hv) * 100

    tab_prediction, tab_shap, tab_optimization, tab_chat = st.tabs(
        [
            "Real-time Prediction",
            "Explainable AI (SHAP)",
            "Process Optimization",
            "Help Chat",
        ]
    )

    with tab_prediction:
        st.subheader("Predicted Upgraded Bio-Oil Properties")
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Final Density",
            format_metric_value(0, prediction[0]),
            delta=f"{density_delta:.1f}% reduction",
            delta_color="normal",
        )
        col2.metric(
            "Final Kinematic Viscosity",
            format_metric_value(1, prediction[1]),
            delta=f"{viscosity_delta:.1f}% reduction",
            delta_color="normal",
        )
        col3.metric(
            "Final Heating Value",
            format_metric_value(2, prediction[2]),
            delta=f"{hv_delta:.1f}% increase",
            delta_color="normal",
        )

        st.markdown("#### 90% Confidence Interval Proxy")
        ci_df = pd.DataFrame(
            {
                "Output": ["Density (g/ml)", "Viscosity (cSt)", "Heating Value (MJ/kg)"],
                "Prediction": [prediction[0], prediction[1], prediction[2]],
                "Lower 5%": [ci_lower[0], ci_lower[1], ci_lower[2]],
                "Upper 95%": [ci_upper[0], ci_upper[1], ci_upper[2]],
            }
        )
        st.dataframe(
            ci_df.style.format(
                {
                    "Prediction": "{:.3f}",
                    "Lower 5%": "{:.3f}",
                    "Upper 95%": "{:.3f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        left, right = st.columns([2, 1])
        with left:
            fig = build_sensitivity_chart(
                bundle,
                pressure,
                initial_density,
                initial_hv,
                initial_viscosity,
                feedstock,
                catalyst,
                temperature,
                prediction[2],
            )
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Development Model Diagnostics")
            score_df = pd.DataFrame(
                {
                    "Output": [TARGET_LABELS[target] for target in TARGET_COLUMNS],
                    "Hold-out R2": [bundle.model_scores[target] for target in TARGET_COLUMNS],
                }
            )
            st.dataframe(
                score_df.style.format({"Hold-out R2": "{:.3f}"}),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "The confidence interval is a quantile proxy from individual trees in the MORFR ensemble."
            )

    with tab_shap:
        st.subheader("Explainable AI for the Current Prediction")
        output_choice = st.selectbox(
            "Select output for SHAP analysis",
            TARGET_COLUMNS,
            index=2,
            format_func=lambda value: TARGET_LABELS[value],
        )
        output_index = TARGET_COLUMNS.index(output_choice)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Local Waterfall Plot")
            try:
                render_local_waterfall(bundle, input_encoded, output_index)
            except Exception as exc:
                st.error(f"Waterfall plot could not be rendered: {exc}")
                st.info(
                    "Fallback: showing per-feature importances from the trained forest."
                )
                importances = pd.DataFrame(
                    {
                        "Feature": friendly_feature_names(bundle.feature_columns),
                        "Importance": bundle.model.feature_importances_,
                    }
                ).sort_values("Importance", ascending=False)
                st.dataframe(importances.head(12), hide_index=True, use_container_width=True)

        with col_b:
            st.markdown("#### Global Summary Plot")
            try:
                render_global_shap(bundle, output_index)
            except Exception as exc:
                st.error(f"Global SHAP summary could not be rendered: {exc}")
                importances = pd.DataFrame(
                    {
                        "Feature": friendly_feature_names(bundle.feature_columns),
                        "Importance": bundle.model.feature_importances_,
                    }
                ).sort_values("Importance", ascending=True)
                fig = go.Figure(
                    go.Bar(
                        x=importances["Importance"].tail(12),
                        y=importances["Feature"].tail(12),
                        orientation="h",
                        marker_color="#0f766e",
                    )
                )
                fig.update_layout(template="plotly_white", height=430)
                st.plotly_chart(fig, use_container_width=True)

    with tab_optimization:
        st.subheader("Inverse Modeling: Target-Driven HDO Conditions")
        opt_left, opt_right = st.columns([1, 2])
        with opt_left:
            target_property = st.radio(
                "Optimization Target",
                TARGET_COLUMNS,
                index=2,
                horizontal=True,
                format_func=lambda value: {
                    "Final_Density_g_ml": "Density",
                    "Final_Viscosity_cSt": "Viscosity",
                    "Final_HV_MJ_kg": "Heating Value",
                }[value],
            )
            target_settings = {
                "Final_Density_g_ml": {
                    "label": "Target Maximum Density (g/ml)",
                    "min": 0.70,
                    "max": 1.10,
                    "value": 0.88,
                    "step": 0.01,
                    "unit": "g/ml",
                    "goal": "at or below",
                },
                "Final_Viscosity_cSt": {
                    "label": "Target Maximum Viscosity (cSt)",
                    "min": 3.0,
                    "max": 260.0,
                    "value": 45.0,
                    "step": 1.0,
                    "unit": "cSt",
                    "goal": "at or below",
                },
                "Final_HV_MJ_kg": {
                    "label": "Target Minimum Heating Value (MJ/kg)",
                    "min": 20.0,
                    "max": 42.0,
                    "value": 34.0,
                    "step": 0.25,
                    "unit": "MJ/kg",
                    "goal": "at or above",
                },
            }
            setting = target_settings[target_property]
            target_value = st.number_input(
                setting["label"],
                min_value=setting["min"],
                max_value=setting["max"],
                value=setting["value"],
                step=setting["step"],
            )
            constrain_feedstock = st.checkbox("Use selected feedstock", value=True)
            constrain_catalyst = st.checkbox("Use selected catalyst", value=False)
            run_optimization = st.button("Find Optimal Conditions", type="primary")

        with opt_right:
            st.caption(
                f"Grid search spans temperature, pressure, feedstock, and catalyst. "
                f"The current initial oil properties are held fixed, and the selected target is optimized "
                f"{setting['goal']} {target_value:.2f} {setting['unit']}."
            )

            if run_optimization:
                with st.spinner("Searching feasible HDO operating window..."):
                    ranked = optimize_process(
                        bundle,
                        target_property,
                        target_value,
                        initial_density,
                        initial_hv,
                        initial_viscosity,
                        feedstock if constrain_feedstock else None,
                        catalyst if constrain_catalyst else None,
                    )

                best = ranked.iloc[0]
                if target_property == "Final_HV_MJ_kg":
                    achieved = best["Target_Prediction"] >= target_value
                else:
                    achieved = best["Target_Prediction"] <= target_value

                if achieved:
                    st.success("Feasible operating conditions found.")
                else:
                    st.warning(
                        "No feasible point reached the target; showing the closest candidates."
                    )

                m1, m2, m3 = st.columns(3)
                m1.metric("Temperature", f"{best['Temperature_C']:.0f} deg C")
                m2.metric("Pressure", f"{best['Pressure_MPa']:.1f} MPa")
                m3.metric(
                    f"Predicted {TARGET_LABELS[target_property]}",
                    f"{best['Target_Prediction']:.2f} {setting['unit']}",
                )

                display = ranked[
                    [
                        "Temperature_C",
                        "Pressure_MPa",
                        "Feedstock_Type",
                        "Catalyst_Type",
                        "Predicted_Density_g_ml",
                        "Predicted_Viscosity_cSt",
                        "Predicted_HV_MJ_kg",
                        "Target_Error",
                    ]
                ].rename(
                    columns={
                        "Temperature_C": "Temperature (deg C)",
                        "Pressure_MPa": "Pressure (MPa)",
                        "Feedstock_Type": "Feedstock",
                        "Catalyst_Type": "Catalyst",
                        "Predicted_Density_g_ml": "Density (g/ml)",
                        "Predicted_Viscosity_cSt": "Viscosity (cSt)",
                        "Predicted_HV_MJ_kg": "Heating Value (MJ/kg)",
                        "Target_Error": "Target Error",
                    }
                )
                st.dataframe(
                    display.style.format(
                        {
                            "Temperature (deg C)": "{:.0f}",
                            "Pressure (MPa)": "{:.1f}",
                            "Density (g/ml)": "{:.3f}",
                            "Viscosity (cSt)": "{:.1f}",
                            "Heating Value (MJ/kg)": "{:.2f}",
                            "Target Error": "{:.2f}",
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.info("Set a target heating value and run the inverse search.")

    with tab_chat:
        st.subheader("Bio-Oil Framework Help Chat")
        st.caption(
            "Ask questions about the model, inputs, outputs, uncertainty, SHAP, or optimization. "
            "The assistant retrieves from the dashboard's local project knowledge base."
        )

        vectorizer, rag_matrix, rag_documents = build_rag_index(bundle)

        if "rag_messages" not in st.session_state:
            st.session_state.rag_messages = [
                {
                    "role": "assistant",
                    "content": (
                        "Hello. I can answer questions about this bio-oil upgrading dashboard "
                        "using retrieved project context."
                    ),
                    "sources": [],
                }
            ]

        prompt_col, action_col = st.columns([5, 1])
        with prompt_col:
            user_question = st.chat_input("Ask a question about the HDO framework")
        with action_col:
            if st.button("Clear Chat"):
                st.session_state.rag_messages = []
                st.rerun()

        if user_question:
            retrieved = retrieve_rag_context(
                user_question, vectorizer, rag_matrix, rag_documents
            )
            response = answer_with_rag(user_question, retrieved)
            st.session_state.rag_messages.append(
                {"role": "user", "content": user_question, "sources": []}
            )
            st.session_state.rag_messages.append(
                {"role": "assistant", "content": response, "sources": retrieved}
            )

        for message in st.session_state.rag_messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if message.get("sources"):
                    with st.expander("Retrieved context"):
                        for source in message["sources"]:
                            st.markdown(
                                f"**{source['title']}** "
                                f"(similarity {source['score']:.2f})"
                            )
                            st.write(source["text"])

        with st.expander("Example questions"):
            st.markdown(
                """
                - What inputs does the MORFR model use?
                - How is the 90 percent confidence interval calculated?
                - What does the SHAP waterfall plot explain?
                - How does inverse modeling find optimal HDO conditions?
                - Which catalysts and feedstocks are currently supported?
                """
            )

    st.markdown(
        '<div class="footer">IIT Guwahati | BTP 8th Semester | Developed by Nityam.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
