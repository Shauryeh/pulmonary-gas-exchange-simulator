from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


# ============================================================
# Pulmonary Gas Exchange Model
# ------------------------------------------------------------
# The structure of the project includes:
#   1) an introduction to alveolar ventilation and gas exchange
#   2) literature-based physiological constants
#   3) one disease-specific model graph for each pulmonary disease
#   4) model-generated data tables for emphysema, pneumonia, asthma, and bronchitis
#   5) equations and interpretation for each disease graph
#
# Important note:
# This is a physiologically grounded model intended for educational and research exploration of pulmonary gas exchange principles and not for patient use (yet)
#
# The disease graphs use fixed, model-generated severity sweeps.
# ============================================================


# ------------------------------------------------------------
# Data containers kept from the original model structure
# ------------------------------------------------------------

@dataclass
class PhysiologicParameters:
    # Atmospheric / inspired gas
    fio2: float = 0.2095
    barometric_pressure_mmHg: float = 760.0
    water_vapor_pressure_mmHg: float = 47.0
    respiratory_exchange_ratio: float = 0.8

    # Ventilation
    respiratory_rate_bpm: float = 12.0
    tidal_volume_ml: float = 500.0
    dead_space_ml: float = 150.0

    # Blood and capillary
    hemoglobin_g_dl: float = 15.0
    mixed_venous_po2_mmHg: float = 40.0
    mixed_venous_pco2_mmHg: float = 46.0
    capillary_transit_time_s: float = 0.75

    # Geometry / transport
    alveolar_surface_area_m2: float = 70.0
    membrane_thickness_um: float = 0.5

    # Effective conductance calibration
    dl_o2_reference_ml_min_mmHg: float = 21.0
    co2_diffusivity_ratio: float = 20.0

    # Alveolar / systemic metabolism approximation
    oxygen_consumption_ml_min: float = 250.0
    co2_production_ml_min: float = 200.0

    # Saturation model
    p50_mmHg: float = 26.8
    hill_n: float = 2.7

    # Numerical controls
    n_capillary_steps: int = 250


@dataclass
class DiseaseModifiers:
    name: str
    ventilation_factor: float = 1.0
    dead_space_factor: float = 1.0
    surface_area_factor: float = 1.0
    thickness_factor: float = 1.0
    diffusion_factor: float = 1.0
    vq_efficiency_factor: float = 1.0
    transit_time_factor: float = 1.0
    interpretation: str = ""


# ------------------------------------------------------------
# Constants for the four disease-specific graphs
# ------------------------------------------------------------

NORMAL_SURFACE_AREA_M2 = 70.0
NORMAL_DIFFUSION_DISTANCE_UM = 0.5
RESTING_O2_UPTAKE_ML_MIN = 250.0
RESTING_ALVEOLAR_VENTILATION_L_MIN = 4.2
RESTING_CO2_PRODUCTION_ML_MIN = 200.0
CO2_CONSTANT = 863.0


# ------------------------------------------------------------
# Utility functions kept from the original model
# ------------------------------------------------------------

def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def oxygen_saturation(po2_mmHg: float, p50_mmHg: float, hill_n: float) -> float:
    po2 = max(po2_mmHg, 1e-6)
    return (po2 ** hill_n) / (p50_mmHg ** hill_n + po2 ** hill_n)


def oxygen_content_ml_dl(po2_mmHg: float, hb_g_dl: float, p50_mmHg: float, hill_n: float) -> float:
    so2 = oxygen_saturation(po2_mmHg, p50_mmHg, hill_n)
    return 1.34 * hb_g_dl * so2 + 0.003 * po2_mmHg


def co2_content_proxy_ml_dl(pco2_mmHg: float) -> float:
    # This is a simple monotonic proxy for total CO2 content.
    # It is not a full bicarbonate buffer model, but it is useful for explaining
    # why reduced ventilation causes CO2 retention.
    return 46.0 + 0.5 * (pco2_mmHg - 40.0)


def parameter_table_df(p: PhysiologicParameters) -> pd.DataFrame:
    rows = [
        ["FiO2", p.fio2, "fraction", "Inspired oxygen fraction", "Standard atmosphere / alveolar gas equation"],
        ["Barometric pressure", p.barometric_pressure_mmHg, "mmHg", "Atmospheric pressure", "Standard sea-level value"],
        ["Water vapor pressure", p.water_vapor_pressure_mmHg, "mmHg", "Humidified gas correction", "Body temperature physiology"],
        ["Respiratory exchange ratio", p.respiratory_exchange_ratio, "fraction", "CO2 production / O2 uptake", "Standard alveolar gas equation use"],
        ["Respiratory rate", p.respiratory_rate_bpm, "breaths/min", "Breathing frequency", "Resting adult assumption"],
        ["Tidal volume", p.tidal_volume_ml, "mL", "Air moved per breath", "StatPearls tidal volume"],
        ["Dead space", p.dead_space_ml, "mL", "Non-exchanging conducting volume", "StatPearls dead space"],
        ["Hemoglobin", p.hemoglobin_g_dl, "g/dL", "Oxygen carrying concentration", "Normal adult assumption"],
        ["Mixed venous PO2", p.mixed_venous_po2_mmHg, "mmHg", "Pulmonary arterial entering PO2", "Standard resting physiology"],
        ["Mixed venous PCO2", p.mixed_venous_pco2_mmHg, "mmHg", "Pulmonary arterial entering PCO2", "Standard resting physiology"],
        ["Capillary transit time", p.capillary_transit_time_s, "s", "Pulmonary capillary transit time", "Respiratory physiology review"],
        ["Alveolar surface area", p.alveolar_surface_area_m2, "m²", "Gas exchange area", "Adult lung gas exchange area"],
        ["Membrane thickness", p.membrane_thickness_um, "µm", "Effective diffusion distance", "Blood-gas barrier physiology"],
        ["Reference O2 diffusing capacity", p.dl_o2_reference_ml_min_mmHg, "mL/min/mmHg", "Effective O2 conductance scale", "DLCO-based calibrated proxy"],
        ["CO2/O2 diffusivity ratio", p.co2_diffusivity_ratio, "relative", "Higher CO2 diffusive conductance", "Physiology principle"],
        ["O2 consumption", p.oxygen_consumption_ml_min, "mL/min", "Whole-body resting oxygen uptake", "Resting physiology assumption"],
        ["CO2 production", p.co2_production_ml_min, "mL/min", "Whole-body resting CO2 output", "Resting physiology assumption"],
        ["P50", p.p50_mmHg, "mmHg", "Half-saturation PO2", "Standard Hb-O2 curve"],
        ["Hill n", p.hill_n, "-", "Hill coefficient", "Hill approximation to Hb-O2 curve"],
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value", "Units", "Meaning", "Source note"])


# ------------------------------------------------------------
# Final disease-specific data builders
# ------------------------------------------------------------

def emphysema_data() -> pd.DataFrame:
    """
    Emphysema model logic:
    O2 uptake = 250 x percent normal surface area

    This represents the loss of alveolar walls and gas exchange surface area.
    """
    surface_area_loss = np.array([0, 20, 40, 60, 75], dtype=float)
    percent_normal_surface_area = 100.0 - surface_area_loss
    effective_surface_area = NORMAL_SURFACE_AREA_M2 * (percent_normal_surface_area / 100.0)
    predicted_o2_uptake = RESTING_O2_UPTAKE_ML_MIN * (percent_normal_surface_area / 100.0)

    return pd.DataFrame({
        "Surface area loss (%)": surface_area_loss,
        "Percent normal surface area (%)": percent_normal_surface_area,
        "Effective surface area (m²)": effective_surface_area,
        "Predicted O₂ uptake (mL/min)": predicted_o2_uptake,
    })


def pneumonia_data() -> pd.DataFrame:
    """
    Pneumonia model logic:
    O2 uptake = 250 x (0.5 / diffusion distance)

    This represents fluid or inflammatory material increasing the effective
    oxygen diffusion distance between alveolar gas and blood.
    """
    diffusion_distance = np.array([0.50, 0.75, 1.00, 1.50, 2.00], dtype=float)
    relative_diffusion_capacity = 100.0 * (NORMAL_DIFFUSION_DISTANCE_UM / diffusion_distance)
    predicted_o2_uptake = RESTING_O2_UPTAKE_ML_MIN * (NORMAL_DIFFUSION_DISTANCE_UM / diffusion_distance)

    return pd.DataFrame({
        "Effective diffusion distance (µm)": diffusion_distance,
        "Relative diffusion capacity (%)": relative_diffusion_capacity,
        "Predicted O₂ uptake (mL/min)": predicted_o2_uptake,
    })


def asthma_data() -> pd.DataFrame:
    """
    Asthma model logic:
    Relative resistance = 1 / radius^4
    Alveolar ventilation = 4.2 x radius^4

    Radius is entered as a fraction of normal airway radius.
    This follows the strong radius dependence in Poiseuille-style airflow logic.
    """
    radius_percent = np.array([100, 90, 80, 70, 60, 50], dtype=float)
    radius_fraction = radius_percent / 100.0
    relative_resistance = 1.0 / (radius_fraction ** 4)
    predicted_ventilation = RESTING_ALVEOLAR_VENTILATION_L_MIN * (radius_fraction ** 4)

    return pd.DataFrame({
        "Airway radius (% of normal)": radius_percent,
        "Relative airway resistance": relative_resistance,
        "Predicted alveolar ventilation (L/min)": predicted_ventilation,
    })


def bronchitis_data() -> pd.DataFrame:
    """
    Bronchitis model logic:
    VA = 4.2 x (1 - obstruction percent)
    PaCO2 = 863 x VCO2 / VA

    VA is in L/min, and VCO2 is converted to L/min inside the equation.
    This shows why reduced alveolar ventilation can raise PaCO2.
    """
    obstruction_percent = np.array([0, 10, 20, 30, 40, 50], dtype=float)
    obstruction_fraction = obstruction_percent / 100.0
    predicted_ventilation = RESTING_ALVEOLAR_VENTILATION_L_MIN * (1.0 - obstruction_fraction)
    predicted_paco2 = CO2_CONSTANT * (RESTING_CO2_PRODUCTION_ML_MIN / 1000.0) / predicted_ventilation

    return pd.DataFrame({
        "Mucus obstruction severity (%)": obstruction_percent,
        "Predicted alveolar ventilation (L/min)": predicted_ventilation,
        "Predicted PaCO₂ (mmHg)": predicted_paco2,
    })


# ------------------------------------------------------------
# Plot functions for the four disease graphs
# ------------------------------------------------------------

def style_axis(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_emphysema(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(df["Surface area loss (%)"], df["Predicted O₂ uptake (mL/min)"], marker="o", linewidth=2.5)
    ax.set_title("Effect of Alveolar Surface Area Loss on Oxygen Uptake", fontsize=15, weight="bold")
    ax.set_xlabel("Alveolar surface area loss (%)")
    ax.set_ylabel("Predicted O₂ uptake (mL/min)")
    style_axis(ax)
    fig.tight_layout()
    return fig


def plot_pneumonia(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(df["Effective diffusion distance (µm)"], df["Predicted O₂ uptake (mL/min)"], marker="o", linewidth=2.5)
    ax.set_title("Effect of Increased Diffusion Distance on Oxygen Uptake", fontsize=15, weight="bold")
    ax.set_xlabel("Effective diffusion distance (µm)")
    ax.set_ylabel("Predicted O₂ uptake (mL/min)")
    style_axis(ax)
    fig.tight_layout()
    return fig


def plot_asthma(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(df["Airway radius (% of normal)"], df["Predicted alveolar ventilation (L/min)"], marker="o", linewidth=2.5)
    ax.set_title("Effect of Airway Narrowing on Alveolar Ventilation", fontsize=15, weight="bold")
    ax.set_xlabel("Airway radius (% of normal)")
    ax.set_ylabel("Alveolar ventilation (L/min)")
    ax.invert_xaxis()
    style_axis(ax)
    fig.tight_layout()
    return fig


def plot_bronchitis(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(df["Mucus obstruction severity (%)"], df["Predicted PaCO₂ (mmHg)"], marker="o", linewidth=2.5)
    ax.set_title("Effect of Mucus Obstruction on CO₂ Retention", fontsize=15, weight="bold")
    ax.set_xlabel("Mucus obstruction severity (%)")
    ax.set_ylabel("Predicted PaCO₂ (mmHg)")
    style_axis(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------
# Disease configuration for the  four graphs
# ------------------------------------------------------------

DISEASE_CONFIG = {
    "Emphysema": {
        "data_function": emphysema_data,
        "plot_function": plot_emphysema,
        "mechanism": (
            "Emphysema is modeled through alveolar surface area loss. This is appropriate because emphysema destroys "
            "alveolar walls, reduces the available alveolar capillary interface, and lowers diffusing capacity."
        ),
        "formula_lines": [
            "Percent normal surface area = 100 - surface area loss percent",
            "Effective surface area = 70 m² × percent normal surface area",
            "Predicted O₂ uptake = 250 × percent normal surface area",
        ],
        "interpretation": (
            "As surface area loss increases, the model predicts a direct fall in oxygen uptake. This matches the expected "
            "effect of emphysema because less gas exchange surface means less oxygen can diffuse into the blood per minute."
        ),
    },
    "Pneumonia": {
        "data_function": pneumonia_data,
        "plot_function": plot_pneumonia,
        "mechanism": (
            "Pneumonia is modeled through increased effective diffusion distance. This is appropriate because infected or "
            "inflamed alveoli may fill with fluid or pus, increasing the barrier oxygen must cross before reaching blood."
        ),
        "formula_lines": [
            "Relative diffusion capacity = 0.5 µm / effective diffusion distance",
            "Predicted O₂ uptake = 250 × (0.5 / effective diffusion distance)",
        ],
        "interpretation": (
            "As diffusion distance increases, predicted oxygen uptake falls. This follows Fick's law because a thicker "
            "barrier slows oxygen transfer across the alveolar capillary membrane."
        ),
    },
    "Asthma": {
        "data_function": asthma_data,
        "plot_function": plot_asthma,
        "mechanism": (
            "Asthma is modeled through airway narrowing. This is appropriate because bronchoconstriction, inflammation, "
            "and mucus reduce airway radius and increase airflow resistance."
        ),
        "formula_lines": [
            "Radius fraction = airway radius percent / 100",
            "Relative airway resistance = 1 / radius⁴",
            "Predicted alveolar ventilation = 4.2 × radius⁴",
        ],
        "interpretation": (
            "As airway radius decreases, alveolar ventilation drops sharply. This happens because airflow resistance rises "
            "with the inverse fourth power of radius, so even moderate narrowing has a large effect."
        ),
    },
    "Bronchitis": {
        "data_function": bronchitis_data,
        "plot_function": plot_bronchitis,
        "mechanism": (
            "Bronchitis is modeled through mucus obstruction and CO₂ retention. This is appropriate because chronic "
            "bronchitis causes mucus hypersecretion, airway inflammation, and airflow obstruction."
        ),
        "formula_lines": [
            "Alveolar ventilation = 4.2 × (1 - obstruction percent)",
            "Predicted PaCO₂ = 863 × VCO₂ / VA",
            "VCO₂ = 200 mL/min",
        ],
        "interpretation": (
            "As mucus obstruction increases, alveolar ventilation falls and predicted PaCO₂ rises. This follows the "
            "alveolar ventilation relationship because CO₂ retention increases when CO₂ production stays constant but "
            "alveolar ventilation decreases."
        ),
    },
}


# ------------------------------------------------------------------------------------------------------------------------
# Streamlit UI (mostly kept the same from version 1 of code with disease-specific graph focus)
# ------------------------------------------------------------------------------------------------------------------------

st.set_page_config(page_title="Pulmonary Gas Exchange Model", layout="wide")
st.title("Pulmonary Gas Exchange Model: O₂ Uptake and CO₂ Elimination")
st.write(
    "This interactive application explains alveolar-capillary gas exchange and then shows one disease-specific "
    "model graph for each pulmonary disorder: emphysema, pneumonia, asthma, and bronchitis."
)

st.info(
    "These graphs use literature based physiological constants and model generated severity sweeps. The disease "
    "severity values are not raw patient measurements. They are controlled input changes used to test whether the "
    "mathematical model predicts expected respiratory behavior under emphysema, pneumonia, asthma, and bronchitis."
)

# Disease selection drives the graph, equations, and generated data table.
st.sidebar.header("Model controls")
view = st.sidebar.selectbox(
    "Select disease graph",
    ["Emphysema", "Pneumonia", "Asthma", "Bronchitis"],
)

st.sidebar.caption(
    "Select a pulmonary condition to compare its governing mechanism, equations, severity sweep, and predicted response."
)

params = PhysiologicParameters()

st.header("Project overview")
st.write(
    "The model connects basic pulmonary physiology to disease-specific changes in gas exchange. The original model "
    "included alveolar ventilation, the alveolar gas equation, Fick-style diffusive conductance, oxygen saturation, "
    "and oxygen content. In this final graph-focused version, each disease is represented by the single variable that "
    "best captures its core mechanism."
)

st.header("Modeling assumptions")
st.markdown(
    """
1. Resting adult physiology at sea level is assumed.
2. The values shown in the disease graphs are model-generated severity sweeps, not raw patient data.
3. The constants used for the graphs are literature-based physiological values: 70 m² surface area, 0.5 µm diffusion distance, 250 mL/min O₂ uptake, 4.2 L/min alveolar ventilation, and 200 mL/min CO₂ production.
4. Disease severity is simulated by changing one main disease-specific input variable.
5. Emphysema is represented by alveolar surface area loss.
6. Pneumonia is represented by increased effective diffusion distance.
7. Asthma is represented by airway radius narrowing.
8. Bronchitis is represented by mucus obstruction and CO₂ retention.
"""
)

st.header("Governing equations")
st.latex(r"\dot V_A = f \, (V_T - V_D)")
st.latex(r"P_{A,CO_2} \approx \frac{863 \, \dot V_{CO_2}}{\dot V_A}")
st.latex(r"P_{A,O_2} = F_{I,O_2}(P_B - P_{H_2O}) - \frac{P_{A,CO_2}}{R}")
st.latex(r"\dot V_{O_2} \propto \frac{A}{T}")
st.latex(r"S_{O_2} = \frac{PO_2^n}{P50^n + PO_2^n}")
st.latex(r"C_{a,O_2} = 1.34 \, Hb \, S_{O_2} + 0.003 \, PO_2")

st.header("Parameter table")
st.dataframe(parameter_table_df(params), width="stretch")

st.header(f"{view}: disease-specific model graph")
config = DISEASE_CONFIG[view]
df = config["data_function"]()
fig = config["plot_function"](df)

st.subheader("Why this graph fits the disease")
st.write(config["mechanism"])

left_col, right_col = st.columns([1.35, 1.0])

with left_col:
    st.pyplot(fig, width="stretch")

with right_col:
    st.subheader("Model calculation")
    for line in config["formula_lines"]:
        st.markdown(f"• {line}")

    st.subheader("Interpretation")
    st.write(config["interpretation"])

st.subheader("Model-generated data table")
st.dataframe(df.round(2), width="stretch")

st.header("Equations used across the four disease graphs")
with st.expander("Show disease graph equations"):
    st.latex(r"\dot V_{O_2} \propto \frac{A}{T}")
    st.write("Fick-style diffusion logic: oxygen transfer increases with surface area and decreases with diffusion distance.")

    st.latex(r"\dot V_{O_2} = 250 \times \text{percent normal surface area}")
    st.write("Used for emphysema because the main disease variable is loss of alveolar surface area.")

    st.latex(r"\dot V_{O_2} = 250 \times \frac{0.5}{T}")
    st.write("Used for pneumonia because the main disease variable is increased effective diffusion distance.")

    st.latex(r"R_{airway} \propto \frac{1}{r^4}")
    st.latex(r"\dot V_A = 4.2 \times r^4")
    st.write("Used for asthma because airway narrowing strongly increases resistance and reduces ventilation.")

    st.latex(r"\dot V_A = 4.2 \times (1 - \text{obstruction fraction})")
    st.latex(r"P_{aCO_2} = \frac{863 \times \dot V_{CO_2}}{\dot V_A}")
    st.write("Used for bronchitis because mucus obstruction reduces ventilation and increases CO₂ retention.")

st.header("Data values used in the four final graphs")
st.write(
    "The table below summarizes the fixed physiological constants used to generate the disease-specific graphs. "
    "Each graph varies one disease-specific mechanism while holding these reference values constant."
)
constants_df = pd.DataFrame({
    "Constant": [
        "Normal gas exchange surface area",
        "Normal diffusion distance",
        "Resting O₂ uptake",
        "Resting alveolar ventilation",
        "Resting CO₂ production",
        "CO₂ ventilation equation constant",
    ],
    "Value": [
        NORMAL_SURFACE_AREA_M2,
        NORMAL_DIFFUSION_DISTANCE_UM,
        RESTING_O2_UPTAKE_ML_MIN,
        RESTING_ALVEOLAR_VENTILATION_L_MIN,
        RESTING_CO2_PRODUCTION_ML_MIN,
        CO2_CONSTANT,
    ],
    "Units": ["m²", "µm", "mL/min", "L/min", "mL/min", "mmHg"],
})
st.dataframe(constants_df, width="stretch")

st.header("References")
st.markdown(
    """
1. West JB. *Respiratory Physiology: The Essentials*. Standard reference for pulmonary diffusion, ventilation, and V/Q physiology.  
2. NCBI Bookshelf. *Physiology, Pulmonary Ventilation and Perfusion*. Used for pulmonary gas exchange and Fick-style diffusion concepts.  
3. NCBI Bookshelf. *Alveolar Gas Equation*. Used for alveolar PO₂ and PCO₂ relationships.  
4. NCBI Bookshelf. *Physiology, Tidal Volume*. Used for resting tidal volume assumptions.  
5. NCBI Bookshelf. *Physiology, Lung Dead Space*. Used for dead space ventilation assumptions.  
6. NCBI Bookshelf. *Emphysema*. Used for alveolar wall destruction and reduced gas exchange surface area.  
7. NHLBI, NIH. *Pneumonia*. Used for alveolar filling with fluid or pus and impaired oxygen transfer.  
8. NCBI Bookshelf. *Asthma*. Used for airway narrowing, bronchoconstriction, inflammation, and airflow obstruction.  
9. NCBI Bookshelf. *Physiology, Airflow Resistance*. Used for radius-dependent airway resistance logic.  
10. NCBI Bookshelf. *Chronic Bronchitis*. Used for mucus obstruction, airway inflammation, and CO₂ retention mechanism.  
11. Severinghaus JW. Simple, accurate equations for human blood O₂ dissociation computations. Used for oxyhemoglobin dissociation context.  
"""
)

st.header("Usage note")
st.info(
    "This application is designed for academic modeling and comparative physiology. It is not clinically validated and "
    "should not be used for diagnosis, treatment, or patient-specific medical decision making."
)
