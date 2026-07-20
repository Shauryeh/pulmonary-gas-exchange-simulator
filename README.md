# Interactive Pulmonary Gas Exchange Simulator

An interactive biomedical engineering model that connects pulmonary physiology to predicted changes in oxygen uptake, alveolar ventilation, and carbon-dioxide retention across emphysema, pneumonia, asthma, and chronic bronchitis.

## Project overview

The Streamlit application translates core respiratory equations into disease-specific simulations. Each condition varies the physiological mechanism most closely associated with its progression while holding literature-based reference values constant.

| Condition | Modeled mechanism | Predicted response |
|---|---|---|
| Emphysema | Loss of alveolar surface area | Reduced O₂ uptake |
| Pneumonia | Increased diffusion distance | Reduced O₂ uptake |
| Asthma | Reduced airway radius | Nonlinear loss of alveolar ventilation |
| Chronic bronchitis | Increasing mucus obstruction | Reduced ventilation and increased PaCO₂ |

## What I implemented

- Disease-specific parameter sweeps and model-generated datasets
- Fick-style gas diffusion relationships
- Alveolar ventilation and alveolar gas equations
- Radius-dependent airway resistance based on fourth-power behavior
- Oxyhemoglobin saturation and oxygen-content utility functions
- Interactive disease selection, equations, plots, data tables, assumptions, and references

## Technology

Python, NumPy, pandas, Matplotlib, Streamlit, mathematical modeling, respiratory physiology

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model structure

```mermaid
flowchart TD
    A["Choose pulmonary condition"] --> B["Apply disease mechanism"]
    B --> C["Generate severity sweep"]
    C --> D["Calculate physiologic response"]
    D --> E["Plot and interpret results"]
```

## Modeling boundaries

- The graphs are controlled simulations, not patient measurements.
- One primary mechanism is varied at a time to make the relationship interpretable.
- Reference values represent resting adult physiology at sea level.
- Some equations are intentionally reduced-order approximations designed for educational comparison rather than clinical prediction.

## Why it matters

The project demonstrates how computational modeling can make biomedical transport phenomena easier to explore. It combines physiology, numerical reasoning, data generation, and interface design in a single reproducible application.

## Disclaimer

This application is an academic modeling tool. It is not clinically validated and must not be used for diagnosis, treatment, or patient-specific decision-making.

## Author

Shauryeh Raj Kapur — Biomedical Engineering Honors student at Purdue University
