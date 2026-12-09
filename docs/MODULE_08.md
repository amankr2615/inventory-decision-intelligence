# Module 08 — Reviewer application

Run from the repository root: `python -m streamlit run app.py`.
Install additional dependencies with `python -m pip install -r requirements-app.txt`.
The nine navigation sections read existing artifacts; no model training occurs on startup.
The what-if portfolio recalculates optional day-one values and aisle setup under three equal worker budgets. It is not the full Module 06 solver. Probability threshold is a screening cutoff, not a change to the trained materiality label. Data controls adjust event-rate assumptions, not the full simulator. Canonical TFT interpretation is unavailable. Annualization is illustrative, not a causal business case. Startup and browser behaviour must be verified locally. MLflow audit logs application source and scenario metrics, and attaches the architecture figure if present.

## Backend architecture — implemented prototype

```mermaid
flowchart TD
 A[M00–M02: configuration, data, statistics] --> D[Read-only artifact integration]
 B[M03–M04: demand and gap predictions] --> D
 C[M05–M07: valuation, plans, scale projections] --> D
 D --> E[M08 live optional-count scenario engine]
 D --> G[Streamlit: nine reviewer sections]
 E --> G
 E -->|CLI audit| F[MLflow experiment tracking]
 F -. Run links .-> G
```

The Scale section shows this implemented prototype before the proposed Module 07 distributed production architecture. Streamlit reads saved artifacts and links to MLflow runs; it does not query a live MLflow metrics API. The CLI audit logs scenario metrics separately from interactive browser sessions. No retraining occurs on startup.
