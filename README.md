# py-options-vol-engine

A vectorized Python options pricing and implied volatility engine built from scratch using `NumPy` and `SciPy`.

![SPY Implied Volatility Surface](data/vol_surface.png)

## Features
📄 **[Read the Full Technical Report (PDF)](docs/technical_report.pdf)**

* **Black-Scholes-Merton Pricer (`black_scholes.py`):** Closed-form European call/put pricing and analytical first- and second-order Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$).
* **Implied Volatility Solver (`implied_vol.py`):** Hybrid Newton-Raphson solver (seeded with the Brenner-Subrahmanyam approximation) with a failsafe Brent's method fallback for deep ITM/OTM contracts.
* **Live Volatility Surface (`surface.py`):** Ingests live SPY option chains via `yfinance` to construct and plot a 3D implied volatility surface.
* **Quantitative Unit Tests (`tests/`):** Automated `pytest` suite verifying Put-Call parity, Delta symmetry, and solver round-trip accuracy.

## Quickstart
```bash
pip install -r requirements.txt
python -m pytest
python -m src.vol_engine.surface
```
