import numpy as np
from scipy.optimize import brentq
from src.vol_engine.black_scholes import call_price, put_price, greeks

def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """
    Solve for implied volatility using Newton-Raphson with a Brent's method fallback.
    """
    pricer = call_price if option_type.lower() == "call" else put_price
    
    # 1. Smart initial guess (Brenner-Subrahmanyam approximation)
    sigma = np.sqrt(2 * np.pi / T) * (market_price / S)
    sigma = np.clip(sigma, 0.05, 2.0)

    # 2. Fast Newton-Raphson root-finding loop
    for _ in range(max_iter):
        price = pricer(S, K, T, r, sigma)
        diff = price - market_price
        if abs(diff) < tol:
            return float(sigma)
        
        vega = greeks(S, K, T, r, sigma, option_type)["vega"]
        if vega < 1e-8:  # Stop if Vega is too flat (deep ITM/OTM options)
            break
        
        sigma -= diff / vega
        if sigma <= 0:
            break

    # 3. Failsafe fallback: Brent's method bounded between 0.0001% and 500% vol
    try:
        iv = brentq(lambda s: pricer(S, K, T, r, s) - market_price, 1e-6, 5.0, xtol=tol)
        return float(iv)
    except ValueError:
        return float("nan")
