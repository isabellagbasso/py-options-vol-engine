import numpy as np
from scipy.stats import norm

def _d1_d2(S: float, K: float, T: float, r: float, sigma: float) -> tuple[float, float]:
    """Compute d1 and d2 parameters for Black-Scholes-Merton."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """European Call option price."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))

def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """European Put option price."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))

def greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> dict[str, float]:
    """Calculate analytical first- and second-order Greeks."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    pdf_d1 = norm.pdf(d1)
    sqrt_T = np.sqrt(T)
    disc = np.exp(-r * T)

    gamma = pdf_d1 / (S * sigma * sqrt_T)
    vega = S * pdf_d1 * sqrt_T  # Per 1.0 (100%) change in volatility

    if option_type.lower() == "call":
        delta = norm.cdf(d1)
        theta = -(S * pdf_d1 * sigma) / (2 * sqrt_T) - r * K * disc * norm.cdf(d2)
        rho = K * T * disc * norm.cdf(d2)
    elif option_type.lower() == "put":
        delta = norm.cdf(d1) - 1.0
        theta = -(S * pdf_d1 * sigma) / (2 * sqrt_T) + r * K * disc * norm.cdf(-d2)
        rho = -K * T * disc * norm.cdf(-d2)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    }
