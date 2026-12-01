import os
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime
from src.vol_engine.implied_vol import implied_volatility

def build_spy_vol_surface(risk_free_rate: float = 0.045, save_path: str = "data/vol_surface.png"):
    """Fetch live SPY option chains, compute implied volatilities, and plot a 3D surface."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    ticker = yf.Ticker("SPY")
    hist = ticker.history(period="5d")
    spot = float(hist["Close"].iloc[-1])
    expirations = ticker.options[1:12]  # Check up to 11 expiration dates

    strikes, maturities, ivs = [], [], []
    today = datetime.now()

    for exp in expirations:
        T = (datetime.strptime(exp, "%Y-%m-%d") - today).days / 365.0
        if T <= 0.02:
            continue

        try:
            calls = ticker.option_chain(exp).calls
        except Exception:
            continue

        liquid = calls[
            (calls["strike"] >= spot * 0.85)
            & (calls["strike"] <= spot * 1.15)
        ]

        for _, row in liquid.iterrows():
            bid = float(row.get("bid", 0) or 0)
            ask = float(row.get("ask", 0) or 0)
            last = float(row.get("lastPrice", 0) or 0)

            if bid > 0.05 and ask > 0.05:
                mkt_price = 0.5 * (bid + ask)
            elif last > 0.05:
                mkt_price = last
            else:
                continue

            iv = implied_volatility(mkt_price, spot, float(row["strike"]), T, risk_free_rate, "call")
            if not np.isnan(iv) and 0.05 < iv < 1.0:
                strikes.append(float(row["strike"]))
                maturities.append(round(T, 4))
                ivs.append(iv * 100)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Require at least 2 distinct maturities and 3 distinct strikes for 3D triangulation
    if len(set(maturities)) >= 2 and len(set(strikes)) >= 3:
        surf = ax.plot_trisurf(strikes, maturities, ivs, cmap="viridis", edgecolor="none", alpha=0.9)
        fig.colorbar(surf, shrink=0.5, aspect=10, label="IV (%)")
    else:
        # Fallback to 3D scatter if market feed only returned a single expiration slice
        sc = ax.scatter(strikes, maturities, ivs, c=ivs, cmap="viridis", s=40)
        fig.colorbar(sc, shrink=0.5, aspect=10, label="IV (%)")

    ax.set_title(f"SPY Implied Volatility Surface (Spot: ${spot:.2f})", fontsize=13, pad=15)
    ax.set_xlabel("Strike Price ($)", labelpad=10)
    ax.set_ylabel("Time to Maturity (Years)", labelpad=10)
    ax.set_zlabel("Implied Volatility (%)", labelpad=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved 3D Volatility Surface to {save_path} using {len(ivs)} contracts across {len(set(maturities))} expirations!")

if __name__ == "__main__":
    build_spy_vol_surface()
