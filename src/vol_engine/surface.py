import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime
from src.vol_engine.implied_vol import implied_volatility

def build_spy_vol_surface(risk_free_rate: float = 0.045, save_path: str = "data/vol_surface.png"):
    """Fetch live SPY option chains, compute implied volatilities, and plot a 3D surface."""
    ticker = yf.Ticker("SPY")
    spot = float(ticker.history(period="1d")["Close"].iloc[-1])
    expirations = ticker.options[1:7]  # Next 6 expiration dates

    strikes, maturities, ivs = [], [], []
    today = datetime.now()

    for exp in expirations:
        T = (datetime.strptime(exp, "%Y-%m-%d") - today).days / 365.0
        if T <= 0.02:
            continue

        calls = ticker.option_chain(exp).calls
        # Filter for liquid contracts near the money (85% to 115% of spot)
        liquid = calls[
            (calls["strike"] >= spot * 0.85)
            & (calls["strike"] <= spot * 1.15)
            & (calls["bid"] > 0.10)
            & (calls["ask"] > 0.10)
        ]

        for _, row in liquid.iterrows():
            mid_price = 0.5 * (row["bid"] + row["ask"])
            iv = implied_volatility(mid_price, spot, float(row["strike"]), T, risk_free_rate, "call")
            if 0.05 < iv < 1.0:
                strikes.append(float(row["strike"]))
                maturities.append(T)
                ivs.append(iv * 100)  # Convert to percentage

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_trisurf(strikes, maturities, ivs, cmap="viridis", edgecolor="none", alpha=0.9)

    ax.set_title(f"SPY Implied Volatility Surface (Spot: ${spot:.2f})", fontsize=13, pad=15)
    ax.set_xlabel("Strike Price ($)", labelpad=10)
    ax.set_ylabel("Time to Maturity (Years)", labelpad=10)
    ax.set_zlabel("Implied Volatility (%)", labelpad=10)
    fig.colorbar(surf, shrink=0.5, aspect=10, label="IV (%)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved 3D Volatility Surface to {save_path} using {len(ivs)} option contracts!")

if __name__ == "__main__":
    build_spy_vol_surface()
