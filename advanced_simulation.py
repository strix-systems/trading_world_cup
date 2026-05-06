import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from calculate_atr import calculate_atr


def load_data(path: str) -> pd.DataFrame:
    """Load EURUSD 15m parquet and return clean OHLC dataframe."""
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[["open", "high", "low", "close"]].dropna()
    return df


def precompute_trade_outcomes(df: pd.DataFrame, atr: pd.Series, rr: float) -> tuple:
    """
    Pre-simulate every valid entry for both directions at a given RR.
    Stop = 1 ATR, target = RR * ATR.
    Returns (valid_indices, outcomes) where outcomes has shape (n_valid, 2):
      - axis 1: [long_result, short_result]
    """
    highs  = df["high"].values
    lows   = df["low"].values
    opens  = df["open"].values
    atrs   = atr.values
    n      = len(df)

    valid_mask = ~np.isnan(atrs)
    valid_mask[:ATR_PERIOD] = False
    valid_mask[-1] = False
    valid_indices = np.where(valid_mask)[0]

    results = np.zeros((len(valid_indices), 2), dtype=bool)

    for col, direction in enumerate([1, -1]):
        for row, idx in enumerate(valid_indices):
            entry = opens[idx]
            atr_v = atrs[idx]
            sl    = entry - direction * atr_v
            tp    = entry + direction * rr * atr_v

            hit_tp = False
            for i in range(idx + 1, n):
                h, l = highs[i], lows[i]
                if direction == 1:
                    if l <= sl: break
                    if h >= tp: hit_tp = True; break
                else:
                    if h >= sl: break
                    if l <= tp: hit_tp = True; break

            results[row, col] = hit_tp

    return valid_indices, results


def simulate_risk_fraction(
    valid_indices: np.ndarray,
    outcomes: np.ndarray,
    risk_frac: float,
    account_size: float,
) -> dict:
    """
    Simulate the capital recycling strategy,
    for a given risk fraction and account size.

    Each attempt:
      - Risk risk_frac * account_size on a single trade
      - Win  → account hits 250%+ target, done
      - Loss → lose risk_frac * account_size, recycle remainder into fresh account

    Finds the number of attempts needed for TARGET_PROB chance of success,
    and computes net cost.
    """
    np.random.seed(RANDOM_SEED)
    n_valid       = len(valid_indices)
    cost_per_loss = risk_frac * account_size  # what we lose on each failed attempt

    for n_attempts in range(1, 201):
        entry_draws     = np.random.randint(0, n_valid, size=(N_SIMS, n_attempts))
        direction_draws = np.random.randint(0, 2,       size=(N_SIMS, n_attempts))
        trade_results   = outcomes[entry_draws, direction_draws]

        prob = trade_results.any(axis=1).mean()

        if prob >= TARGET_PROB:
            n_losers   = n_attempts - 1
            total_loss = n_losers * cost_per_loss
            profit  = account_size * (TARGET_RETURN)
            net_cost   = total_loss - profit

            return {
                "risk_frac":   risk_frac,
                "rr":          TARGET_RETURN / risk_frac,
                "n_attempts":  n_attempts,
                "prob":        prob,
                "total_loss":  total_loss,
                "profit":   profit,
                "net_cost":    net_cost,
            }

    return None  # did not converge within 200 attempts


def run_event(
    df: pd.DataFrame,
    atr: pd.Series,
    account_size: float,
    label: str,
) -> pd.DataFrame:
    """
    Full pipeline for a single competition event.

    Sweeps all RISK_FRACS, precomputing trade outcomes for each implied RR,
    runs the capital recycling simulation, plots results, and returns a summary
    DataFrame.

    Parameters
    ----------
    df           : OHLC price data
    atr          : precomputed ATR series
    account_size : minimum account size for this event (e.g. 500, 2500, 5000)
    label        : event name for plot title and save path (e.g. "Monthly Forex")
    """
    rows = []
    for risk_frac in RISK_FRACS:
        rr = TARGET_RETURN / risk_frac
        print(f"[{label}] Risk: {risk_frac:.0%} | RR: {rr:.2f}:1 — precomputing...")
        valid_indices, outcomes = precompute_trade_outcomes(df, atr, rr)

        result = simulate_risk_fraction(valid_indices, outcomes, risk_frac, account_size)
        if result:
            rows.append(result)
            print(f"  Attempts: {result['n_attempts']:3d} | Net cost: ${result['net_cost']:,.0f}")
        else:
            print(f"  Did not converge within 200 attempts.")

    results_df = pd.DataFrame(rows)

    print(f"\n── {label} Summary ───────────────────────────────────────────────")
    print(results_df[["risk_frac", "rr", "n_attempts", "net_cost"]].to_string(index=False))

    _plot_results(results_df, label)
    return results_df


def _plot_results(results_df: pd.DataFrame, label: str) -> None:
    """Plot net cost vs risk fraction for a single event."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")

    ax.plot(
        results_df["risk_frac"] * 100,
        results_df["net_cost"],
        color="#FCD712",
        linewidth=2.5,
        marker="o",
        markersize=6,
    )

    ax.set_xticks(np.arange(10, 101, 10))
    ax.set_xlabel("Risk % per attempt", color="white", fontsize=16, labelpad=15)
    ax.set_ylabel("Net cost ($)", color="white", fontsize=16, labelpad=15)
    ax.set_title(
        f"{label} — Cost for {TARGET_PROB*100:.0f}% chance of winning",
        color="white", fontsize=18, pad=15
    )
    ax.tick_params(colors="white", labelsize=12)
    ax.spines[:].set_color("#444")
    ax.grid(True, color="#2a2a2a", linewidth=0.7)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    plt.tight_layout()
    plt.show()


# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH     = "eurusd_m15_2025.parquet"
ATR_PERIOD    = 14
TARGET_RETURN = 2.5  # 250% return
N_SIMS        = 10_000
TARGET_PROB   = 0.95
RANDOM_SEED   = 42
RISK_FRACS    = np.arange(0.01, 1.01, 0.02) # 1% to 100% in steps of 2%

# Events: (account_size, label)
EVENTS = [ # Uncomment the events you want to run
    
    ## We shouldn't be testing futures with forex data, but the data doesn't really affect this analysis since trade is random (not based on price action)
    # (10_000, "World Cup Futures"),
    # (10_000, "Global Cup Futures"),
    # (2_500,  "Quarterly Futures"),
    # (500,    "Monthly Futures"),

    (5_000,  "World Cup Forex"),
    # (5_000,  "Global Cup Forex"),
    (2_500,  "Quarterly Forex"),
    (500,    "Monthly Forex"),
]
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df):,} candles\n")

    print("Computing ATR...")
    atr = calculate_atr(df)

    for account_size, label in EVENTS:
        print(f"\n{'='*60}")
        print(f"Event: {label} | Min account: ${account_size:,}")
        print(f"{'='*60}")
        run_event(df, atr, account_size, label)