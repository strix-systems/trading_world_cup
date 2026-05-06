import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from calculate_atr import calculate_atr

# Simple_simulation.py
# How many accounts do you need for a 95% chance of winning?

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = "eurusd_m15_2025.parquet"
ATR_PERIOD  = 14          # candles for ATR calculation
RR          = 2.5         # risk:reward (2.5x risk = 250% return on full account)
N_SIMS      = 10_000      # Monte Carlo iterations per account count
TARGET_PROB = 0.95        # target probability of at least one winner
RANDOM_SEED = 42


def load_data(path: str) -> pd.DataFrame:
    """Load EURUSD 15m parquet and return clean OHLC dataframe."""
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[["open", "high", "low", "close"]].dropna()
    return df


def precompute_trade_outcomes(df: pd.DataFrame, atr: pd.Series) -> tuple:
    """
    Pre-simulate every valid entry index for both long and short directions.
    Returns (valid_indices, outcomes) where outcomes has shape (n_valid, 2):
      - axis 0 = each valid entry index
      - axis 1 = [long_result, short_result]

    Doing this once upfront means the Monte Carlo loop only does array lookups,
    not candle-by-candle walks, which is the main speedup.
    """
    highs  = df["high"].values
    lows   = df["low"].values
    opens  = df["open"].values
    atrs   = atr.values
    n      = len(df)

    valid_mask = ~np.isnan(atrs)
    valid_mask[:ATR_PERIOD] = False
    valid_mask[-1] = False  # need at least one forward candle
    valid_indices = np.where(valid_mask)[0]

    results = np.zeros((len(valid_indices), 2), dtype=bool)

    for col, direction in enumerate([1, -1]):
        for row, idx in enumerate(valid_indices):
            entry = opens[idx]
            atr_v = atrs[idx]
            stop_loss   = entry - direction * atr_v
            take_profit = entry + direction * RR * atr_v

            hit_tp = False
            for i in range(idx + 1, n):
                h, l = highs[i], lows[i]
                if direction == 1:
                    if l <= stop_loss:   break
                    if h >= take_profit: hit_tp = True; break
                else:
                    if h >= stop_loss:   break
                    if l <= take_profit: hit_tp = True; break

            results[row, col] = hit_tp

    return valid_indices, results


def find_num_accounts_needed(valid_indices: np.ndarray, outcomes: np.ndarray) -> dict:
    """
    For increasing numbers of accounts (1, 2, 3, ...),
    draw N_SIMS random entries and directions, look up pre-computed outcomes,
    and estimate P(at least one win). Stop when probability >= TARGET_PROB.
    """
    np.random.seed(RANDOM_SEED)
    n_valid = len(valid_indices)
    results = {}

    for n_accounts in range(1, 51):
        # draw all entry/direction choices at once: shape (N_SIMS, n_accounts)
        entry_draws     = np.random.randint(0, n_valid, size=(N_SIMS, n_accounts))
        direction_draws = np.random.randint(0, 2,       size=(N_SIMS, n_accounts))

        # look up pre-computed results: shape (N_SIMS, n_accounts)
        trade_results = outcomes[entry_draws, direction_draws]

        # at least one win per simulation
        prob = trade_results.any(axis=1).mean()

        results[n_accounts] = prob
        print(f"Accounts: {n_accounts:2d} | P(at least one win): {prob:.3f}")

        if prob >= TARGET_PROB:
            n_losers               = n_accounts - 1
            winning_account_profit = 5_000 * RR
            total_losses           = n_losers * 5_000
            net_cost               = total_losses - winning_account_profit
            print(f"\n✓ {n_accounts} accounts needed for {TARGET_PROB*100:.0f}% probability")
            print(f"  Total capital deployed:               ${n_accounts * 5_000:,.0f}")
            print(f"  Losses on failed accounts:            ${total_losses:,.0f}")
            print(f"  Profit on winning account:            ${winning_account_profit:,.0f}")
            print(f"  Net cost:                             ${net_cost:,.0f}")
            break

    return results


def plot_results(results: dict) -> None:
    """Number of accounts vs. win probability, with 95% threshold line."""
    accounts = list(results.keys())
    probs    = list(results.values())

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.tick_params(colors="white", labelsize=12)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a2a")
    ax.grid(True, color="#2a2a2a", linewidth=0.7)

    ax.plot(accounts, probs, color="#FCD712", linewidth=2.5, marker="o", markersize=6)
    ax.axhline(TARGET_PROB, color="#ef5350", linewidth=1.5, linestyle="--")

    ax.set_xlabel("Number of Accounts", fontsize=16, labelpad=15)
    ax.set_ylabel("Win Probability", fontsize=16, labelpad=15)
    ax.set_title("Chance at least 1 account hits 250%",
                 fontsize=18, pad=15)

    # y-axis ticks: drop 100%, add 95%
    base_ticks = [t for t in ax.get_yticks() if 0 <= t < 1.0]
    ax.set_yticks(sorted(set(base_ticks + [TARGET_PROB])))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda y, _: "95%" if abs(y - TARGET_PROB) < 1e-9 else f"{y:.0%}"
    ))

    plt.tight_layout()
    plt.savefig("results.png", dpi=150, bbox_inches="tight", facecolor='black')
    plt.show()


if __name__ == "__main__":
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df):,} candles from {df.index[0]} to {df.index[-1]}\n")

    print("Computing ATR...")
    atr = calculate_atr(df)

    print("Pre-computing all trade outcomes...")
    valid_indices, outcomes = precompute_trade_outcomes(df, atr)
    print(f"Valid entry points: {len(valid_indices):,}\n")

    print(f"Running simulation (RR={RR}, target={TARGET_PROB*100:.0f}% probability)...\n")
    results = find_num_accounts_needed(valid_indices, outcomes)

    plot_results(results)