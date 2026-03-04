"""
Composite scoring, ranking, and arbitrage detection.

Core formula: Beauty-Per-Dollar = Beauty Score / Cost Index
Higher = more natural beauty per dollar spent.
"""

import numpy as np
import pandas as pd

from src.constants import MIN_POPULATION, STATE_FIPS_TO_NAME


def compute_arbitrage_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the final beauty-per-dollar arbitrage score and rank all counties."""
    print("\n--- Computing Arbitrage Scores ---")

    # Filter out very small counties (unreliable data)
    before = len(df)
    df = df[df["population"] >= MIN_POPULATION].copy()
    print(f"  Filtered {before - len(df)} counties below {MIN_POPULATION} population")

    # Filter out counties with missing critical data
    df = df.dropna(subset=["beauty_score", "median_home_value"]).copy()
    df = df[df["median_home_value"] > 0].copy()

    # --- Beauty-Per-Dollar Score ---
    # Normalize cost to avoid division issues: use percentile rank inverted
    # Low cost = high score (we want cheap places)
    df["cost_percentile"] = df["median_home_value"].rank(pct=True)
    df["cost_advantage"] = (1 - df["cost_percentile"]) * 100  # 100 = cheapest, 0 = most expensive

    # The arbitrage score: beauty * cost_advantage
    # This rewards places that are BOTH beautiful AND cheap
    df["arbitrage_score"] = (df["beauty_score"] * df["cost_advantage"]) / 100

    # Alternative metric: raw beauty per $100k of home value
    df["beauty_per_100k"] = df["beauty_score"] / (df["median_home_value"] / 100_000)

    # Farmland arbitrage: beauty per $1000/acre
    df["beauty_per_1k_acre"] = df["beauty_score"] / (df["farmland_value_per_acre"] / 1000)

    # --- Rankings ---
    df["rank_arbitrage"] = df["arbitrage_score"].rank(ascending=False, method="min").astype(int)
    df["rank_beauty"] = df["beauty_score"].rank(ascending=False, method="min").astype(int)
    df["rank_cost"] = df["median_home_value"].rank(ascending=True, method="min").astype(int)
    df["rank_beauty_per_100k"] = df["beauty_per_100k"].rank(ascending=False, method="min").astype(int)

    # Add state name
    df["state_name"] = df["state_fips"].map(STATE_FIPS_TO_NAME)

    # Sort by arbitrage score
    df = df.sort_values("arbitrage_score", ascending=False).reset_index(drop=True)

    print(f"  Scored {len(df)} counties")
    print(f"  Top arbitrage score: {df['arbitrage_score'].iloc[0]:.1f}")
    print(f"  Median arbitrage score: {df['arbitrage_score'].median():.1f}")

    return df


def find_efficient_frontier(df: pd.DataFrame, n_points: int = 50) -> pd.DataFrame:
    """Find counties on the efficient frontier (maximum beauty for each cost level).

    These are the Pareto-optimal counties: no other county offers more beauty
    at the same or lower cost.
    """
    sorted_df = df.sort_values("median_home_value").copy()
    frontier = []
    max_beauty = -1

    for _, row in sorted_df.iterrows():
        if row["beauty_score"] > max_beauty:
            max_beauty = row["beauty_score"]
            frontier.append(row)

    frontier_df = pd.DataFrame(frontier)
    return frontier_df


def best_per_state(df: pd.DataFrame) -> pd.DataFrame:
    """Find the best arbitrage county in each state."""
    return (
        df.sort_values("arbitrage_score", ascending=False)
        .groupby("state_fips")
        .first()
        .reset_index()
        .sort_values("arbitrage_score", ascending=False)
    )


def classify_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """Classify counties into tiers based on arbitrage score.

    Tier 1 (Elite):  Top 2% — extreme arbitrage opportunities
    Tier 2 (Strong): Top 10% — strong value for beauty
    Tier 3 (Good):   Top 25% — above average
    Tier 4 (Average): 25-75th percentile
    Tier 5 (Poor):   Bottom 25% — overpriced relative to beauty
    """
    pcts = df["arbitrage_score"].rank(pct=True)
    conditions = [
        pcts >= 0.98,
        pcts >= 0.90,
        pcts >= 0.75,
        pcts >= 0.25,
        pcts < 0.25,
    ]
    labels = ["Tier 1 (Elite)", "Tier 2 (Strong)", "Tier 3 (Good)",
              "Tier 4 (Average)", "Tier 5 (Poor)"]
    df["tier"] = np.select(conditions, labels, default="Tier 4 (Average)")
    return df
