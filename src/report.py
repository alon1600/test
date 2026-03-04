"""
Generate comprehensive analysis reports.

Outputs:
1. Full ranked CSV
2. Top 50 detailed report (text)
3. Best-per-state analysis
4. Efficient frontier
5. Deep dive on top 10
"""

import os
import pandas as pd
import numpy as np

from src.constants import OUTPUT_DIR, BEAUTY_WEIGHTS, STATE_FIPS_TO_NAME
from src.scoring import find_efficient_frontier, best_per_state, classify_tiers


def generate_all_reports(df: pd.DataFrame):
    """Generate all analysis output files."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n=== GENERATING REPORTS ===\n")

    df = classify_tiers(df)

    _save_full_rankings(df)
    _print_top_50(df)
    _print_best_per_state(df)
    _print_efficient_frontier(df)
    _print_deep_dive_top_10(df)
    _print_tier_summary(df)
    _print_arbitrage_frontier_ascii(df)
    _save_summary_report(df)

    print(f"\nAll reports saved to {OUTPUT_DIR}/")


def _save_full_rankings(df: pd.DataFrame):
    """Save complete ranked dataset to CSV."""
    cols = [
        "rank_arbitrage", "county_name", "state_name", "fips",
        "arbitrage_score", "beauty_score", "cost_advantage",
        "median_home_value", "farmland_value_per_acre",
        "beauty_per_100k", "beauty_per_1k_acre",
        "topographic_variation", "water_density", "natural_land_cover",
        "protected_land", "air_quality", "climate", "biodiversity",
        "population", "tier",
    ]
    existing_cols = [c for c in cols if c in df.columns]
    out = df[existing_cols].copy()
    path = os.path.join(OUTPUT_DIR, "full_rankings.csv")
    out.to_csv(path, index=False)
    print(f"  Saved full rankings ({len(out)} counties) -> {path}")


def _print_top_50(df: pd.DataFrame):
    """Print and save the top 50 arbitrage opportunities."""
    top = df.head(50)

    lines = []
    lines.append("=" * 90)
    lines.append("TOP 50 LOCATION ARBITRAGE OPPORTUNITIES")
    lines.append("Ranked by Beauty-Per-Dollar Score (higher = more beauty per dollar)")
    lines.append("=" * 90)
    lines.append("")
    lines.append(f"{'Rank':<6}{'County':<35}{'State':<15}{'Arb Score':>10}{'Beauty':>8}"
                 f"{'Home $':>12}{'$/Acre':>10}")
    lines.append("-" * 90)

    for _, row in top.iterrows():
        lines.append(
            f"{int(row['rank_arbitrage']):<6}"
            f"{str(row['county_name'])[:33]:<35}"
            f"{str(row.get('state_name', ''))[:13]:<15}"
            f"{row['arbitrage_score']:>10.1f}"
            f"{row['beauty_score']:>8.1f}"
            f"${row['median_home_value']:>10,.0f}"
            f"${row['farmland_value_per_acre']:>9,.0f}"
        )

    text = "\n".join(lines)
    print(text)

    path = os.path.join(OUTPUT_DIR, "top_50_arbitrage.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"\n  Saved -> {path}")


def _print_best_per_state(df: pd.DataFrame):
    """Print the #1 arbitrage county in each state."""
    bps = best_per_state(df)

    lines = []
    lines.append("")
    lines.append("=" * 90)
    lines.append("BEST ARBITRAGE COUNTY IN EACH STATE")
    lines.append("=" * 90)
    lines.append("")
    lines.append(f"{'State':<20}{'County':<35}{'Arb Score':>10}{'Beauty':>8}{'Home $':>12}")
    lines.append("-" * 90)

    for _, row in bps.iterrows():
        state = STATE_FIPS_TO_NAME.get(row["state_fips"], row["state_fips"])
        lines.append(
            f"{state[:18]:<20}"
            f"{str(row['county_name'])[:33]:<35}"
            f"{row['arbitrage_score']:>10.1f}"
            f"{row['beauty_score']:>8.1f}"
            f"${row['median_home_value']:>10,.0f}"
        )

    text = "\n".join(lines)
    print(text)

    path = os.path.join(OUTPUT_DIR, "best_per_state.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"\n  Saved -> {path}")


def _print_efficient_frontier(df: pd.DataFrame):
    """Print Pareto-optimal counties (max beauty at each price level)."""
    frontier = find_efficient_frontier(df)

    lines = []
    lines.append("")
    lines.append("=" * 90)
    lines.append("EFFICIENT FRONTIER: Maximum Beauty at Each Price Level")
    lines.append("These counties offer the most beauty for their cost — no other")
    lines.append("county offers more beauty at the same or lower price.")
    lines.append("=" * 90)
    lines.append("")
    lines.append(f"{'County':<35}{'State':<15}{'Beauty':>8}{'Home $':>12}{'B/$100k':>10}")
    lines.append("-" * 85)

    for _, row in frontier.iterrows():
        lines.append(
            f"{str(row['county_name'])[:33]:<35}"
            f"{str(row.get('state_name', ''))[:13]:<15}"
            f"{row['beauty_score']:>8.1f}"
            f"${row['median_home_value']:>10,.0f}"
            f"{row['beauty_per_100k']:>10.1f}"
        )

    text = "\n".join(lines)
    print(text)

    path = os.path.join(OUTPUT_DIR, "efficient_frontier.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"\n  Saved -> {path}")


def _print_deep_dive_top_10(df: pd.DataFrame):
    """Detailed breakdown of the top 10 arbitrage opportunities."""
    top10 = df.head(10)
    beauty_metrics = list(BEAUTY_WEIGHTS.keys())

    lines = []
    lines.append("")
    lines.append("=" * 90)
    lines.append("DEEP DIVE: TOP 10 ARBITRAGE OPPORTUNITIES")
    lines.append("=" * 90)

    for i, (_, row) in enumerate(top10.iterrows(), 1):
        lines.append("")
        lines.append(f"--- #{i}: {row['county_name']}, {row.get('state_name', '')} ---")
        lines.append(f"  FIPS: {row['fips']}")
        lines.append(f"  Population: {row['population']:,.0f}")
        lines.append("")
        lines.append(f"  ARBITRAGE SCORE:   {row['arbitrage_score']:.1f}")
        lines.append(f"  Beauty Score:      {row['beauty_score']:.1f} (rank #{int(row['rank_beauty'])})")
        lines.append(f"  Cost Advantage:    {row['cost_advantage']:.1f}")
        lines.append("")
        lines.append(f"  COST BREAKDOWN:")
        lines.append(f"    Median Home Value:     ${row['median_home_value']:>12,.0f}  (rank #{int(row['rank_cost'])})")
        lines.append(f"    Farmland $/Acre:       ${row['farmland_value_per_acre']:>12,.0f}")
        if "estimated_annual_cost" in row.index:
            lines.append(f"    Est. Annual Cost:      ${row['estimated_annual_cost']:>12,.0f}")
        lines.append(f"    Beauty per $100k:      {row['beauty_per_100k']:>12.1f}")
        lines.append("")
        lines.append(f"  BEAUTY BREAKDOWN (normalized 0-100):")
        for metric in beauty_metrics:
            weight = BEAUTY_WEIGHTS[metric]
            val = row.get(metric, 0)
            bar = "#" * int(val / 2)
            lines.append(f"    {metric:<25} {val:>5.1f}  [{bar:<50}] (wt: {weight:.0%})")
        lines.append("")
        # Strengths and weaknesses
        scores = {m: row.get(m, 0) for m in beauty_metrics}
        best = max(scores, key=scores.get)
        worst = min(scores, key=scores.get)
        lines.append(f"  TOP STRENGTH:  {best} ({scores[best]:.0f}/100)")
        lines.append(f"  TOP WEAKNESS:  {worst} ({scores[worst]:.0f}/100)")

    text = "\n".join(lines)
    print(text)

    path = os.path.join(OUTPUT_DIR, "top_10_deep_dive.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"\n  Saved -> {path}")


def _print_tier_summary(df: pd.DataFrame):
    """Summary statistics by tier."""
    lines = []
    lines.append("")
    lines.append("=" * 90)
    lines.append("TIER SUMMARY")
    lines.append("=" * 90)
    lines.append("")

    tier_order = ["Tier 1 (Elite)", "Tier 2 (Strong)", "Tier 3 (Good)",
                  "Tier 4 (Average)", "Tier 5 (Poor)"]

    lines.append(f"{'Tier':<20}{'Count':>8}{'Avg Arb':>10}{'Avg Beauty':>12}"
                 f"{'Avg Home $':>14}{'Avg $/Acre':>12}")
    lines.append("-" * 80)

    for tier in tier_order:
        t = df[df["tier"] == tier]
        if len(t) == 0:
            continue
        lines.append(
            f"{tier:<20}"
            f"{len(t):>8}"
            f"{t['arbitrage_score'].mean():>10.1f}"
            f"{t['beauty_score'].mean():>12.1f}"
            f"${t['median_home_value'].mean():>12,.0f}"
            f"${t['farmland_value_per_acre'].mean():>11,.0f}"
        )

    text = "\n".join(lines)
    print(text)

    path = os.path.join(OUTPUT_DIR, "tier_summary.txt")
    with open(path, "w") as f:
        f.write(text)


def _print_arbitrage_frontier_ascii(df: pd.DataFrame):
    """ASCII scatter plot of Beauty vs Cost with frontier highlighted."""
    lines = []
    lines.append("")
    lines.append("=" * 72)
    lines.append("BEAUTY vs COST SCATTER (ASCII)")
    lines.append("X-axis: Median Home Value (→ more expensive)")
    lines.append("Y-axis: Beauty Score (↑ more beautiful)")
    lines.append("* = Tier 1 (Elite)   + = Tier 2   . = Other")
    lines.append("=" * 72)
    lines.append("")

    width, height = 68, 30
    grid = [[" " for _ in range(width)] for _ in range(height)]

    min_cost = df["median_home_value"].quantile(0.02)
    max_cost = df["median_home_value"].quantile(0.98)
    min_beauty = df["beauty_score"].quantile(0.02)
    max_beauty = df["beauty_score"].quantile(0.98)

    cost_range = max_cost - min_cost
    beauty_range = max_beauty - min_beauty

    if cost_range <= 0 or beauty_range <= 0:
        lines.append("  [Insufficient data range for scatter plot]")
    else:
        for _, row in df.iterrows():
            x = int((row["median_home_value"] - min_cost) / cost_range * (width - 1))
            y = int((row["beauty_score"] - min_beauty) / beauty_range * (height - 1))
            x = max(0, min(width - 1, x))
            y = max(0, min(height - 1, y))

            if row.get("tier") == "Tier 1 (Elite)":
                grid[height - 1 - y][x] = "*"
            elif row.get("tier") == "Tier 2 (Strong)":
                if grid[height - 1 - y][x] == " ":
                    grid[height - 1 - y][x] = "+"
            else:
                if grid[height - 1 - y][x] == " ":
                    grid[height - 1 - y][x] = "."

        for row_idx, row in enumerate(grid):
            if row_idx == 0:
                label = f"{max_beauty:.0f}"
            elif row_idx == height - 1:
                label = f"{min_beauty:.0f}"
            else:
                label = ""
            lines.append(f"  {label:>5} |{''.join(row)}|")

        lines.append(f"        +{'-' * width}+")
        lines.append(f"        ${min_cost/1000:.0f}k{' ' * (width - 12)}${max_cost/1000:.0f}k")
        lines.append(f"        {'Median Home Value ($)':^{width}}")

    # The sweet spot annotation
    lines.append("")
    lines.append("  SWEET SPOT: Upper-left corner = high beauty, low cost")
    lines.append("  Counties marked * are Tier 1 (Elite) arbitrage opportunities")

    text = "\n".join(lines)
    print(text)

    path = os.path.join(OUTPUT_DIR, "scatter_plot.txt")
    with open(path, "w") as f:
        f.write(text)


def _save_summary_report(df: pd.DataFrame):
    """Save a comprehensive summary report."""
    lines = []
    lines.append("=" * 90)
    lines.append("LOCATION ARBITRAGE ANALYSIS — EXECUTIVE SUMMARY")
    lines.append("Finding the Most Natural Beauty Per Dollar in US Real Estate")
    lines.append("=" * 90)
    lines.append("")
    lines.append(f"Counties analyzed: {len(df):,}")
    lines.append(f"Minimum population threshold: {df['population'].min():,.0f}")
    lines.append("")
    lines.append("METHODOLOGY:")
    lines.append("  Beauty Score: Weighted composite of 7 objective metrics (0-100)")
    lines.append("    - Topographic variation (20%): Mountains, elevation range")
    lines.append("    - Natural land cover (20%): Forest, wetland, natural areas")
    lines.append("    - Water features (15%): Lakes, rivers, coastline density")
    lines.append("    - Protected land (15%): National parks, wilderness areas")
    lines.append("    - Air quality (10%): EPA air quality index (inverted)")
    lines.append("    - Climate (10%): Sunshine, temperature moderation")
    lines.append("    - Biodiversity (10%): Species richness")
    lines.append("")
    lines.append("  Arbitrage Score = Beauty Score x Cost Advantage")
    lines.append("  Cost Advantage = 100 - cost percentile rank")
    lines.append("  Higher arbitrage score = more beauty per dollar")
    lines.append("")
    lines.append("KEY FINDINGS:")
    lines.append("")

    # Top 5
    lines.append("  TOP 5 ARBITRAGE OPPORTUNITIES:")
    for i, (_, row) in enumerate(df.head(5).iterrows(), 1):
        lines.append(f"    {i}. {row['county_name']}, {row.get('state_name', '')}")
        lines.append(f"       Arbitrage: {row['arbitrage_score']:.1f} | "
                     f"Beauty: {row['beauty_score']:.1f} | "
                     f"Home: ${row['median_home_value']:,.0f}")

    lines.append("")

    # State-level insights
    state_avg = df.groupby("state_name").agg({
        "arbitrage_score": "mean",
        "beauty_score": "mean",
        "median_home_value": "median",
    }).sort_values("arbitrage_score", ascending=False)

    lines.append("  TOP 5 STATES BY AVERAGE ARBITRAGE SCORE:")
    for i, (state, row) in enumerate(state_avg.head(5).iterrows(), 1):
        lines.append(f"    {i}. {state}: avg arb={row['arbitrage_score']:.1f}, "
                     f"avg beauty={row['beauty_score']:.1f}, "
                     f"median home=${row['median_home_value']:,.0f}")

    lines.append("")

    # Worst value (most overpriced for beauty)
    lines.append("  MOST OVERPRICED FOR BEAUTY (worst arbitrage):")
    worst = df.tail(5).iloc[::-1]
    for i, (_, row) in enumerate(worst.iterrows(), 1):
        lines.append(f"    {i}. {row['county_name']}, {row.get('state_name', '')}")
        lines.append(f"       Arbitrage: {row['arbitrage_score']:.1f} | "
                     f"Beauty: {row['beauty_score']:.1f} | "
                     f"Home: ${row['median_home_value']:,.0f}")

    lines.append("")
    lines.append("  See output/ directory for detailed reports:")
    lines.append("    - full_rankings.csv: Complete dataset with all scores")
    lines.append("    - top_50_arbitrage.txt: Top 50 opportunities")
    lines.append("    - best_per_state.txt: #1 county in each state")
    lines.append("    - efficient_frontier.txt: Pareto-optimal counties")
    lines.append("    - top_10_deep_dive.txt: Detailed top 10 breakdowns")
    lines.append("    - tier_summary.txt: Summary by tier")
    lines.append("    - scatter_plot.txt: ASCII beauty vs cost plot")

    text = "\n".join(lines)

    path = os.path.join(OUTPUT_DIR, "summary_report.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"\n  Saved executive summary -> {path}")
