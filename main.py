#!/usr/bin/env python3
"""
Location Arbitrage Analysis
============================
Find US counties with the most natural beauty per dollar of real estate cost.

Usage:
    python main.py                    # Full analysis with real data attempts
    python main.py --offline          # Use only synthetic/cached data (no network)
    python main.py --clear-cache      # Clear all cached data and re-fetch
    python main.py --weights          # Show current beauty metric weights
    python main.py --top N            # Only show top N results (default: 50)
    python main.py --state XX         # Filter to a specific state (2-letter code)
    python main.py --min-pop N        # Minimum population filter (default: 1000)

Data sources:
    - Census ACS API (median home values, population)
    - Zillow ZHVI (single-family home values)
    - EPA annual AQI (air quality by county)
    - USDA NASS (farmland values by state)
    - USGS/NLCD-derived (land cover, topography, water features)
    - PAD-US derived (protected lands)
    - NOAA-derived (climate normals)
"""

import argparse
import os
import shutil
import sys

from src.constants import DATA_DIR, OUTPUT_DIR, BEAUTY_WEIGHTS, MIN_POPULATION
from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Location Arbitrage Analysis: Find the most natural beauty per dollar in US real estate."
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Skip real data fetching, use only cached/synthetic data"
    )
    parser.add_argument(
        "--clear-cache", action="store_true",
        help="Clear all cached data before running"
    )
    parser.add_argument(
        "--weights", action="store_true",
        help="Print current beauty metric weights and exit"
    )
    parser.add_argument(
        "--top", type=int, default=50,
        help="Number of top results to display (default: 50)"
    )
    parser.add_argument(
        "--state", type=str, default=None,
        help="Filter to a specific state (2-letter code, e.g., CO)"
    )
    parser.add_argument(
        "--min-pop", type=int, default=MIN_POPULATION,
        help=f"Minimum county population to include (default: {MIN_POPULATION})"
    )
    parser.add_argument(
        "--fetch-all", action="store_true",
        help="Also fetch Redfin and FHFA data (large downloads)"
    )

    args = parser.parse_args()

    if args.weights:
        print("\nBeauty Metric Weights:")
        print("-" * 40)
        for metric, weight in sorted(BEAUTY_WEIGHTS.items(), key=lambda x: -x[1]):
            bar = "#" * int(weight * 50)
            print(f"  {metric:<25} {weight:>5.0%}  {bar}")
        print(f"\n  Total: {sum(BEAUTY_WEIGHTS.values()):.0%}")
        return

    if args.clear_cache:
        for d in [DATA_DIR, OUTPUT_DIR]:
            if os.path.exists(d):
                shutil.rmtree(d)
                print(f"  Cleared {d}/")

    # Override min population if specified
    if args.min_pop != MIN_POPULATION:
        import src.constants
        src.constants.MIN_POPULATION = args.min_pop

    # Run the pipeline
    df = run_pipeline(
        use_real_data=not args.offline,
        fetch_all=args.fetch_all,
    )

    # State filter (post-pipeline)
    if args.state:
        state_code = args.state.upper()
        from src.constants import STATE_FIPS_TO_NAME
        fips_match = [k for k, v in STATE_FIPS_TO_NAME.items()
                      if v.upper().startswith(state_code) or k == state_code]
        if not fips_match:
            # Try 2-letter state abbreviation
            state_abbrevs = {
                "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06",
                "CO": "08", "CT": "09", "DE": "10", "DC": "11", "FL": "12",
                "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18",
                "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23",
                "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28",
                "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
                "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38",
                "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44",
                "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49",
                "VT": "50", "VA": "51", "WA": "53", "WV": "54", "WI": "55",
                "WY": "56",
            }
            fips = state_abbrevs.get(state_code)
            if fips:
                fips_match = [fips]

        if fips_match:
            state_df = df[df["state_fips"].isin(fips_match)]
            print(f"\n\n{'='*70}")
            print(f"FILTERED TO STATE: {STATE_FIPS_TO_NAME.get(fips_match[0], state_code)}")
            print(f"{'='*70}")
            print(f"\n{'Rank':<6}{'County':<35}{'Arb Score':>10}{'Beauty':>8}{'Home $':>12}")
            print("-" * 75)
            for _, row in state_df.head(args.top).iterrows():
                print(
                    f"{int(row['rank_arbitrage']):<6}"
                    f"{str(row['county_name'])[:33]:<35}"
                    f"{row['arbitrage_score']:>10.1f}"
                    f"{row['beauty_score']:>8.1f}"
                    f"${row['median_home_value']:>10,.0f}"
                )
        else:
            print(f"\n  State '{args.state}' not found.")

    print(f"\nDone. Full results in {OUTPUT_DIR}/")
    print(f"  - full_rankings.csv     ({len(df)} counties)")
    print(f"  - summary_report.txt    (executive summary)")
    print(f"  - top_50_arbitrage.txt  (top opportunities)")
    print(f"  - top_10_deep_dive.txt  (detailed breakdowns)")
    print(f"  - best_per_state.txt    (#1 county per state)")
    print(f"  - efficient_frontier.txt")
    print(f"  - scatter_plot.txt")


if __name__ == "__main__":
    main()
