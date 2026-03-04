"""
Main data pipeline: fetch, merge, score, rank, report.

Attempts real data first, falls back to synthetic where needed.
"""

import os
import pandas as pd

from src.constants import DATA_DIR, OUTPUT_DIR
from src.census_data import fetch_acs_county_data
from src.beauty_metrics import compute_all_beauty_scores
from src.cost_data import enrich_with_cost_data
from src.scoring import compute_arbitrage_scores
from src.report import generate_all_reports
from src.real_data_fetchers import fetch_all_real_data


def run_pipeline(use_real_data: bool = True, fetch_all: bool = False) -> pd.DataFrame:
    """Execute the full location arbitrage analysis pipeline.

    Args:
        use_real_data: If True, attempt to fetch from real APIs before falling back.
        fetch_all: If True, also fetch Redfin (large) and FHFA data.

    Returns:
        Final scored and ranked DataFrame.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("LOCATION ARBITRAGE ANALYSIS PIPELINE")
    print("Finding the most natural beauty per dollar in US real estate")
    print("=" * 70)

    # Step 1: Get base county data (Census ACS)
    print("\n[1/5] Fetching county base data...")
    counties = fetch_acs_county_data()
    print(f"  Base counties: {len(counties)}")

    # Step 2: Try to enrich with real market data
    if use_real_data:
        print("\n[2/5] Attempting real data source enrichment...")
        real_data = fetch_all_real_data()
        counties = _merge_real_data(counties, real_data)
    else:
        print("\n[2/5] Skipping real data (--no-real-data flag)")

    # Step 3: Compute beauty scores
    print("\n[3/5] Computing beauty metrics...")
    beauty = compute_all_beauty_scores(counties)

    # Merge beauty scores into main dataframe
    beauty_cols = [c for c in beauty.columns if c not in counties.columns or c == "fips"]
    df = counties.merge(beauty[beauty_cols], on="fips", how="left")

    # Step 4: Enrich with cost data
    print("\n[4/5] Computing cost metrics...")
    df = enrich_with_cost_data(df)

    # Step 5: Score, rank, and report
    print("\n[5/5] Scoring and generating reports...")
    df = compute_arbitrage_scores(df)
    generate_all_reports(df)

    return df


def _merge_real_data(counties: pd.DataFrame, real_data: dict) -> pd.DataFrame:
    """Merge real data sources into the county DataFrame.

    Real data takes priority over synthetic estimates.
    """
    df = counties.copy()

    # Census ACS real data
    census = real_data.get("census")
    if census is not None and "census_median_home_value" in census.columns:
        print("  Merging real Census ACS home values...")
        merged = df.merge(
            census[["fips", "census_median_home_value"]],
            on="fips", how="left"
        )
        # Overwrite synthetic with real where available
        mask = merged["census_median_home_value"].notna()
        merged.loc[mask, "median_home_value"] = merged.loc[mask, "census_median_home_value"]
        df = merged.drop(columns=["census_median_home_value"])
        print(f"    Updated {mask.sum()} counties with real Census values")

    # Zillow ZHVI
    zillow = real_data.get("zillow")
    if zillow is not None and "zillow_zhvi" in zillow.columns:
        print("  Merging Zillow ZHVI data...")
        merged = df.merge(
            zillow[["fips", "zillow_zhvi"]],
            on="fips", how="left"
        )
        # Use Zillow where available and Census is missing
        mask = merged["zillow_zhvi"].notna()
        # Zillow is often more current, but Census is broader.
        # Use Zillow as a secondary fill.
        no_home_val = merged["median_home_value"].isna() | (merged["median_home_value"] <= 0)
        fill_mask = mask & no_home_val
        merged.loc[fill_mask, "median_home_value"] = merged.loc[fill_mask, "zillow_zhvi"]
        # Also store Zillow value as separate column for reference
        df = merged.rename(columns={"zillow_zhvi": "zillow_home_value"})
        print(f"    Zillow data available for {mask.sum()} counties, filled {fill_mask.sum()} gaps")

    return df
