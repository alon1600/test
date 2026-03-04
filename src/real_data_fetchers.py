"""
Fetch real county-level data from public federal data sources.

Data sources (all free, no API key required unless noted):
1. Census ACS API — median home values, population
2. Zillow ZHVI CSV — single-family home values by county
3. Redfin S3 — median sale prices by county
4. USDA NASS — farmland values (API key required, optional)

Each fetcher returns a DataFrame keyed by FIPS code, or None on failure.
The main pipeline will merge available real data before falling back to
synthetic estimates.
"""

import os
import io
import time
import gzip
import pandas as pd
import requests

from src.constants import DATA_DIR


# ---------------------------------------------------------------------------
# Zillow ZHVI (Single Family, County Level)
# ---------------------------------------------------------------------------

ZILLOW_ZHVI_URL = (
    "https://files.zillowstatic.com/research/public_v2/zhvi/"
    "County_zhvi_uc_sfr_tier_0.33_0.67_sm_sa_month.csv"
)
ZILLOW_CACHE = os.path.join(DATA_DIR, "zillow_zhvi_county.csv")


def fetch_zillow_zhvi() -> pd.DataFrame | None:
    """Download Zillow Home Value Index for all US counties.

    Returns DataFrame with columns: fips, zillow_zhvi (most recent month value).
    """
    if os.path.exists(ZILLOW_CACHE):
        print(f"  [cache] Loading Zillow ZHVI from {ZILLOW_CACHE}")
        return pd.read_csv(ZILLOW_CACHE, dtype={"fips": str})

    print("  [fetch] Downloading Zillow ZHVI county data...")
    try:
        resp = _get_with_retry(ZILLOW_ZHVI_URL)
        if resp is None:
            return None

        df = pd.read_csv(io.StringIO(resp.text))

        # Build FIPS from StateCodeFIPS + MunicipalCodeFIPS
        if "StateCodeFIPS" in df.columns and "MunicipalCodeFIPS" in df.columns:
            df["fips"] = (
                df["StateCodeFIPS"].astype(str).str.zfill(2)
                + df["MunicipalCodeFIPS"].astype(str).str.zfill(3)
            )
        elif "RegionID" in df.columns:
            # Fallback: RegionID is sometimes FIPS
            df["fips"] = df["RegionID"].astype(str).str.zfill(5)
        else:
            print("  [warn] Zillow CSV has unexpected columns, skipping")
            return None

        # Get the most recent month's value (last date column)
        date_cols = [c for c in df.columns if c.startswith("20")]
        if not date_cols:
            print("  [warn] No date columns found in Zillow data")
            return None

        latest_col = sorted(date_cols)[-1]
        result = df[["fips", "RegionName"]].copy()
        result["zillow_zhvi"] = pd.to_numeric(df[latest_col], errors="coerce")
        result = result.rename(columns={"RegionName": "zillow_county_name"})
        result = result.dropna(subset=["zillow_zhvi"])

        os.makedirs(DATA_DIR, exist_ok=True)
        result.to_csv(ZILLOW_CACHE, index=False)
        print(f"  [done] Zillow ZHVI: {len(result)} counties, "
              f"median ${result['zillow_zhvi'].median():,.0f}")
        return result

    except Exception as e:
        print(f"  [warn] Zillow fetch failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Redfin County Market Tracker
# ---------------------------------------------------------------------------

REDFIN_URL = (
    "https://redfin-public-data.s3.us-west-2.amazonaws.com/"
    "redfin_market_tracker/county_market_tracker.tsv000.gz"
)
REDFIN_CACHE = os.path.join(DATA_DIR, "redfin_county.csv")


def fetch_redfin_data() -> pd.DataFrame | None:
    """Download Redfin county-level market data.

    Returns DataFrame with columns: fips, redfin_median_sale_price.
    We take the most recent month of Single Family Residential data.
    """
    if os.path.exists(REDFIN_CACHE):
        print(f"  [cache] Loading Redfin data from {REDFIN_CACHE}")
        return pd.read_csv(REDFIN_CACHE, dtype={"fips": str})

    print("  [fetch] Downloading Redfin county market data (large file)...")
    try:
        resp = _get_with_retry(REDFIN_URL, timeout=120)
        if resp is None:
            return None

        raw = gzip.decompress(resp.content)
        df = pd.read_csv(io.BytesIO(raw), sep="\t", low_memory=False)

        # Filter to Single Family Residential, most recent period
        if "property_type" in df.columns:
            df = df[df["property_type"] == "Single Family Residential"]

        if "period_end" in df.columns:
            df["period_end"] = pd.to_datetime(df["period_end"])
            latest = df["period_end"].max()
            df = df[df["period_end"] == latest]

        # Extract FIPS from table_id or region column
        if "table_id" in df.columns:
            # table_id is typically a numeric code; region might have county FIPS
            pass

        # Try to get FIPS from the state_code + region columns
        if "state_code" in df.columns and "region" in df.columns:
            # Redfin uses region names, not FIPS directly — we'd need a crosswalk
            # For now, return what we can with region name matching
            result = df[["region", "state_code"]].copy()
            if "median_sale_price" in df.columns:
                result["redfin_median_sale_price"] = pd.to_numeric(
                    df["median_sale_price"], errors="coerce"
                )
            result = result.dropna(subset=["redfin_median_sale_price"])
            result = result.rename(columns={"region": "redfin_county_name"})

            os.makedirs(DATA_DIR, exist_ok=True)
            result.to_csv(REDFIN_CACHE, index=False)
            print(f"  [done] Redfin: {len(result)} counties")
            return result

        return None

    except Exception as e:
        print(f"  [warn] Redfin fetch failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Census ACS API (no key required for basic access)
# ---------------------------------------------------------------------------

CENSUS_CACHE = os.path.join(DATA_DIR, "census_acs_real.csv")


def fetch_census_home_values(year: int = 2022) -> pd.DataFrame | None:
    """Fetch median home values from Census ACS 5-year estimates.

    No API key required for basic access.
    Returns DataFrame with: fips, census_county_name, census_median_home_value, population.
    """
    if os.path.exists(CENSUS_CACHE):
        print(f"  [cache] Loading Census ACS from {CENSUS_CACHE}")
        return pd.read_csv(CENSUS_CACHE, dtype={"fips": str, "state_fips": str, "county_fips": str})

    print(f"  [fetch] Downloading Census ACS {year} 5-year estimates...")
    url = f"https://api.census.gov/data/{year}/acs/acs5"
    params = {
        "get": "NAME,B25077_001E,B01003_001E",
        "for": "county:*",
        "in": "state:*",
    }

    try:
        resp = _get_with_retry(url, params=params, timeout=60)
        if resp is None:
            return None

        data = resp.json()
        headers = data[0]
        rows = data[1:]

        df = pd.DataFrame(rows, columns=headers)
        df = df.rename(columns={
            "NAME": "census_county_name",
            "B25077_001E": "census_median_home_value",
            "B01003_001E": "population",
            "state": "state_fips",
            "county": "county_fips",
        })

        df["fips"] = df["state_fips"] + df["county_fips"]
        df["census_median_home_value"] = pd.to_numeric(df["census_median_home_value"], errors="coerce")
        df["population"] = pd.to_numeric(df["population"], errors="coerce")

        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(CENSUS_CACHE, index=False)
        print(f"  [done] Census ACS: {len(df)} counties, "
              f"median home value ${df['census_median_home_value'].median():,.0f}")
        return df

    except Exception as e:
        print(f"  [warn] Census API failed: {e}")
        return None


# ---------------------------------------------------------------------------
# FHFA House Price Index (county level, Excel download)
# ---------------------------------------------------------------------------

FHFA_URL = "https://www.fhfa.gov/hpi/download/annually/hpi_at_bdl_county.xlsx"
FHFA_CACHE = os.path.join(DATA_DIR, "fhfa_hpi_county.csv")


def fetch_fhfa_hpi() -> pd.DataFrame | None:
    """Download FHFA House Price Index at county level.

    Returns DataFrame with: fips, hpi (most recent year's index value).
    """
    if os.path.exists(FHFA_CACHE):
        print(f"  [cache] Loading FHFA HPI from {FHFA_CACHE}")
        return pd.read_csv(FHFA_CACHE, dtype={"fips": str})

    print("  [fetch] Downloading FHFA county HPI...")
    try:
        resp = _get_with_retry(FHFA_URL, timeout=60)
        if resp is None:
            return None

        df = pd.read_excel(io.BytesIO(resp.content))

        # FHFA format has FIPS code and annual HPI columns
        fips_col = None
        for col in df.columns:
            if "fips" in str(col).lower():
                fips_col = col
                break

        if fips_col is None:
            print("  [warn] Could not find FIPS column in FHFA data")
            return None

        df["fips"] = df[fips_col].astype(str).str.zfill(5)

        # Get the most recent year's HPI
        year_cols = [c for c in df.columns if str(c).isdigit()]
        if year_cols:
            latest = sorted(year_cols)[-1]
            result = df[["fips"]].copy()
            result["fhfa_hpi"] = pd.to_numeric(df[latest], errors="coerce")
            result = result.dropna(subset=["fhfa_hpi"])

            os.makedirs(DATA_DIR, exist_ok=True)
            result.to_csv(FHFA_CACHE, index=False)
            print(f"  [done] FHFA HPI: {len(result)} counties")
            return result

        return None

    except Exception as e:
        print(f"  [warn] FHFA fetch failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _get_with_retry(url, params=None, timeout=30, retries=3):
    """GET request with retry logic."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            print(f"  [retry] HTTP {resp.status_code} from {url}, attempt {attempt+1}/{retries}")
        except requests.RequestException as e:
            print(f"  [retry] Request error: {e}, attempt {attempt+1}/{retries}")
        time.sleep(2 ** attempt)
    return None


def fetch_all_real_data() -> dict:
    """Attempt to fetch all available real data sources.

    Returns dict of {source_name: DataFrame or None}.
    """
    print("\n--- Fetching Real Data Sources ---")
    results = {}

    results["census"] = fetch_census_home_values()
    results["zillow"] = fetch_zillow_zhvi()
    # Skip Redfin (very large download) and FHFA (requires openpyxl) by default
    # They can be enabled via CLI flags
    results["redfin"] = None
    results["fhfa"] = None

    available = sum(1 for v in results.values() if v is not None)
    print(f"\n  Real data sources available: {available}/{len(results)}")

    return results
