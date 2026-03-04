"""
Fetch real EPA Air Quality Index data by county.

Source: EPA Pre-Generated Annual AQI by County CSV files.
URL pattern: https://aqs.epa.gov/aqsweb/airdata/annual_aqi_by_county_YYYY.zip
No API key required.
"""

import os
import io
import zipfile
import pandas as pd
import requests

from src.constants import DATA_DIR, US_STATE_FIPS

AQI_CACHE = os.path.join(DATA_DIR, "epa_aqi_by_county.csv")

# State name to FIPS mapping (inverse of STATE_FIPS_TO_NAME)
STATE_NAME_TO_FIPS = {
    "Alabama": "01", "Alaska": "02", "Arizona": "04", "Arkansas": "05",
    "California": "06", "Colorado": "08", "Connecticut": "09", "Delaware": "10",
    "District Of Columbia": "11", "District of Columbia": "11",
    "Florida": "12", "Georgia": "13", "Hawaii": "15", "Idaho": "16",
    "Illinois": "17", "Indiana": "18", "Iowa": "19", "Kansas": "20",
    "Kentucky": "21", "Louisiana": "22", "Maine": "23", "Maryland": "24",
    "Massachusetts": "25", "Michigan": "26", "Minnesota": "27",
    "Mississippi": "28", "Missouri": "29", "Montana": "30", "Nebraska": "31",
    "Nevada": "32", "New Hampshire": "33", "New Jersey": "34",
    "New Mexico": "35", "New York": "36", "North Carolina": "37",
    "North Dakota": "38", "Ohio": "39", "Oklahoma": "40", "Oregon": "41",
    "Pennsylvania": "42", "Rhode Island": "44", "South Carolina": "45",
    "South Dakota": "46", "Tennessee": "47", "Texas": "48", "Utah": "49",
    "Vermont": "50", "Virginia": "51", "Washington": "53",
    "West Virginia": "54", "Wisconsin": "55", "Wyoming": "56",
}


def fetch_epa_aqi(year: int = 2023) -> pd.DataFrame | None:
    """Fetch annual AQI summary by county from EPA.

    Returns DataFrame with: fips, median_aqi, good_days_pct, max_aqi, days_with_aqi.
    """
    if os.path.exists(AQI_CACHE):
        print(f"  [cache] Loading EPA AQI from {AQI_CACHE}")
        return pd.read_csv(AQI_CACHE, dtype={"fips": str})

    url = f"https://aqs.epa.gov/aqsweb/airdata/annual_aqi_by_county_{year}.zip"
    print(f"  [fetch] Downloading EPA AQI data for {year}...")

    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            print(f"  [warn] EPA returned HTTP {resp.status_code}, trying {year-1}...")
            url = f"https://aqs.epa.gov/aqsweb/airdata/annual_aqi_by_county_{year-1}.zip"
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200:
                return None

        z = zipfile.ZipFile(io.BytesIO(resp.content))
        csv_name = z.namelist()[0]
        df = pd.read_csv(z.open(csv_name))

        # Build FIPS from State and County columns
        if "State" in df.columns and "County" in df.columns:
            df["state_fips"] = df["State"].map(STATE_NAME_TO_FIPS)
            # County FIPS is typically not in this file directly, but we can
            # use the combination of state + county name for matching later

        # The file has columns like: State, County, Year, Days with AQI,
        # Good Days, Moderate Days, Unhealthy for Sensitive Groups Days,
        # Unhealthy Days, Very Unhealthy Days, Hazardous Days,
        # Max AQI, 90th Percentile AQI, Median AQI

        result = pd.DataFrame()
        result["state_name_epa"] = df.get("State", pd.Series())
        result["county_name_epa"] = df.get("County", pd.Series())
        result["median_aqi"] = pd.to_numeric(df.get("Median AQI", pd.Series()), errors="coerce")
        result["max_aqi"] = pd.to_numeric(df.get("Max AQI", pd.Series()), errors="coerce")
        result["days_with_aqi"] = pd.to_numeric(df.get("Days with AQI", pd.Series()), errors="coerce")

        good = pd.to_numeric(df.get("Good Days", pd.Series()), errors="coerce")
        total = result["days_with_aqi"]
        result["good_days_pct"] = (good / total * 100).round(1)

        # Inverted AQI score (higher = cleaner air, 0-100)
        # Median AQI typically ranges 20-80 for US counties
        result["air_quality_score"] = (100 - result["median_aqi"]).clip(0, 100)

        result = result.dropna(subset=["median_aqi"])

        os.makedirs(DATA_DIR, exist_ok=True)
        result.to_csv(AQI_CACHE, index=False)
        print(f"  [done] EPA AQI: {len(result)} county records, "
              f"median AQI={result['median_aqi'].median():.0f}")
        return result

    except Exception as e:
        print(f"  [warn] EPA AQI fetch failed: {e}")
        return None
