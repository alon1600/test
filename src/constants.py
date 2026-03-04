"""
Weights, FIPS codes, and constants for the location arbitrage analysis.
"""

# --- Beauty Metric Weights (must sum to 1.0) ---
BEAUTY_WEIGHTS = {
    "topographic_variation": 0.20,
    "water_density": 0.15,
    "natural_land_cover": 0.20,
    "protected_land": 0.15,
    "air_quality": 0.10,
    "climate": 0.10,
    "biodiversity": 0.10,
}

# --- Minimum population to include (filters out tiny/uninhabited counties) ---
MIN_POPULATION = 1000

# --- US State FIPS codes (exclude territories) ---
US_STATE_FIPS = [
    "01", "02", "04", "05", "06", "08", "09", "10", "11", "12",
    "13", "15", "16", "17", "18", "19", "20", "21", "22", "23",
    "24", "25", "26", "27", "28", "29", "30", "31", "32", "33",
    "34", "35", "36", "37", "38", "39", "40", "41", "42", "44",
    "45", "46", "47", "48", "49", "50", "51", "53", "54", "55",
    "56",
]

STATE_FIPS_TO_NAME = {
    "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas",
    "06": "California", "08": "Colorado", "09": "Connecticut", "10": "Delaware",
    "11": "District of Columbia", "12": "Florida", "13": "Georgia", "15": "Hawaii",
    "16": "Idaho", "17": "Illinois", "18": "Indiana", "19": "Iowa",
    "20": "Kansas", "21": "Kentucky", "22": "Louisiana", "23": "Maine",
    "24": "Maryland", "25": "Massachusetts", "26": "Michigan", "27": "Minnesota",
    "28": "Mississippi", "29": "Missouri", "30": "Montana", "31": "Nebraska",
    "32": "Nevada", "33": "New Hampshire", "34": "New Jersey", "35": "New Mexico",
    "36": "New York", "37": "North Carolina", "38": "North Dakota", "39": "Ohio",
    "40": "Oklahoma", "41": "Oregon", "42": "Pennsylvania", "44": "Rhode Island",
    "45": "South Carolina", "46": "South Dakota", "47": "Tennessee", "48": "Texas",
    "49": "Utah", "50": "Vermont", "51": "Virginia", "53": "Washington",
    "54": "West Virginia", "55": "Wisconsin", "56": "Wyoming",
}

# Census ACS variables for county-level data
ACS_YEAR = 2022  # Most recent complete ACS 5-year
ACS_VARIABLES = {
    "B25077_001E": "median_home_value",      # Median home value (owner-occupied)
    "B01003_001E": "population",              # Total population
    "B25064_001E": "median_gross_rent",       # Median gross rent
}

# EPA AQS base URL
EPA_AQS_BASE = "https://aqs.epa.gov/data/api"

# USGS Elevation API
USGS_ELEVATION_API = "https://epqs.nationalmap.gov/v1/json"

# Data cache directory
DATA_DIR = "data"
OUTPUT_DIR = "output"
