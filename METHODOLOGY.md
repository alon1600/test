# Location Arbitrage Analysis: Cost Per Natural Beauty

## Objective
Find US counties where you get the **most natural beauty per dollar** spent on
single-family or farm real estate. This is a systematic, data-driven approach to
location arbitrage.

## Core Formula

```
Beauty-Per-Dollar Score = Composite Beauty Score / Median Property Cost
```

Higher score = more beauty per dollar = better arbitrage opportunity.

## Beauty Metrics (Objective, Data-Driven)

Each metric is normalized 0-100 across all US counties, then weighted.

| Metric | Source | Weight | Rationale |
|---|---|---|---|
| **Topographic Variation** | USGS National Elevation Dataset | 20% | Mountains, valleys, ridgelines = visual drama |
| **Water Feature Density** | USGS/TIGER water features | 15% | Lakes, rivers, coastline per sq mile |
| **Forest & Natural Land Cover** | NLCD (USGS) | 20% | % of county in forest/wetland/natural cover vs developed/agriculture |
| **Protected Land Proximity** | USGS PAD-US | 15% | % of county in national parks, wilderness, state parks, etc. |
| **Air Quality** | EPA AQI data | 10% | Clean air = clear views, healthy living |
| **Climate Favorability** | NOAA Climate Normals | 10% | Sunshine hours, mild temperatures, low extreme weather |
| **Biodiversity** | GAP/NABCI species richness | 10% | Ecological richness as beauty proxy |

**Total: 100%**

## Cost Metrics

| Metric | Source | Usage |
|---|---|---|
| **Median Home Value** | Zillow ZHVI / ACS 5-year | Primary cost metric for single-family |
| **Farmland Value per Acre** | USDA NASS | Primary cost metric for farm/rural land |
| **Property Tax Rate** | Census/ACS | Ongoing cost adjustment |

## Output

1. **Ranked list** of all US counties by Beauty-Per-Dollar score
2. **Tier analysis**: Top 50 counties with detailed breakdowns
3. **Scatter plots**: Beauty vs Cost with arbitrage frontier highlighted
4. **Regional analysis**: Best county in each state
5. **Deep dives**: Top 10 counties with all sub-scores explained
