# Australian PV forecasting data: sources and reuse

This dataset comprises 11 Australian solar farms selected for the PVFM
unseen-station and Australia region-holdout forecasting comparisons. The
processed series span 2024–2025, with station-specific coverage. They support
the five hourly and 15-minute forecasting tasks described in
[the Australian data guide](../docs/AUSTRALIA_DATA.md). The same attribution
applies to the [Bannerton prediction example](../examples/README.md), including
its observed power, weather inputs, metadata and forecast illustration.

## Source data and permissions

| Component | Original provider and source | Reuse terms |
|---|---|---|
| Measured PV power | Australian Energy Market Operator (AEMO), National Electricity Market (NEM), public `DISPATCH_UNIT_SCADA` monthly archives and `Dispatch_SCADA` reports | AEMO copyright permissions for publicly released AEMO material, with appropriate attribution |
| Historical weather | Copernicus Climate Change Service (C3S), ECMWF ERA5, accessed through the Open-Meteo Historical Weather API | Open-Meteo API data: CC BY 4.0; preserve Copernicus attribution |
| Archived forecast weather | NOAA National Centers for Environmental Prediction (NCEP), Global Forecast System (GFS), accessed through the Open-Meteo Historical Forecast API | Open-Meteo API data: CC BY 4.0; acknowledge NOAA/NCEP as the upstream model provider |
| Station metadata | Public AEMO market records and station reference pages, as recorded in `other_data.json` | Retain the source and attribution associated with each record |

**AEMO.** The two public SCADA archives are the recorded sources of the
power series for all 11 stations. AEMO's general copyright permission covers
material created by or on behalf of AEMO and made publicly available by AEMO.
It permits use with accurate attribution to the material and to AEMO as its
author, without a separate permission request. Confidential and third-party
copyright material fall outside that permission. The Generation and Load
page describes the data as informational and says they are not intended for
commercial use. It also disclaims guarantees of accuracy and availability.
Retain that notice with any research distribution, attribute AEMO and
identify the processing performed by PVFM. The SCADA series remain subject
to AEMO's terms. CC BY 4.0 applies to the Open-Meteo weather data.

- [Copyright Permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions)
- [Generation and Load](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/market-management-system-mms-data/generation-and-load)
- [NEMWeb SCADA archive](https://www.nemweb.com.au/REPORTS/ARCHIVE/Dispatch_SCADA/)
- [AEMO data model for DISPATCH_UNIT_SCADA](https://visualisations.aemo.com.au/aemo/nemweb/MMSDataModelReport/Electricity/MMS%20Data%20Model%20Report_files/MMS_123.htm)

The station-to-DUID mapping was cross-checked across the five packaged data
versions against the local station metadata.

| Station | AEMO dispatchable unit ID |
|---|---|
| Bannerton Solar Park | `BANN1` |
| Bomen Solar Farm | `BOMENSF1` |
| Columboola Solar Farm | `COLUMSF1` |
| Gannawarra Solar Farm | `GANNSF1` |
| Haughton Solar Farm Stage 1 | `HAUGHT11` |
| Karadoc Solar Farm | `KARSF1` |
| Mugga Lane Solar Park | `MLSP1` |
| Stubbo Solar Farm 1 | `STUBSF1` |
| Wemen Solar Farm | `WEMENSF1` |
| Wollar Solar Farm | `WOLARSF1` |
| Woolooga Solar Farm | `WOOLGSF1` |

**Open-Meteo.** Data provided by the API may be shared and adapted under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with credit,
a licence link and an indication of modifications. The free API service has
its own non-commercial access conditions. See the
[data licence](https://open-meteo.com/en/licence) and
[service terms](https://open-meteo.com/en/terms).

**ERA5.** The
[ERA5 single-level dataset](https://doi.org/10.24381/cds.adbb2d47)
is distributed under a CC-BY licence. Retain the Copernicus attribution,
including the notice for modified data and the European Commission/ECMWF
disclaimer specified in the
[Copernicus product licence](https://xds.ecmwf.int/licences/licence-to-use-copernicus-products)
and [CDS attribution guidance](https://confluence.ecmwf.int/spaces/CKB/pages/197704114/).

**GFS.** Credit NOAA/NCEP for its
[Global Forecast System](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast).
NOAA/NWS permits reuse of its public-domain material subject to its
[disclaimer](https://www.weather.gov/index.php/disclaimer). Our Open-Meteo
weather exports retain the API data's CC BY 4.0 attribution requirements.
The archived hourly NWP source flags identify Open-Meteo GFS for the 11
stations. The 15-minute files are derived from the corresponding weather
preparation.

These notices describe the upstream data rights. The code and model weights
have their own distribution terms, described in
[LICENSE_NOTICE.md](../LICENSE_NOTICE.md).

## Attribution and citation

Include the following credits alongside the dataset and its derived examples:

- Power data: Australian Energy Market Operator (AEMO), NEMWeb public
  generation and load SCADA records, 2024–2025. Processed by the PVFM authors.
- Weather data: [Open-Meteo.com](https://open-meteo.com/), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Historical data and forecasts have been aligned, subsetted and transformed.
- Contains modified Copernicus Climate Change Service information 2024–2025.
  Neither the European Commission nor ECMWF assumes responsibility for the
  use of these data.
- Forecast model source: NOAA/NCEP Global Forecast System, with station-level
  archived forecasts obtained through Open-Meteo.

References:

- AEMO. National Electricity Market: Generation and Load.
  [Data documentation](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/market-management-system-mms-data/generation-and-load).
- Copernicus Climate Change Service (C3S). ERA5 hourly data on single levels
  from 1940 to present. Climate Data Store. [DOI: 10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47).
- Zippenfenig, P. (2023). Open-Meteo.com Weather API.
  [DOI: 10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649).
- NOAA/NCEP. Global Forecast System.
  [Dataset information](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast).

## Processing performed by PVFM

1. Select the 11 target stations using their public station identifiers and
   capacity metadata. Extract the station power series from the monthly
   and daily SCADA archives and align the timestamps.
2. Preserve the archived hourly power preparation and native 15-minute
   representation. Apply the original power quality-control rules and retain
   missing observations as missing values. The hourly baseline uses the
   recorded exact-hour sampling mode. The native-resolution exports retain
   their padded time axes and missing-value masks.
3. Match historical ERA5 and archived GFS weather by station and valid time.
   Retain the original hourly NWP preparation and hourly-to-15-minute weather
   alignment. The six model variables are 2 m temperature, cloud cover,
   relative humidity, surface pressure, shortwave radiation and 10 m wind.
4. For model inputs, express power as a capacity factor and fit separate
   historical-weather and forecast-weather scalers using the training
   partition. Preserve each archived configuration's treatment of time
   features, missingness and station metadata.
5. For full-shot training, construct chronological train/validation/test
   splits (approximately 70/10/20) and retain the frozen test-window
   protocol. Use future observed power only as the prediction target.

The station-level metadata retains source identifiers and the available
processing records. The [asset inventory](../ASSETS.json) provides file
paths, sizes and SHA256 fingerprints. The evaluation loader builds model
inputs directly from the station CSVs using the role-specific rules in the
[data guide](../docs/AUSTRALIA_DATA.md).
