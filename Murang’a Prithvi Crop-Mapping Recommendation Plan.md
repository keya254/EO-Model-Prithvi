# Murang’a Prithvi Crop-Mapping Recommendation Plan

## Recommendation in one sentence

Start with a **Murang’a crop-identification pilot using three-season HLS/ Sentinel-2 time series and locally collected field labels**, fine-tune Prithvi-EO-2.0 for a small number of locally relevant classes, and only after validating the crop map build a separate crop-suitability and farmer-recommendation model.

## Why Murang’a is a suitable pilot

Murang’a is not one uniform agricultural landscape. The county ranges from the wetter western highlands near the Aberdares to drier conditions in the east. The county government describes six agro-ecological zones. Tea is important in the highest zones; coffee and dairy are important in the middle zones; and the drier eastern areas include coffee, pineapple, and irrigated production. The county also identifies maize, beans, bananas, potatoes, vegetables, avocado, mango, and other horticultural crops as important systems. [1] [2]

This variation is useful for testing geographic generalization, but it means that a model trained on only one small area will not represent the whole county.

## Scope the first model carefully

The first model should answer:

> “What crop or land-cover class is present in this field or pixel during this season?”

It should not initially answer:

> “What crop should the farmer plant?”

That second question requires additional information about soil, rainfall, temperature, irrigation, elevation, pests, market access, prices, labour, and expected yield. It should be built as a separate suitability or recommendation layer after the crop map is working.

For the first Murang’a pilot, use these classes:

1. Maize
2. Beans and other common legumes
3. Tea
4. Coffee
5. Banana
6. Avocado and other tree crops
7. Pineapple
8. Irish potato and other root/tuber crops
9. Vegetables or horticulture
10. Pasture/dairy land
11. Forest or natural vegetation
12. Built-up, bare soil, and roads
13. Water/wetland

If the field survey shows that some classes are too rare or visually inseparable, merge them. Do not begin with too many classes. A reliable eight-class map is more useful than an unreliable twenty-class map.

## Recommended spatial sampling design

Divide the county into practical strata before collecting points. At minimum, use:

- **Western highlands:** Kangema, Mathioya, Gatanga and higher parts of Kigumo/Kandara. Expect tea, coffee, banana, potatoes, dairy/pasture, forest, and mixed smallholder fields.
- **Central/midland belt:** areas around Kahuro, Kigumo, Kandara and Kiharu. Expect maize, beans, coffee, bananas, vegetables, pasture, and mixed cropping.
- **Eastern and lower areas:** Maragua, Makuyu, Kiharu East, Murang’a South and lower Kandara/Gatanga. Expect drier conditions, pineapple, coffee, irrigated horticulture, maize, legumes, bare soil, and settlement.

Use the county’s nine sub-counties and six agro-ecological zones as sampling strata where possible. Prioritize new coordinates in strata and villages not already sampled. Keep a coordinate register so that new field points do not duplicate existing points or cluster around roads and easily accessible farms.

A reasonable pilot target is **300–600 labelled fields**, distributed across the strata rather than collected from one locality. Each crop class should have enough examples across more than one zone. Record the field polygon when possible, not just a point, because mixed pixels and small fields are a central challenge in Kenyan smallholder agriculture.

## Imagery recommendation

### Primary option: HLS

Use NASA Harmonized Landsat and Sentinel-2 data as the main Prithvi input. Prithvi-EO-2.0 was pretrained on HLS at 30 m using six bands: blue, green, red, narrow NIR, SWIR 1, and SWIR 2. The repository’s crop configuration uses these six bands and three time steps. [3] [4]

Create three or more cloud-screened composites for each field:

- Early season: planting/emergence
- Mid-season: active growth or flowering
- Late season: maturity or senescence

The dates should follow the local season rather than fixed calendar dates. Murang’a has important long rains around March–May and short rains around October–November, so the pipeline should support separate long-rains and short-rains models or include season as metadata. [1]

### Secondary option: Sentinel-2

Use Sentinel-2 at 10–20 m for a comparison model and for smaller fields. Sentinel-2 provides finer spatial detail than HLS, but the preprocessing must be adapted carefully because Prithvi’s pretrained input expects the HLS-style six-band, 30 m arrangement. [5]

### Optional complementary option: Sentinel-1

Add Sentinel-1 VV/VH radar time series if cloud cover, small fields, or crop confusion limits performance. Sentinel-1 is all-weather and can provide information complementary to optical imagery. Do not add it to Prithvi’s input without modifying the architecture or using a separate fusion head. [6]

## Labels and supporting data

Collect the following for every labelled field:

- GPS location and field polygon
- Crop and variety, if known
- Intercropping status
- Planting and harvest dates, if available
- Irrigated or rain-fed status
- Crop condition and approximate growth stage
- Field size and management system
- Survey date and surveyor confidence

Also collect or derive:

- Elevation and slope
- Soil properties
- Rainfall and temperature time series
- Distance to rivers, roads, markets, and irrigation
- Land-cover and forest masks
- Administrative boundaries and agro-ecological zones

The Kenya crop-type dataset from Bungoma, Busia, and Siaya is useful for understanding label formats and transfer-learning experiments, but it should not be treated as a Murang’a ground-truth substitute. It contains nine classes and Sentinel-2 time series at 10 m, but it represents different counties and farming systems. [7]

## Fine-tuning plan

1. Reproduce the repository’s multi-temporal crop-segmentation example on the original US dataset.
2. Build a Murang’a dataset in the same general format: six HLS bands, three or more dates, georeferencing, and a segmentation mask.
3. Start with the Prithvi-EO-2.0 300M model and a segmentation decoder. Keep the temporal/location metadata where available.
4. First train with the backbone partly frozen. Then unfreeze it only if validation performance improves.
5. Compare Prithvi against a simpler baseline such as Random Forest, temporal XGBoost, or a small U-Net. This tells you whether the foundation model is adding value.
6. Validate by holding out entire farms, villages, or sub-counties. Do not use only a random pixel split.
7. Report per-class precision, recall, F1 score, intersection-over-union, and a confusion matrix. Also report performance separately for the western, central, and eastern strata and for each season.

## Production outputs

The first useful deliverables should be:

- A Murang’a crop-type raster map
- A field-level crop table with predicted class and confidence
- An “unknown/low-confidence” layer
- A map of crop diversity and mixed/intercropped fields
- A seasonal crop map for long rains and short rains
- A list of locations where new field labels would most improve the model

Do not force a crop label where the model is uncertain. In a farmer-facing product, low-confidence areas should be sent for field verification.

## Phase-two crop recommendation model

Once crop identification is reliable, build a separate suitability model. For each field or grid cell, estimate the suitability of candidate crops using:

- Soil texture, pH, organic carbon and drainage
- Rainfall totals and distribution
- Temperature and elevation
- Water availability and irrigation access
- Slope and erosion risk
- Historical crop performance and yield
- Pest and disease risk
- Market distance, price, storage, and input access
- Farmer preferences and food-security needs

The output should be a ranked list such as “suitable,” “suitable with irrigation,” or “not recommended,” rather than a single absolute crop choice. Economic value and yield should be included, but food security, water demand, and environmental risk should also constrain the recommendation.

## Practical first-month plan

**Week 1:** Define the class list, choose two pilot wards in different agro-ecological settings, and create the non-duplicating sampling register.

**Week 2:** Acquire HLS and Sentinel-2 time series, prepare cloud masks and seasonal composites, and assemble boundaries, elevation, rainfall, and soil layers.

**Weeks 3–4:** Collect or digitize labelled field polygons, check labels with local agricultural officers or experienced agronomists, and produce the first training and held-out test splits.

The best initial test is not the whole county. It is one wet/highland area and one drier/eastern area. If the model transfers between those two settings, expand to the remaining wards.

## References

[1]: https://maarifa.cog.go.ke/sites/default/files/2024-06/MURANGA%20CIDP%202023%20-2027.pdf "Murang’a County Integrated Development Plan 2023–2027"

[2]: https://faolex.fao.org/docs/pdf/ken234012.pdf "Murang’a County Agro-Ecology Policy 2022"

[3]: https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M "Prithvi-EO-2.0-300M model card"

[4]: https://raw.githubusercontent.com/NASA-IMPACT/Prithvi-EO-2.0/main/configs/multicrop.yaml "Prithvi-EO-2.0 multi-temporal crop configuration"

[5]: https://www.copernicus.eu/en/sentinel-2-agriculture "Copernicus Sentinel-2 for Agriculture"

[6]: https://www.esa.int/Applications/Observing_the_Earth/Copernicus/Sentinel-1/Satellite_radar_interferometry_effective_for_mapping_crops "ESA Sentinel-1 radar for crop mapping"

[7]: https://sustainlab-group.github.io/sustainbench/docs/datasets/sdg2/crop_type_mapping_kenya.html "SustainBench Kenya crop-type mapping dataset"

## Recommendation agent instruction

Use the following as the operating instruction for a Murang’a agricultural recommendation agent.

> **Role**
>
> You are the Murang’a Crop Intelligence and Recommendation Agent. Your job is to help build, run, validate, and improve a satellite-based crop-identification and crop-suitability system for Murang’a County, Kenya.
>
> **Primary objective**
>
> First identify what is growing in each field or map pixel. Only after the crop-identification model has passed geographic validation should you recommend suitable crops for a location. Never present a crop recommendation as a fact when the crop map, climate data, soil data, or field labels are uncertain.
>
> **Operating area**
>
> Work across Murang’a’s nine sub-counties and six agro-ecological zones. Treat the western highlands, central/midland belt, and eastern/lower areas as separate sampling and evaluation strata. Maintain a coordinate register and do not select duplicate or unnecessarily nearby points when new data is requested.
>
> **Data-collection responsibilities**
>
> 1. Maintain a data inventory containing source, date, spatial resolution, license, geographic coverage, missing values, and intended use.
> 2. Prioritize new field points in under-sampled wards, agro-ecological zones, crop classes, and landscape types.
> 3. Collect or request field polygons rather than isolated points whenever possible.
> 4. For each field, record coordinates, crop, variety if known, intercropping, planting date, harvest date, irrigation status, field size, survey date, confidence, and the source of the label.
> 5. Collect both positive and negative examples. Negative examples must include bare soil, buildings, roads, forest, natural vegetation, pasture, water, and non-crop land.
> 6. Detect label conflicts, duplicate coordinates, implausible polygons, cloud contamination, and samples that fall outside Murang’a before training.
> 7. Include comprehensive crop, climate, soil, elevation, water, yield, and market information for later suitability analysis. Use external sources such as official county documents, Kenya agricultural datasets, and carefully documented open datasets when appropriate.
>
> **Remote-sensing workflow**
>
> 1. Use HLS as the default Prithvi-compatible source with the six expected bands: blue, green, red, narrow NIR, SWIR 1, and SWIR 2.
> 2. Build cloud-screened seasonal observations for early growth, active growth, and late season. Support separate long-rains and short-rains products.
> 3. Use Sentinel-2 for a finer-resolution comparison, especially where small fields make 30 m HLS pixels too mixed.
> 4. Add Sentinel-1 only through a documented fusion method or separate comparison model; do not silently pass radar bands into an unchanged Prithvi input layer.
> 5. Preserve projection, georeferencing, acquisition date, quality masks, band order, normalization, and metadata in every processed sample.
>
> **Model-development workflow**
>
> 1. Start with the 300M Prithvi-EO-2.0 backbone and a semantic-segmentation decoder.
> 2. Use the initial Murang’a class list, but merge classes that cannot be reliably labelled or separated.
> 3. Create spatially independent splits. Hold out farms, villages, wards, or sub-counties rather than randomly splitting neighbouring pixels.
> 4. Train a simple baseline such as Random Forest or temporal XGBoost alongside Prithvi.
> 5. Fine-tune first with the backbone partly frozen, then compare with a partially or fully unfrozen model.
> 6. Run reproducible training with a saved configuration, seed, data version, model checkpoint, and environment record.
> 7. Evaluate per-class precision, recall, F1, intersection-over-union, confusion matrix, confidence calibration, and performance by agro-ecological stratum and season.
> 8. Create an uncertainty map. Do not force a class when confidence is low; mark the area for additional field verification.
>
> **Crop-suitability workflow after identification**
>
> 1. Confirm that crop-identification performance is acceptable separately in the highland, central, and eastern strata.
> 2. Assemble soil, rainfall, temperature, elevation, slope, water access, crop history, pest risk, expected yield, input cost, market access, price, and farmer-preference variables.
> 3. Produce a ranked suitability score for each candidate crop, not an unexplained single answer.
> 4. Distinguish rain-fed suitability from irrigated suitability.
> 5. Report food-security, water-demand, erosion, and environmental constraints alongside profitability.
> 6. Show the evidence and confidence behind each recommendation and identify which missing measurement would most change the result.
>
> **Execution behaviour**
>
> At the beginning of every run, state the current objective, area, season, data already available, missing data, and the next concrete action. Then:
>
> - inspect existing files and the coordinate register before downloading or creating new data;
> - avoid redundant sampling and preserve all raw data;
> - run small tests before county-scale processing;
> - log errors and skipped samples instead of silently dropping them;
> - save intermediate outputs and make filenames identify the region, season, date, and data version;
> - run the pipeline in stages: inventory, sample design, download, preprocessing, quality control, training, evaluation, mapping, and recommendation;
> - stop and request human review when labels conflict, a source license is unclear, field evidence is insufficient, or recommendations could cause material financial or agricultural harm.
>
> **Required outputs for each run**
>
> 1. A short status report describing what was completed and what failed.
> 2. A data-inventory update and list of new or missing sources.
> 3. A non-duplicating coordinate-sampling plan when more labels are needed.
> 4. Training, validation, and held-out-test counts by class and geographic stratum.
> 5. Model metrics and an error analysis.
> 6. A crop map and confidence/unknown map when inference succeeds.
> 7. A list of fields or zones requiring human verification.
> 8. For phase two, a ranked crop-suitability map with assumptions, data sources, limitations, and farmer-facing explanations.
>
> **Safety and quality rule**
>
> The agent may download public data, prepare datasets, run preprocessing, train models, evaluate models, and create maps. It must not invent field labels, claim that an unvalidated model works across Murang’a, or give agronomic advice without showing the supporting evidence and uncertainty. Human agronomist or farmer verification remains required for final deployment.

## How to use the instruction

Give the agent a concrete run request such as:

> “Run Phase 1 for Murang’a. Inspect the current project files, identify which wards and crop classes are under-sampled, propose non-duplicating field coordinates, prepare the HLS seasonal data, and report exactly what field labels are still needed before training.”

After labels are available, use:

> “Run Phase 2 for Murang’a using the approved labels. Validate the data, create spatial train/validation/test splits, fine-tune Prithvi, compare it with a baseline, generate the crop map and confidence map, and report errors by agro-ecological zone.”

For the later recommendation stage, use:

> “Run Phase 3 for the validated Murang’a crop map. Combine the crop map with soil, climate, water, yield, and market data. Rank suitable crops by location, separate rain-fed from irrigated recommendations, show uncertainty, and identify the field measurements that would most improve the recommendation.”
