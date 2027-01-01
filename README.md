---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-49e5f30e88ed0fb3**

[Dataset website](https://earino.github.io/factory-stats19-collision-ksi/versions/v-49e5f30e88ed0fb3/) · [GitHub release](https://github.com/earino/factory-stats19-collision-ksi/releases/tag/v-49e5f30e88ed0fb3) · [Hugging Face](https://huggingface.co/datasets/earino/factory-stats19-collision-ksi/tree/v-49e5f30e88ed0fb3) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 35ba6e3f8161b1a3026f764d3199548da665b0d9c66925c349bd644c87dc88e3
<!-- /dataset-factory:links -->

# Will a reported road collision in Great Britain involve a killed or seriously injured casualty? Predicting collision severity from road environment and timing at the scene

Given a personal-injury collision already reported to police in Great Britain, will at least one person involved be killed or seriously injured (KSI), rather than slightly injured?

Derived from UK Department for Transport (Road safety statistics, STATS19). This is not its official product.

Prediction time: At the collision, using only road-environment and timing fields recorded on the STATS19 collision return: posted speed limit, lighting, weather, road surface condition, road class, road type, rurality, trunk flag, police force and ONS district, plus hour, weekday and month. No casualty severity, casualty count, vehicle count, adjusted severity, or any site-condition field (legacy or harmonised) is an input.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.6259561431115049,
    "brier": 0.17943428442361053
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.18691727663849733
  },
  "calendar_identity": {
    "auc": 0.5862658428394517,
    "brier": 0.184490746429965
  }
}
```

## Limitations

- Severity is partly a recording artefact: police forces adopted injury-based severity reporting at different times and slight-injury collisions are under-reported, so part of any 'signal' from police_force, time-of-day or district may reflect recording practice rather than injury risk. DfT publishes severity-adjustment variables, but they are derived from the outcome measurement and are therefore excluded from inputs.
- Predicting severity conditional on a collision having been reported is not the same as predicting collision risk; there is no exposure denominator (traffic volume, vehicle kilometres) in this file.
- The open files omit contributory factors and other sensitive fields, which are the most informative pre-outcome variables and are available only to approved researchers, so the feature set is deliberately environment-and-timing only.
- The 2024 STATS19 specification changed several variables; junction_detail, junction_control and pedestrian_crossing are excluded here for cross-year comparability, and remaining code sets should be checked year-by-year against the data guide before modelling.
- Vehicle-level attributes (vehicle type, manoeuvre) live in a separate vehicle table joined on collision_index and are out of scope for the first single-file release; adding them is an extension, not part of this frozen task.
- 2021 is a COVID-distorted traffic year; if drift diagnostics show a break, the frozen fallback is to move the training window to 2022-2023 and keep eval 2024 / holdout 2025.
- The bundle is re-issued annually, so construction must pin the vintage (30 July 2026 update) and record file checksums to keep the frozen split reproducible.
- Training label timing is unverified: the construction knows the 2025 final file appeared on 2026-07-30 but has no ledger showing when each 2021-2023 row and its severity label became available, so the training rows cannot be claimed to be strictly prediction-time information sets.
- Severity is partly a recording artefact: police forces adopted injury-based severity reporting at different times and slight-injury collisions are under-reported, so part of any signal from police_force, time of day or district may reflect recording practice rather than injury risk.
- Predicting severity given that a collision was reported is not the same as predicting collision risk; there is no exposure denominator such as traffic volume or vehicle kilometres in this file.
- The 2024 STATS19 specification changed collision variables: road surface condition lost the oil-or-diesel and mud options, and conditions and carriageway hazards was introduced as a combination of road surface condition, special conditions at site and carriageway hazards, published as carriageway_hazards. special_conditions_at_site is the 2011-format field and is blank for most 2024-2025 rows, so it is not shipped. The publisher supplies the harmonised carriageway_hazards column for every year of the current bundle, but it is read only for per-year missingness diagnostics and is not shipped either, because the frozen feature set excludes condition fields and pre-2024 harmonised values are publisher-supplied rather than an archived original. Per-year blank counts for both fields are reported in the build checks. junction_detail, junction_control and pedestrian_crossing remain excluded for cross-year comparability.
- Vehicle-level attributes live in a separate table joined on collision_index and are out of scope for this single-file release.
- 2021 is a COVID-distorted traffic year; the frozen fallback is to move the training window to 2022-2023 and keep eval 2024 and holdout 2025 if drift diagnostics show a break.
- The bundle is re-issued annually, so construction pins the current vintage and records download checksums through fetch to keep the frozen split reproducible.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
