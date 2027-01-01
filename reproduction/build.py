from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pandas as pd

from source_io import fetch

SOURCE_URL = ('https://data.dft.gov.uk/road-accidents-safety-data/'
              'dft-road-casualty-statistics-collision-last-5-years.csv')
CACHE_NAME = 'stats19_collision_last_5_years.csv'
YEARS = (2021, 2022, 2023, 2024, 2025)
TARGET = 'ksi'
ID_COLUMN = 'collision_index'
TIME_COLUMN = 'collision_datetime'
LABEL_SOURCE = 'collision_severity'

LEGACY_CONDITION = 'special_conditions_at_site'
HARMONISED_HAZARD = 'carriageway_hazards'
SURFACE = 'road_surface_conditions'

REQUIRED = [ID_COLUMN, 'collision_year', 'police_force', LABEL_SOURCE,
            'date', 'time', 'day_of_week', 'local_authority_ons_district',
            'first_road_class', 'road_type', 'speed_limit', 'light_conditions',
            'weather_conditions', SURFACE, LEGACY_CONDITION, HARMONISED_HAZARD,
            'urban_or_rural_area', 'trunk_road_flag']

FEATURES = ['speed_limit', 'light_conditions', 'weather_conditions', SURFACE,
            'first_road_class', 'road_type', 'urban_or_rural_area',
            'trunk_road_flag', 'police_force', 'local_authority_ons_district',
            'hour_of_day', 'day_of_week', 'month']

INTEGER_FEATURES = ['speed_limit', 'light_conditions', 'weather_conditions',
                    SURFACE, 'first_road_class', 'road_type',
                    'urban_or_rural_area', 'trunk_road_flag', 'police_force']

COLUMNS = [ID_COLUMN, TIME_COLUMN] + FEATURES + [TARGET]

SPLIT_WINDOWS = {
    'train': ('2021-01-01T00:00:00', '2024-01-01T00:00:00'),
    'eval': ('2024-01-01T00:00:00', '2025-01-01T00:00:00'),
    'holdout': ('2025-01-01T00:00:00', '2026-01-01T00:00:00'),
}

STANDARD_SPEED_LIMITS = {20, 30, 40, 50, 60, 70, 99}
LEGACY_SURFACE_CODES = (6, 7)
MESSAGE_LIMIT = 4000


def _bounded(value):
    text = str(value)
    if len(text) <= MESSAGE_LIMIT:
        return text
    return text[:MESSAGE_LIMIT] + ' ...truncated'


def _as_int(series):
    value = pd.to_numeric(series, errors='coerce')
    value = value.mask(value < 0)
    return value.round().astype('Int64')


def _as_code(series):
    return series.mask(series.isin(['', '-1', '-1.0', '-1.00']))


def _header(path):
    with open(path, 'r', encoding='utf-8-sig', newline='') as handle:
        return [cell.strip() for cell in next(csv.reader(handle))]


def _write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator=chr(10), na_rep='')


def build(output: Path, cache: Path):
    output = Path(output)
    cache = Path(cache)
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    checks = []

    def record(name, observed, expected, passed, kind=None):
        observed_text = _bounded(observed)
        expected_text = _bounded(expected)
        item = {'check': name, 'observed': observed_text,
                'expected': expected_text, 'passed': bool(passed)}
        if kind is not None:
            item['kind'] = kind
        checks.append(item)
        if not passed:
            raise AssertionError(_bounded(
                name + ' | observed: ' + observed_text +
                ' | expected: ' + expected_text))

    local = Path(fetch(SOURCE_URL, cache, CACHE_NAME))
    size_mb = local.stat().st_size / (1024.0 * 1024.0)
    record('five-year collision bundle size is consistent with the publisher listing',
           'downloaded ' + CACHE_NAME + ' at ' + str(round(size_mb, 1)) + ' MB',
           'publisher lists a 97.7 MB CSV for the last five years, so anything above 50 MB is consistent with the bundled file',
           size_mb > 50.0)

    header = _header(local)
    missing = [name for name in REQUIRED if name not in header]
    header_evidence = ('selected member: ' + CACHE_NAME +
                       ' | observed column names (' + str(len(header)) + '): ' +
                       ', '.join(header) +
                       ' | missing required names: ' +
                       (', '.join(missing) if missing else 'none'))
    record('source header exposes every required collision field verbatim',
           header_evidence,
           'all required fields present by exact name: ' + ', '.join(REQUIRED),
           not missing)

    reader = pd.read_csv(local, dtype=str, keep_default_na=False,
                         na_filter=False, usecols=REQUIRED,
                         chunksize=50000, encoding='utf-8-sig')

    parts = []
    total_rows = 0
    year_rows = 0
    outside_years = 0
    year_counts = Counter()
    date_fail = 0
    time_fail = 0
    parse_fail_rows = 0
    dow_mismatch = 0
    dow_compared = 0
    missing_severity = 0
    bad_severity = 0
    id_missing = 0
    severity_values = set()
    dow_values = set()
    examples = []

    for raw in reader:
        total_rows += len(raw)
        for name in REQUIRED:
            raw[name] = raw[name].astype(str).str.strip()

        year_int = _as_int(raw['collision_year'])
        for value, count in year_int.dropna().value_counts().items():
            year_counts[int(value)] += int(count)
        mask_year = year_int.fillna(-1).isin(list(YEARS)).to_numpy(dtype=bool)
        outside_years += int((~mask_year).sum())
        raw = raw.loc[mask_year].copy()
        if raw.empty:
            continue
        year_rows += len(raw)
        if len(examples) < 3:
            examples.extend((raw['date'] + ' ' + raw['time']).head(3).tolist())

        date_text = raw['date']
        parsed_date = pd.to_datetime(date_text, format='%d/%m/%Y', errors='coerce')
        bad_date = parsed_date.isna() & date_text.ne('')
        if bad_date.any():
            parsed_date.loc[bad_date] = pd.to_datetime(
                date_text.loc[bad_date], dayfirst=True, errors='coerce')

        time_parts = raw['time'].str.split(':', expand=True)
        while time_parts.shape[1] < 3:
            time_parts[time_parts.shape[1]] = pd.NA
        hour = pd.to_numeric(time_parts[0], errors='coerce')
        minute = pd.to_numeric(time_parts[1], errors='coerce')
        second_numeric = pd.to_numeric(time_parts[2], errors='coerce')
        second_ok = time_parts[2].isna() | second_numeric.between(0, 59)
        second = second_numeric.fillna(0)
        time_ok = hour.between(0, 23) & minute.between(0, 59) & second_ok
        if time_parts.shape[1] > 3:
            time_ok = time_ok & False
        total_seconds = hour * 3600 + minute * 60 + second
        stamp = parsed_date + pd.to_timedelta(total_seconds, unit='s')
        stamp = stamp.where(parsed_date.notna() & time_ok)

        date_fail += int(parsed_date.isna().sum())
        time_fail += int((~time_ok).sum())
        parse_fail_rows += int((parsed_date.isna() | (~time_ok)).sum())

        day_of_week = _as_int(raw['day_of_week'])
        expected_dow = (((stamp.dt.dayofweek + 1) % 7) + 1)
        comparable = day_of_week.notna() & expected_dow.notna()
        comparable_arr = comparable.to_numpy(dtype=bool)
        observed_dow_arr = day_of_week.fillna(-1).astype('int64').to_numpy()
        expected_dow_arr = expected_dow.fillna(-2).astype('int64').to_numpy()
        dow_compared += int(comparable_arr.sum())
        dow_mismatch += int((comparable_arr &
                             (observed_dow_arr != expected_dow_arr)).sum())
        dow_values.update(int(value) for value in day_of_week.dropna().unique())

        severity = _as_int(raw[LABEL_SOURCE])
        missing_severity += int(severity.isna().sum())
        nonnull = severity.dropna()
        severity_values.update(int(value) for value in nonnull.unique())
        bad_severity += int((~nonnull.isin([1, 2, 3])).sum())

        id_missing += int(raw[ID_COLUMN].eq('').sum())

        keep = (stamp.notna().to_numpy(dtype=bool) &
                severity.fillna(-1).isin([1, 2, 3]).to_numpy(dtype=bool) &
                raw[ID_COLUMN].ne('').to_numpy(dtype=bool))
        raw = raw.loc[keep].copy()
        if raw.empty:
            continue
        stamp = stamp.loc[keep]
        severity = severity.loc[keep]
        day_of_week = day_of_week.loc[keep]
        year_kept = _as_int(raw['collision_year'])

        frame = pd.DataFrame(index=raw.index)
        frame[ID_COLUMN] = raw[ID_COLUMN]
        frame[TIME_COLUMN] = stamp.dt.strftime('%Y-%m-%dT%H:%M:%S')
        for name in INTEGER_FEATURES:
            frame[name] = _as_int(raw[name])
        frame['local_authority_ons_district'] = _as_code(
            raw['local_authority_ons_district'])
        frame['hour_of_day'] = stamp.dt.hour.astype('Int64')
        frame['day_of_week'] = day_of_week.astype('Int64')
        frame['month'] = stamp.dt.month.astype('Int64')
        frame[TARGET] = severity.isin([1, 2]).astype('int8')
        frame['_year'] = year_kept.fillna(-1).astype('int64')
        frame['_legacy_condition'] = _as_code(raw[LEGACY_CONDITION])
        frame['_harmonised_hazard'] = _as_code(raw[HARMONISED_HAZARD])
        parts.append(frame)

    if not parts:
        raise AssertionError(
            'no eligible collision rows were constructed from ' + CACHE_NAME +
            '; eligible means collision_year in 2021-2025, a parsable DD/MM/YYYY date with a 24-hour time, and collision_severity in 1, 2, 3; observed headers were ' +
            ', '.join(_header(local)))
    combined = pd.concat(parts, ignore_index=True)

    totals = {int(key): int(value)
              for key, value in combined['_year'].value_counts().items()}
    years_sorted = sorted(totals)

    def _blank_by_year(column):
        grouped = combined.groupby('_year')[column].apply(
            lambda series: int(series.isna().sum()))
        return {int(key): int(value) for key, value in grouped.items()}

    legacy_blank = _blank_by_year('_legacy_condition')
    hazard_blank = _blank_by_year('_harmonised_hazard')
    feature_blank = {name: _blank_by_year(name) for name in FEATURES}

    per_year_missing = '; '.join(
        str(year) + ' rows ' + str(totals.get(year, 0)) +
        ' with legacy site condition blank ' + str(legacy_blank.get(year, 0)) +
        ' harmonised hazard blank ' + str(hazard_blank.get(year, 0)) +
        ' surface blank ' + str(feature_blank[SURFACE].get(year, 0))
        for year in years_sorted)

    observed_years = sorted(year for year in year_counts if year in YEARS)
    counts_text = ', '.join(str(year) + ':' + str(year_counts[year])
                            for year in observed_years)
    record('fixed collision years 2021-2025 are present in the bundle',
           'years found: ' + counts_text +
           ' | rows outside the window counted: ' + str(outside_years),
           'all five fixed years present (2021, 2022, 2023, 2024, 2025); rows from other years are counted and excluded, not an error',
           observed_years == list(YEARS))
    record('five-year bundle has the expected row scale',
           'total rows read: ' + str(total_rows) +
           ' | rows in 2021-2025: ' + str(year_rows),
           'publisher describes roughly 95,000-110,000 collisions per year, so at least 400,000 across 2021-2025',
           total_rows > 400000 and year_rows > 400000)

    parse_rate = 1.0 - (parse_fail_rows / year_rows) if year_rows else 0.0
    record('collision date and time parse under the DfT day-first and 24-hour frames',
           'examples: ' + '; '.join(str(item) for item in examples[:3]) +
           ' | date failures: ' + str(date_fail) +
           ' | time failures: ' + str(time_fail) +
           ' | parse rate: ' + str(round(parse_rate, 6)),
           'date is DD/MM/YYYY and time is 24-hour HH:MM; at least 99 percent of selected-year rows must parse so dropped rows cannot silently reshape the population, and unparsable rows are excluded, never imputed',
           parse_rate >= 0.99, kind='unit')

    record('collision severity uses the documented DfT code list',
           'values seen: ' + str(sorted(severity_values)) +
           ' | missing: ' + str(missing_severity) +
           ' | out of domain: ' + str(bad_severity),
           '1 Fatal, 2 Serious, 3 Slight; every non-missing value must be in that set; missing or out-of-domain values are excluded and never labelled negative',
           severity_values == {1, 2, 3} and bad_severity == 0, kind='unit')

    dow_rate = (dow_mismatch / dow_compared) if dow_compared else 1.0
    record('day of week follows the DfT calendar coding and matches the parsed date',
           'values seen: ' + str(sorted(dow_values)) +
           ' | compared rows: ' + str(dow_compared) +
           ' | mismatches: ' + str(dow_mismatch) +
           ' | mismatch rate: ' + str(round(dow_rate, 6)),
           '1 Sunday, 2 Monday, ... 7 Saturday; all seven codes present and the mismatch rate against the parsed date at or below 0.001 so a wrong weekday frame cannot hide',
           set(dow_values) <= {1, 2, 3, 4, 5, 6, 7} and len(dow_values) == 7 and dow_rate <= 0.001,
           kind='unit')

    record('collision key is present on every selected row',
           'missing identifiers: ' + str(id_missing),
           'zero missing stable collision identifiers',
           id_missing == 0)

    final = combined.loc[:, COLUMNS].reset_index(drop=True)
    source_dups = int(final.duplicated(ID_COLUMN).sum())
    if source_dups:
        final = final.drop_duplicates(ID_COLUMN, keep='first').reset_index(drop=True)
    output_dups = int(final.duplicated(ID_COLUMN).sum())
    record('collision key is unique after de-duplication',
           'source duplicate rows: ' + str(source_dups) +
           ' | output duplicate identifiers: ' + str(output_dups),
           'one row per collision; zero duplicate identifiers in the shipped rows',
           output_dups == 0)

    speed = final['speed_limit'].dropna().astype('int64')
    nonstandard = int((~speed.isin(STANDARD_SPEED_LIMITS)).sum())
    standard_fraction = float(speed.isin(STANDARD_SPEED_LIMITS).mean()) if len(speed) else 0.0
    nonstandard_values = sorted(int(value) for value in
                                speed[~speed.isin(STANDARD_SPEED_LIMITS)].unique())
    min_speed = int(speed.min()) if len(speed) else -1
    max_speed = int(speed.max()) if len(speed) else -1
    record('speed limit is a posted road limit recorded in miles per hour',
           'non-missing: ' + str(len(speed)) +
           ' | minimum: ' + str(min_speed) +
           ' | maximum: ' + str(max_speed) +
           ' | outside the standard set: ' + str(nonstandard) +
           ' | nonstandard values: ' + str(nonstandard_values) +
           ' | standard share: ' + str(round(standard_fraction, 6)),
           'speeds are integral mph values; 20, 30, 40, 50, 60 and 70 are the posted limits, 99 is the published unknown code, negative codes are mapped to blank, and at least 99 percent of non-missing values fall in that published set',
           len(speed) > 0 and min_speed >= 0 and max_speed <= 99 and standard_fraction >= 0.99,
           kind='unit')

    surface = final[SURFACE].dropna().astype('int64')
    surface_codes = sorted(int(value) for value in surface.unique())
    new_year_mask = (combined['_year'] >= 2024).to_numpy(dtype=bool)
    surface_new = combined.loc[new_year_mask, SURFACE].dropna().astype('int64')
    residue = int(surface_new.isin(list(LEGACY_SURFACE_CODES)).sum())
    new_surface_rows = int(len(surface_new))
    residue_share = (residue / new_surface_rows) if new_surface_rows else 0.0
    record('road surface condition codes follow the current specification',
           'observed codes across all shipped years: ' + str(surface_codes) +
           ' | 2024 and 2025 non-missing surface codes: ' + str(new_surface_rows) +
           ' | legacy oil-or-diesel and mud codes in 2024 and 2025 rows: ' +
           str(residue) + ' at share ' + str(round(residue_share, 6)),
           'dry, wet, snow, frost or ice and flood are the retained options; DfT removed the oil or diesel and mud options from road surface condition in the 2024 specification, so at most one percent of 2024-2025 surface codes may still be legacy codes, and any residue is reported rather than recoded',
           len(surface) > 0 and min(surface_codes) >= 1 and residue_share <= 0.01,
           kind='unit')

    hazard_populated = {year: (1.0 - (hazard_blank.get(year, 0) / float(totals.get(year, 1))))
                        for year in years_sorted}
    hazard_populated_text = ', '.join(
        str(year) + ':' + str(round(hazard_populated.get(year, 0.0), 4))
        for year in years_sorted)
    record('harmonised conditions and carriageway hazards field is populated in every selected year',
           per_year_missing +
           ' | carriageway_hazards populated share by year: ' + hazard_populated_text,
           'The live five-year bundle supplies the harmonised conditions and carriageway hazards column for every selected year; at least 90 percent of rows in each year must be non-missing, so the field is not structurally blank in the 2024 eval or 2025 holdout years. The legacy special conditions at site column is blank for most 2024-2025 rows and is not shipped.',
           bool(years_sorted) and all(hazard_populated.get(year, 0.0) >= 0.9
                                      for year in years_sorted))

    record('legacy 2011 site condition field and harmonised condition field are outside shipped inputs',
           'shipped columns: ' + ', '.join(COLUMNS) +
           ' | legacy site condition blank counts by year: ' +
           ', '.join(str(year) + ':' + str(legacy_blank.get(year, 0)) +
                     ' of ' + str(totals.get(year, 0))
                     for year in years_sorted),
           'special_conditions_at_site is the 2011-format field and carriageway_hazards is the harmonised 2024 variable; both are read only for missingness diagnostics and neither may appear in the shipped column list, so no shipped feature inherits the 2024-2025 legacy blankness.',
           LEGACY_CONDITION not in COLUMNS and HARMONISED_HAZARD not in COLUMNS)

    nonmissing_text = ', '.join(name + ' ' + str(int(final[name].notna().sum()))
                                for name in FEATURES)
    empty_features = [name for name in FEATURES
                      if int(final[name].notna().sum()) == 0]
    worst_text = ', '.join(
        name + ' worst year blank share ' + str(round(max(
            feature_blank[name].get(year, 0) / float(totals[year])
            for year in years_sorted), 4))
        for name in FEATURES)
    record('every shipped feature column carries values',
           'non-missing counts: ' + nonmissing_text +
           ' | empty feature columns: ' +
           (', '.join(empty_features) if empty_features else 'none') +
           ' | ' + worst_text,
           'no declared feature is shipped as an empty or structurally blank column, and per-year blank shares are reported so an eval or holdout year with a collapsed feature is visible',
           not empty_features)

    target_values = sorted(int(value) for value in final[TARGET].unique())
    positive_count = int(final[TARGET].sum())
    positive_rate = positive_count / len(final)
    record('target is the declared binary killed-or-seriously-injured indicator',
           'values: ' + str(target_values) +
           ' | positives: ' + str(positive_count) +
           ' | rows: ' + str(len(final)) +
           ' | rate: ' + str(round(positive_rate, 4)),
           'only 0 and 1; 1 for collision_severity 1 or 2 and 0 for 3, with no unknown outcome turned into a negative label',
           set(target_values) <= {0, 1}, kind='unit')
    record('target prevalence is inside the published collision-severity band',
           'positive rate: ' + str(round(positive_rate, 4)),
           'publisher describes roughly a 75/25 slight versus killed-or-serious split for reported collisions; accept 0.10 to 0.45 as a sanity band frozen before any modelling',
           0.10 <= positive_rate <= 0.45)

    negative_present = ', '.join(
        name + ' ' + str(int((final[name].dropna() < 0).sum()))
        for name in INTEGER_FEATURES)
    record('missing feature codes are not imputed as zero',
           'negative sentinels left: ' + negative_present +
           ' | blank counts: ' + ', '.join(
               name + ' ' + str(int(final[name].isna().sum()))
               for name in INTEGER_FEATURES),
           'no negative sentinel survives; missing cells stay blank rather than being filled with zero',
           all(int((final[name].dropna() < 0).sum()) == 0
               for name in INTEGER_FEATURES))

    record('shipped columns contain only the declared identifier, time, features and target',
           ', '.join(str(name) for name in final.columns),
           'exactly this ordered column list: ' + ', '.join(COLUMNS),
           list(final.columns) == COLUMNS)
    record('target column carries the declared target name',
           str(final.columns[-1]),
           'the final header cell must equal the declared target name ' + TARGET,
           str(final.columns[-1]) == TARGET)

    forbidden = {'number_of_casualties', 'number_of_vehicles',
                 'enhanced_severity_collision', 'collision_injury_based',
                 'collision_adjusted_severity_serious',
                 'collision_adjusted_severity_slight'}
    present_forbidden = sorted(set(COLUMNS) & forbidden)
    record('no label source or post-outcome field is shipped as an input',
           'forbidden columns present: ' +
           (', '.join(present_forbidden) if present_forbidden else 'none') +
           ' | label source shipped: ' +
           ('yes' if LABEL_SOURCE in COLUMNS else 'no'),
           'no severity, casualty-count, vehicle-count or adjusted-severity column is an input',
           not present_forbidden and LABEL_SOURCE not in COLUMNS)

    stamps = pd.to_datetime(final[TIME_COLUMN], format='%Y-%m-%dT%H:%M:%S',
                            errors='coerce')
    record('shipped event timestamps parse',
           'null timestamps: ' + str(int(stamps.isna().sum())),
           'zero null timestamps',
           int(stamps.isna().sum()) == 0)

    masks = {}
    for name, (start, end) in SPLIT_WINDOWS.items():
        masks[name] = ((stamps >= pd.Timestamp(start)) &
                       (stamps < pd.Timestamp(end))).to_numpy(dtype=bool)
    assigned = sum(masks[name].astype(int) for name in masks)
    unassigned = int((assigned == 0).sum())
    multi_assigned = int((assigned > 1).sum())
    split_counts = ', '.join(name + ': ' + str(int(masks[name].sum()))
                             for name in masks)
    record('rows fall into exactly one fixed half-open split window',
           split_counts + ' | unassigned: ' + str(unassigned) +
           ' | multiply assigned: ' + str(multi_assigned),
           'train from 2021-01-01 up to but excluding 2024-01-01, eval from 2024-01-01 up to but excluding 2025-01-01, holdout from 2025-01-01 up to but excluding 2026-01-01; no overlap and no gaps',
           unassigned == 0 and multi_assigned == 0 and
           all(int(masks[name].sum()) > 0 for name in masks))

    split_frames = {}
    for name in ('train', 'eval', 'holdout'):
        split_frames[name] = final.loc[masks[name]].sort_values(
            [TIME_COLUMN, ID_COLUMN], kind='mergesort').reset_index(drop=True)

    id_sets = [set(split_frames[name][ID_COLUMN])
               for name in ('train', 'eval', 'holdout')]
    overlaps = (len(id_sets[0] & id_sets[1]) + len(id_sets[0] & id_sets[2]) +
                len(id_sets[1] & id_sets[2]))
    record('split identifier sets are disjoint',
           'overlapping identifiers: ' + str(overlaps),
           'zero identifiers shared across train, eval and holdout',
           overlaps == 0)

    for label in ('train', 'eval', 'holdout'):
        frame = split_frames[label]
        values = sorted(int(value) for value in frame[TARGET].unique())
        positive = int(frame[TARGET].sum())
        record('split target is binary and both classes are present: ' + label,
               'rows: ' + str(len(frame)) + ' | positives: ' + str(positive) +
               ' | values: ' + str(values),
               'both 0 and 1 present and nothing else',
               len(frame) > 0 and values == [0, 1])

    paths = {'train': output / 'public' / 'train.csv',
             'eval': output / 'public' / 'eval.csv',
             'holdout': output / 'private' / 'holdout.csv'}
    for label in ('train', 'eval', 'holdout'):
        _write_csv(split_frames[label].loc[:, COLUMNS], paths[label])

    sizes_text = ', '.join(label + ': ' + str(paths[label].stat().st_size) + ' bytes'
                           for label in paths)
    record('three CSV artifacts are nonempty',
           sizes_text,
           'every written artifact is larger than zero bytes',
           all(paths[label].stat().st_size > 0 for label in paths))

    for label in ('train', 'eval', 'holdout'):
        got_header = _header(paths[label])
        record('written CSV header equals the declared schema: ' + label,
               ', '.join(got_header),
               ', '.join(COLUMNS),
               got_header == COLUMNS)
        last_header = got_header[-1] if got_header else ''
        record('written CSV header target equals the declared target name: ' + label,
               last_header,
               TARGET,
               last_header == TARGET)
        got = pd.read_csv(paths[label], dtype=str, keep_default_na=False,
                          na_filter=False, usecols=[TARGET, ID_COLUMN])
        record('written CSV row count round-trips: ' + label,
               'read back ' + str(len(got)) + ' rows against ' +
               str(len(split_frames[label])) + ' constructed',
               'identical row counts after the round trip',
               len(got) == len(split_frames[label]))
        written_target_values = sorted(got[TARGET].unique().tolist())
        record('written CSV target column is binary 0 and 1: ' + label,
               ', '.join(written_target_values),
               'exactly the two values 0 and 1',
               written_target_values == ['0', '1'])
        blank_ids = int(got[ID_COLUMN].eq('').sum())
        duplicate_ids = int(got[ID_COLUMN].duplicated().sum())
        record('written CSV identifiers are nonempty and unique: ' + label,
               'blank ' + str(blank_ids) + ' and duplicated ' + str(duplicate_ids),
               'zero blank and zero duplicated identifiers',
               blank_ids == 0 and duplicate_ids == 0)

    return checks
