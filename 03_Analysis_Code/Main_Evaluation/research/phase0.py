"""Phase 0: prespecified organization-held-out development and evaluation streams.

No feasibility output is used to select groups, thresholds, or dates.
"""
import json
from pathlib import Path
import hashlib
import pandas as pd
from .ingest import prepare
from .common import dump, sha

EXPECTED_SHA256 = '3d6c286e1353236b3457a011a20cb9a8cec26a589ab685dab31dad261d47b8c3'
EVAL_DAYS = tuple(pd.date_range('2024-06-04', '2024-06-16', freq='D').strftime('%Y-%m-%d'))
DEV_DAYS = EVAL_DAYS

EVAL_K = 5
DEV_D = 1
TOTAL_BUCKETS = EVAL_K + DEV_D
DOMINANCE_LIMIT = 0.50
MINIMUM_PRIMARY = 100
MINIMUM_FALLBACK = 50


def organization_bucket(org, k=TOTAL_BUCKETS):
    return int.from_bytes(hashlib.sha256(str(org).encode('utf-8')).digest()[:8], 'big') % k


def verify_source_checksum(source, expected=EXPECTED_SHA256):
    actual = sha(source)
    if actual.lower() != expected.lower():
        raise ValueError(f'SOURCE SHA-256 MISMATCH: expected {expected}; observed {actual}. STOP: do not run ingestion.')
    return actual


def build_splits(incidents):
    """Prespecified disjoint organization streams and stream-level balance gate."""
    f = incidents[['incident_key', 'org_key', 'ts', 'y']].copy()
    f['day'] = pd.to_datetime(f.ts, utc=True).dt.strftime('%Y-%m-%d')
    f['bucket'] = f.org_key.map(organization_bucket)
    f['split'] = f.bucket.map(lambda x: 'development' if x == 0 else 'evaluation')
    f['group'] = f.bucket.map(lambda x: 'dev' if x == 0 else str(x - 1))
    streams = f[f.day.isin(EVAL_DAYS)].copy()
    groups = ['dev'] + [str(i) for i in range(EVAL_K)]
    grid = pd.MultiIndex.from_product([groups, EVAL_DAYS], names=['group', 'day'])
    counts = (streams.groupby(['group', 'day']).agg(
        incidents=('y', 'size'), positives=('y', 'sum'), organizations=('org_key', 'nunique'))
        .reindex(grid, fill_value=0).reset_index())
    per_day_org = streams.groupby(['group', 'day', 'org_key']).size()
    maximum = per_day_org.groupby(level=['group', 'day']).max().rename('dominant_org_incidents')
    counts = counts.merge(maximum.reset_index(), on=['group', 'day'], how='left')
    counts['dominant_org_incidents'] = counts.dominant_org_incidents.fillna(0).astype(int)
    counts['dominant_org_share'] = counts.dominant_org_incidents / counts.incidents.where(counts.incidents.ne(0), 1)
    total_org = streams.groupby(['group', 'org_key']).size().rename('incidents')
    totals = streams.groupby('group').size()
    total_dominance = {g: (float(total_org.loc[g].max() / totals.loc[g]) if g in totals.index else 0.0)
                       for g in groups}
    dominated = {g: total_dominance[g] > DOMINANCE_LIMIT for g in groups}
    counts['stream_dominant_org_share'] = counts.group.map(total_dominance)
    counts['dominated'] = counts.group.map(dominated)
    minimum = MINIMUM_PRIMARY if counts.incidents.ge(MINIMUM_PRIMARY).all() else MINIMUM_FALLBACK
    counts['minimum_required'] = minimum
    counts['size_pass'] = counts.incidents.ge(minimum)
    counts['gate_pass'] = counts.size_pass
    histories = {}
    coverage = {}
    for cutoff, name in [('2024-06-03', 'pre_2024_06_03'), ('2024-06-04', 'pre_2024_06_04')]:
        h = f[f.day.lt(cutoff)]
        histories[name] = {}
        coverage[name] = {}
        h_org = set(h.org_key)
        for g in groups:
            sub = h[h.group.eq(g)]
            histories[name][g] = {'incidents': int(len(sub)), 'positives': int(sub.y.sum()),
                                   'organizations': int(sub.org_key.nunique())}
            orgs = set(streams.loc[streams.group.eq(g), 'org_key'])
            seen = len(orgs & h_org)
            coverage[name][g] = {'evaluation_organizations': len(orgs), 'seen_in_history': seen,
                                  'unseen_in_history': len(orgs)-seen,
                                  'coverage_fraction': seen/len(orgs) if orgs else None}
    clean_eval = sum(not dominated[str(i)] for i in range(EVAL_K))
    passed = bool(counts.size_pass.all() and not dominated['dev'] and clean_eval >= 4)
    dev = streams[streams.group.eq('dev')]
    diagnostics = {
        'status': 'PASS' if passed else 'FAIL',
        'evaluation_group_count': EVAL_K, 'development_bucket_count': DEV_D,
        'hash_bucket_count': TOTAL_BUCKETS, 'development_bucket_ids': [0],
        'evaluation_bucket_ids': list(range(DEV_D, TOTAL_BUCKETS)),
        'development_days': list(EVAL_DAYS), 'evaluation_days': list(EVAL_DAYS),
        'development_stream_group': 'dev',
        'development_incidents': int(len(dev)), 'development_positives': int(dev.y.sum()),
        'development_organizations': int(dev.org_key.nunique()),
        'minimum_primary': MINIMUM_PRIMARY, 'minimum_fallback': MINIMUM_FALLBACK,
        'minimum_applied': minimum, 'fallback_used': minimum == MINIMUM_FALLBACK,
        'dominant_organization_max_fraction': DOMINANCE_LIMIT,
        'balance_rule': 'largest organization share of each stream total over June 4-16; daily shares descriptive',
        'stream_total_dominant_org_share': total_dominance,
        'dominated_streams': [g for g in groups if dominated[g]],
        'non_dominated_evaluation_stream_count': clean_eval,
        'phase4_reporting': 'report with and without dominated evaluation streams',
        'history_period_counts_by_group': histories,
        'history_to_group_coverage': coverage,
        'organization_assignment': 'sha256(OrgId) first 8 bytes modulo 6; bucket 0 development; buckets 1-5 evaluation',
    }
    return counts, f[['incident_key', 'org_key', 'day', 'split', 'group', 'bucket']], diagnostics

def split_groups(incidents, minimum=100, initial_k=5, minimum_k=5):
    """Compatibility entry point; fixed prespecified design only."""
    if (minimum, initial_k, minimum_k) != (100, 5, 5):
        raise ValueError('Phase 0 fixed parameters cannot be overridden')
    counts, assignments, diag = build_splits(incidents)
    if diag['status'] != 'PASS':
        raise ValueError('Phase 0 gate failed: fixed streams violate size or stream-level balance requirements')
    return EVAL_K, counts, assignments.loc[assignments.split.eq('evaluation'), ['incident_key', 'group']]


def run_phase0(source, output, config_path):
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise FileNotFoundError(f'Full GUIDE_Train.csv required: {source}')

    actual_hash = verify_source_checksum(source)
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    config['incident_hash_modulo'] = 1
    output.mkdir(parents=True, exist_ok=True)
    path, integrity = prepare(source, output/'ingestion'/'incidents.sqlite', config, source_sha256=actual_hash)
    frame = pd.read_csv(path, usecols=['incident_key', 'org_key', 'ts', 'y'])
    counts, assignments, diag = build_splits(frame)
    counts.to_csv(output/'phase0_group_daily_counts.csv', index=False)
    assignments.to_csv(output/'phase0_organization_assignments.csv', index=False)
    diag.update(full_source_sha256=actual_hash, incident_hash_modulo=1,
                feature_columns=config['available_feature_columns'],
                evaluation_group_daily_counts='phase0_group_daily_counts.csv')
    dump(output/'phase0_splits.json', diag)
    if diag['status'] != 'PASS':
        raise ValueError('Phase 0 gate failed: see phase0_splits.json and phase0_group_daily_counts.csv; do not proceed')
    return counts
