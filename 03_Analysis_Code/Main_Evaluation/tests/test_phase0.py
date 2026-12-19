import pandas as pd
import pytest
from research.phase0 import (EVAL_DAYS, organization_bucket, build_splits,
                             verify_source_checksum, run_phase0, MINIMUM_PRIMARY, MINIMUM_FALLBACK)


def make_data(n_per_org=110, orgs_per_group=3, missing_group=None, dominant=False):
    orgs = {i: [] for i in range(6)}
    j = 0
    while any(len(x) < orgs_per_group for x in orgs.values()):
        o = f'org-{j}'
        bucket = organization_bucket(o)
        if len(orgs[bucket]) < orgs_per_group:
            orgs[bucket].append(o)
        j += 1
    rows = []
    for day in ('2024-06-02', '2024-06-03', *EVAL_DAYS):
        for bucket, names in orgs.items():
            if missing_group is not None and bucket == missing_group and day in EVAL_DAYS:
                continue
            for oi, org in enumerate(names):
                n = (n_per_org * 4 if dominant and oi == 0 else n_per_org)
                for i in range(n):
                    rows.append({'incident_key': f'{day}-{org}-{i}', 'org_key': org,
                                 'ts': day, 'y': i % 2})
    return pd.DataFrame(rows)


def test_heldout_development_orgs_are_disjoint():
    _, assignments, diag = build_splits(make_data())
    dev = set(assignments.loc[assignments.split.eq('development'), 'org_key'])
    eva = set(assignments.loc[assignments.split.eq('evaluation'), 'org_key'])
    assert dev.isdisjoint(eva) and diag['status'] == 'PASS'
    assert diag['evaluation_group_count'] == 5


def test_history_counts_and_coverage_are_recorded():
    _, _, diag = build_splits(make_data())
    h = diag['history_period_counts_by_group']
    assert h['pre_2024_06_03']['0']['incidents'] == 330
    assert h['pre_2024_06_04']['0']['incidents'] == 660
    assert diag['history_to_group_coverage']['pre_2024_06_03']['0']['seen_in_history'] == 3


def test_dev_stream_all_13_days_no_june_3():
    counts, _, diag = build_splits(make_data())
    dev = counts[counts.group.eq('dev')]
    assert len(dev) == 13 and set(dev.day) == set(EVAL_DAYS)
    assert '2024-06-03' not in set(dev.day)
    assert diag['development_days'] == list(EVAL_DAYS)


def test_one_dominated_eval_passes_two_fail():
    base = make_data(n_per_org=40)

    def boost(df, groups):
        parts = [df]
        for group in groups:
            org = df.loc[(df.org_key.map(organization_bucket) == group + 1) &
                         (df.ts == EVAL_DAYS[0]), 'org_key'].iloc[0]
            selected = df[(df.org_key == org) & df.ts.isin(EVAL_DAYS)]
            for j in range(5):
                extra = selected.copy()
                extra['incident_key'] = extra.incident_key + f'-extra{j}'
                parts.append(extra)
        return pd.concat(parts, ignore_index=True)
    c1, _, d1 = build_splits(boost(base, [0]))
    assert d1['status'] == 'PASS' and c1[c1.group.eq('0')].dominated.all()
    assert d1['non_dominated_evaluation_stream_count'] == 4
    _, _, d2 = build_splits(boost(base, [0, 1]))
    assert d2['status'] == 'FAIL' and d2['non_dominated_evaluation_stream_count'] == 3


def test_daily_dominance_over_half_not_gate():
    df = make_data(n_per_org=40)
    org = df.loc[(df.org_key.map(organization_bucket) == 1) & (df.ts == EVAL_DAYS[0]), 'org_key'].iloc[0]
    selected = df[(df.org_key == org) & (df.ts == EVAL_DAYS[0])]
    copies = []
    for j in range(4):
        extra = selected.copy()
        extra['incident_key'] += f'-extra{j}'
        copies.append(extra)
    counts, _, diag = build_splits(pd.concat([df, *copies], ignore_index=True))
    assert counts.dominant_org_share.max() > .5
    assert diag['status'] == 'PASS' and not diag['dominated_streams']


def test_org_maps_to_one_bucket_across_all_splits():
    _, assignments, _ = build_splits(make_data())
    assert assignments.groupby('org_key').bucket.nunique().max() == 1
    assert assignments.groupby('org_key').split.nunique().max() == 1
    assert assignments.groupby('org_key').group.nunique().max() == 1


def test_predeclared_100_to_50_fallback_and_no_below_50():
    _, _, d = build_splits(make_data(n_per_org=20))
    assert d['status'] == 'PASS' and d['minimum_applied'] == MINIMUM_FALLBACK
    _, _, d2 = build_splits(make_data(n_per_org=15))
    assert d2['status'] == 'FAIL' and d2['minimum_applied'] == MINIMUM_FALLBACK
    _, _, d3 = build_splits(make_data(n_per_org=40))
    assert d3['minimum_applied'] == MINIMUM_PRIMARY


def test_checksum_mismatch_fails_before_ingestion(tmp_path):
    source = tmp_path/'GUIDE_Train.csv'
    source.write_text('wrong content')
    with pytest.raises(ValueError, match='SOURCE SHA-256 MISMATCH'):
        verify_source_checksum(source)
    with pytest.raises(ValueError, match='SOURCE SHA-256 MISMATCH'):
        run_phase0(source, tmp_path/'out', tmp_path/'config.json')
    assert not (tmp_path/'out').exists()


def test_missing_authentic_csv_is_not_silently_replaced(tmp_path):
    with pytest.raises(FileNotFoundError, match='Full GUIDE_Train.csv required'):
        run_phase0(tmp_path/'GUIDE_Train.csv', tmp_path/'out', tmp_path/'config.json')
