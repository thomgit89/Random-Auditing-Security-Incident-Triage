#!/usr/bin/env python3
"""Read-only extraction of manuscript secondary-classifier tables from accepted Phase 4 daily rows.

Only uses existing preregistered results; does not fit models, tune policies, or read incidents.
Requires the original output_hashes.json and checks policy_daily.csv before parsing it.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

SECONDARY = ("SGD_regularized", "MultinomialNB")
POLICIES = ("fixed_000", "fixed_020", "fixed_100", "decay_linear_a50_T06", "adaptive_EWMA_tau35_k2p0")
MATCHED = {"C1": ("fixed-priority", "frozen-priority"), "C4": ("fixed_100", "frozen-random")}
EXPECTED_STREAMS = set("01234")
EXPECTED_HISTORIES = {"short", "expanded"}
EXPECTED_SEEDS = {11, 23, 47, 59, 71, 83, 97, 109, 127, 149}
EXPECTED_DAYS = set(range(13))


def _read_input(results, filename):
    path = Path(results)
    if path.is_dir():
        return (path / filename).read_bytes()
    if path.is_file() and path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            matches = [n for n in archive.namelist() if n.replace('\\', '/').split('/')[-1] == filename and '/analysis/' not in n.replace('\\','/')]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one {filename} in archive, found {len(matches)}')
            return archive.read(matches[0])
    raise FileNotFoundError(f'Not a results directory or ZIP: {path}')


def load_verified_daily(results):
    manifest = json.loads(_read_input(results, 'output_hashes.json'))
    expected = manifest.get('sha256', {}).get('policy_daily.csv')
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError('STOP: missing policy_daily.csv SHA-256 in run manifest')
    daily_bytes = _read_input(results, 'policy_daily.csv')
    actual = hashlib.sha256(daily_bytes).hexdigest()
    if actual != expected:
        raise ValueError(f'STOP: policy_daily.csv hash mismatch: expected {expected}; obtained {actual}')
    df = pd.read_csv(io.BytesIO(daily_bytes), dtype={'stream': str})
    required = {'config_id','classifier','stream','history','seed','t','day',
                'true_recall_normalized','yield_immediate','AUROC'}
    if not required.issubset(df.columns):
        raise ValueError(f'STOP: missing columns: {sorted(required-set(df.columns))}')
    subset = df[df['classifier'].isin(SECONDARY) & df['config_id'].isin(set(POLICIES) | {v for pair in MATCHED.values() for v in pair})].copy()
    if subset.duplicated(['classifier','config_id','stream','history','seed','t']).any():
        raise ValueError('STOP: duplicate classifier/policy/stream/history/seed/day')
    keys = subset[['stream','history','seed','t']].drop_duplicates()
    if set(keys.stream) != EXPECTED_STREAMS or set(keys.history) != EXPECTED_HISTORIES or set(keys.seed) != EXPECTED_SEEDS or set(keys.t) != EXPECTED_DAYS or len(keys) != 5*2*10*13:
        raise ValueError('STOP: incomplete five-stream evaluation grid')
    expect_rows = len(SECONDARY) * len(set(POLICIES) | {v for pair in MATCHED.values() for v in pair}) * len(keys)
    if len(subset) != expect_rows:
        raise ValueError(f'STOP: incomplete policy table rows {len(subset)} != {expect_rows}')
    if subset[['true_recall_normalized','yield_immediate','AUROC']].isna().any().any():
        raise ValueError('STOP: non-finite metric')
    return subset, actual


def extract(results):
    rows, source_hash = load_verified_daily(results)
    frontier = (rows[rows.config_id.isin(POLICIES)]
         .groupby(['classifier','config_id'],sort=False)[['true_recall_normalized','yield_immediate','AUROC']]
         .mean().reset_index())
    frontier = frontier.set_index(['classifier','config_id']).loc[
        pd.MultiIndex.from_product([SECONDARY,POLICIES],names=['classifier','config_id'])].reset_index()
    pairs = []
    key=['classifier','stream','history','seed','t']
    for classifier in SECONDARY:
        for history in ('short','expanded'):
            for contrast,(left,right) in MATCHED.items():
                a=rows[(rows.classifier==classifier)&(rows.history==history)&(rows.config_id==left)][key+['true_recall_normalized']]
                b=rows[(rows.classifier==classifier)&(rows.history==history)&(rows.config_id==right)][key+['true_recall_normalized']]
                joined=a.merge(b,on=key,how='outer',validate='one_to_one',indicator=True,suffixes=('_a','_b'))
                if (joined['_merge']!='both').any():
                    raise ValueError('STOP: nonmatching paired rows')
                joined['delta']=joined.true_recall_normalized_a-joined.true_recall_normalized_b
                stream_delta=joined.groupby('stream')['delta'].mean().sort_index()
                if len(stream_delta)!=5: raise ValueError('STOP: expected five streams')
                avg=float(stream_delta.mean());se=float(stream_delta.std(ddof=1)/np.sqrt(5));margin=float(tdist.ppf(.975,df=4)*se)
                pairs.append({'classifier':classifier,'history':history,'contrast':contrast,'estimate':avg,'ci_low':avg-margin,'ci_high':avg+margin,'positive_streams':int((stream_delta>0).sum()),'n_streams':5})
    matched = pd.DataFrame(pairs)
    return frontier, matched, source_hash


def _tex_escape(s):
    return str(s).replace('_', r'\_')


def export(frontier, matched, output):
    output = Path(output);output.mkdir(parents=True,exist_ok=True)
    frontier.to_csv(output/'secondary_classifier_frontier.csv',index=False,float_format='%.15g')
    matched.to_csv(output/'secondary_classifier_matched_controls.csv',index=False,float_format='%.15g')
    f_lines=[r'\begin{tabular}{llrrr}',r'Classifier & Policy & NR@10\% & Detection yield & AUROC \\']
    for r in frontier.itertuples(index=False):
        f_lines.append(f'{_tex_escape(r.classifier)} & {_tex_escape(r.config_id)} & {r.true_recall_normalized:.4f} & {r.yield_immediate:.4f} & {r.AUROC:.4f} '+r'\\')
    f_lines.append(r'\end{tabular}')
    (output/'secondary_classifier_frontier.tex').write_text('\n'.join(f_lines)+'\n',encoding='utf-8')
    m_lines=[r'\begin{tabular}{lllrrr}',r'Classifier & History & Control & Mean difference & 95\% CI & Positive streams \\']
    for r in matched.itertuples(index=False):
        m_lines.append(f'{_tex_escape(r.classifier)} & {r.history} & {r.contrast} & {r.estimate:+.3f} & [{r.ci_low:+.3f}, {r.ci_high:+.3f}] & {r.positive_streams}/5 '+r'\\')
    m_lines.append(r'\end{tabular}')
    (output/'secondary_classifier_matched_controls.tex').write_text('\n'.join(m_lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',required=True,help='Frozen Phase 4 results directory or ZIP containing policy_daily.csv and output_hashes.json')
    p.add_argument('--output',required=True,help='Separate directory for derived tables; never inside frozen results')
    a=p.parse_args()
    results_path=Path(a.results).resolve(); out=Path(a.output).resolve()
    if out==results_path or results_path in out.parents:
        p.error('STOP: output must be outside the immutable results directory')
    f,m,h=extract(a.results)
    export(f,m,a.output)
    print(f'SHA-256 verified policy_daily.csv: {h}')
    print(f'Reproduced {len(f)} secondary-frontier and {len(m)} matched-control table rows')


if __name__=='__main__':
    main()
