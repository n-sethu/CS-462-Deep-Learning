"""Frozen-output CIFAR-10 audit and gated member-count pilot."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import risk_curve
from .validation import sha

ROOT = Path('results/margin_followup')
REPLICATION = Path('results/replication')
OUTPUTS = ('margin', 'confidence', 'entropy', 'mutual_information',
           'temperature_confidence', 'A_lr', 'A_mlp_selected')
FEATURES = ('B_mlp_selected', 'margin_mean_novelty')
WEIGHTS = (0., .01, .025, .05, .1, .2, .4, .8)
MEMBERS = ('model_1_novelty', 'model_2_novelty', 'model_3_novelty')
SPLIT = Path('splits/cifar10_seed42.npz')
MARGIN = 'margin'


def table(path, sources):
    if not path.exists():
        path = path.with_suffix('.csv.gz')
    sources[str(path)] = sha(path)
    frame = pd.read_csv(path).set_index('id')
    if not frame.index.is_unique:
        raise ValueError(f'Duplicate image IDs in {path}')
    return frame.sort_index()


def aligned(work, split, ids, sources):
    if split == 'val':
        features = work / 'validation/val_features.csv'
        scores = work / 'validation/validation_scores.csv'
    else:
        features = work / 'final/clean/features.csv'
        scores = work / 'final/clean/scores.csv'
    features, scores = table(features, sources), table(scores, sources)
    for index in (features.index, scores.index):
        np.testing.assert_array_equal(index, np.sort(ids))
    np.testing.assert_array_equal(features.error, scores.error)
    np.testing.assert_array_equal(features.error, features.prediction.ne(features.label))
    np.testing.assert_allclose(scores.margin, -features.margin, atol=1e-14, rtol=0)
    return features, scores


def scale(train, columns):
    values = train[list(columns)].to_numpy()
    mean, std = values.mean(axis=0), values.std(axis=0)
    return dict(columns=list(columns), mean=mean.tolist(), std=np.where(std > 0, std, 1).tolist())


def fusion(features, scores, scaling, weight):
    if weight == 0:
        return scores.margin.to_numpy()
    columns = scaling['columns']
    novelty = ((features[columns[1:]].to_numpy() - np.asarray(scaling['mean'][1:]))
               / np.asarray(scaling['std'][1:])).mean(axis=1)
    margin_risk = (scores.margin.to_numpy() + scaling['mean'][0]) / scaling['std'][0]
    return margin_risk + weight * novelty


def fit_fusion(train, features, scores, combinations):
    candidates = []
    for members in combinations:
        scaling = scale(train, ('margin', *members))
        for weight in WEIGHTS:
            values = fusion(features, scores, scaling, weight)
            aurc = risk_curve(features.error, values, features.index).mean()
            candidates.append((float(aurc), weight, tuple(members), scaling))
    aurc, weight, _, scaling = min(candidates, key=lambda result: result[:3])
    return dict(scaling=scaling, weight=weight, validation_aurc=aurc)


def works(replication):
    for index in range(1, 11):
        yield index, replication / f'ensemble_{index:02d}/results'


def write_record(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen protocol differs at {path}. Choose a new output directory.')
        return
    with path.open('x') as handle:
        json.dump(value, handle, indent=2)


def freeze(replication, root, member_pilot):
    sources = {str(path): sha(path) for path in (SPLIT, Path(__file__), Path('src/metrics.py'))}
    with np.load(SPLIT) as splits:
        train_ids, val_ids = splits['detector_train'], splits['val']
        if len(set(train_ids) | set(val_ids) | set(splits['train'])) != 50000:
            raise ValueError('Development splits overlap or are incomplete')
    choices = {}
    for index, work in works(replication):
        train = table(work / 'validation/detector_train_features.csv', sources)
        np.testing.assert_array_equal(train.index, np.sort(train_ids))
        val, scores = aligned(work, 'val', val_ids, sources)
        objectives = {name: float(risk_curve(val.error, scores[name], val.index).mean())
                      for name in OUTPUTS}
        choice = dict(output=min(OUTPUTS, key=objectives.get), validation_aurcs=objectives,
                      mean=fit_fusion(train, val, scores, [('mean_novelty',)]))
        if member_pilot:
            choice['members'] = {str(count): fit_fusion(train, val, scores,
                itertools.combinations(MEMBERS, count)) for count in (1, 2, 3)}
        choices[str(index)] = choice
    name = 'members_frozen.json' if member_pilot else 'frozen.json'
    write_record(root / name, dict(sources=sources, choices=choices))


def evaluate(replication, root, stage):
    member_pilot = stage == 'members'
    frozen = None
    if stage != 'cached':
        path = root / ('members_frozen.json' if member_pilot else 'frozen.json')
        frozen = json.loads(path.read_text())
        for source, digest in frozen['sources'].items():
            if sha(source) != digest:
                raise ValueError(f'Frozen source changed: {source}')
    sources, rows, boot_rows = {}, [], []
    for index, work in works(replication):
        features, scores = aligned(work, 'test', np.arange(10000), sources)
        risks = {MARGIN: scores.margin, 'B_mlp_selected': scores.B_mlp_selected}
        if frozen:
            choice = frozen['choices'][str(index)]
            risks['selected_output'] = scores[choice['output']]
            model = choice['mean']
            risks['margin_mean_novelty'] = fusion(features, scores, model['scaling'], model['weight'])
            if member_pilot:
                for count, selected in choice['members'].items():
                    risks[f'members_{count}'] = fusion(features, scores, selected['scaling'], selected['weight'])
        for subset, mask in [('all', np.ones(len(features), dtype=bool)),
                             ('confident_unanimous', features.unanimous & features.confidence.ge(.9))]:
            labels, ids = features.error[mask].to_numpy(), features.index[mask].to_numpy()
            kept = int(np.ceil(.9 * len(ids)))
            accepted, values = {}, {}
            for name, risk in risks.items():
                risk = np.asarray(risk)[mask]
                curve = risk_curve(labels, risk, ids)
                order = np.lexsort((ids, risk))
                accepted[name] = set(ids[order[:kept]][labels[order[:kept]] == 1])
                values[name] = curve.mean(), len(accepted[name])
                rows.append(dict(ensemble=index, subset=subset, score=name, n=len(ids),
                                 total_errors=int(labels.sum()), kept90=kept,
                                 aurc=values[name][0], errors90=values[name][1]))
            contrasts = [('B_mlp_selected', MARGIN)]
            if frozen:
                contrasts = list(itertools.product(FEATURES, (MARGIN, 'selected_output')))
            if member_pilot:
                contrasts += [('members_3', 'members_1'), ('members_2', 'members_1'),
                              ('members_3', 'members_2'), ('members_3', 'selected_output')]
            for model, ref in contrasts:
                boot_rows.append(dict(ensemble=index, subset=subset, model=model, reference=ref,
                    delta_aurc=values[model][0] - values[ref][0],
                    delta_errors90=values[model][1] - values[ref][1],
                    newly_rejected=len(accepted[ref] - accepted[model]),
                    newly_accepted=len(accepted[model] - accepted[ref])))
    pd.DataFrame(rows).to_csv(root / f'{stage}_metrics.csv', index=False)
    pairs = pd.DataFrame(boot_rows)
    pairs.to_csv(root / f'{stage}_pairs.csv', index=False)
    write_record(root / f'{stage}_test_sources.json', sources)
    summary = summarize(pairs)
    summary.to_csv(root / f'{stage}_summary.csv', index=False)
    print(summary.to_string(index=False))
    if stage == 'screen':
        qualified = []
        for (subset, model), group in summary.groupby(['subset', 'model']):
            minimum = 5 if subset == 'all' else 3
            passing = (group.delta_aurc_hi < 0) & (group.delta_errors90_hi < 0) & (group.delta_errors90 <= -minimum)
            if passing.all():
                qualified.append(dict(subset=subset, model=model))
        write_record(root / 'gate.json', dict(pass_screen=bool(qualified), qualifiers=qualified))
        print('Member pilot gate:', bool(qualified))


def summarize(pairs):
    draws = np.random.default_rng(20261203).integers(0, 10, size=(10000, 10))
    rows = []
    for key, group in pairs.groupby(['subset', 'model', 'reference']):
        group = group.sort_values('ensemble')
        if group.ensemble.tolist() != list(range(1, 11)):
            raise ValueError('All ten paired replications are required')
        row = dict(zip(('subset', 'model', 'reference'), key))
        for metric in ('delta_aurc', 'delta_errors90'):
            values = group[metric].to_numpy()
            lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
            row.update({metric: values.mean(), f'{metric}_lo': lo,
                        f'{metric}_hi': hi, f'{metric}_wins': int((values < 0).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cached', 'freeze', 'screen', 'members'))
    parser.add_argument('--replication', type=Path, default=REPLICATION)
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'freeze':
        freeze(args.replication, args.output, member_pilot=False)
        return
    if args.stage == 'members':
        gate = json.loads((args.output / 'gate.json').read_text())
        if not gate['pass_screen']:
            print('Screen did not meet the compute criterion. Member pilot skipped.')
            return
        freeze(args.replication, args.output, member_pilot=True)
    evaluate(args.replication, args.output, args.stage)


if __name__ == '__main__':
    main()
