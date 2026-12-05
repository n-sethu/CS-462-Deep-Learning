"""Exploratory four-way selective classification ablation with frozen CNNs."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from .adaptation import DevelopmentNoise, fit_mixture_mlp, verify
from .extension_methods import add_targets, load_npz, make_features
from .final_evaluation import load_models
from .metrics import risk_curve
from .validation import output_features, sha

ROOT = Path('results/logit_ablation')
CONDITIONS = ['clean', 'gaussian_noise_1', 'gaussian_noise_3', 'gaussian_noise_5']
OUTPUTS = ['confidence', 'entropy', 'margin', 'mutual_information']
NOVELTY = ['mean_novelty', 'max_novelty', 'novelty_variation']
FEATURE_SETS = ['outputs', 'mean', 'mean_max', 'mean_max_std']
SEVERITY_DECISION_ERRORS = 5  # Per 10,000 clean test images, at 90% coverage.


def read_table(path):
    if not path.exists():
        path = path.with_suffix('.csv.gz')
    return pd.read_csv(path)


def read_outputs(path):
    if not path.exists():
        path = path.with_name(path.stem + '_outputs.npz')
    with np.load(path) as data:
        return data['id'], data['label'], data['logits']


def noise_outputs(dataset, models, ids, condition, split_code, config, device, geometry):
    severity = int(condition.rsplit('_', 1)[1])
    samples = DevelopmentNoise(dataset, ids, severity, split_code, config)
    loader = DataLoader(samples, batch_size=128, num_workers=2)
    logits, features, labels = [], [], []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            outputs = [model(images, return_features=True) for model in models]
            logits.append(torch.stack([output[0] for output in outputs], dim=1).cpu().numpy())
            features.append(torch.stack([output[1] for output in outputs], dim=1).cpu().numpy())
            labels.append(targets.numpy())
    outputs = ids, np.concatenate(labels), np.concatenate(logits)
    table = add_targets(make_features(ids, outputs[2], np.concatenate(features), geometry), outputs[1])
    return outputs, table


def design(table, outputs, ids):
    cache_ids, labels, logits = outputs
    np.testing.assert_array_equal(cache_ids, ids)
    table = table.set_index('id')
    assert table.index.is_unique
    table = table.loc[ids].reset_index()
    np.testing.assert_array_equal(labels, table.label)
    features = output_features(logits)
    for name in ('prediction', 'unanimous'):
        np.testing.assert_array_equal(features[name], table[name])
    np.testing.assert_array_equal(table.error, features['prediction'] != labels)
    np.testing.assert_allclose(features['confidence'], table.confidence, atol=5e-5, rtol=0)
    x = np.column_stack([logits.reshape(len(ids), 30), *[features[name] for name in OUTPUTS],
                         table[NOVELTY].to_numpy()])
    assert np.isfinite(x).all()
    return table, x


def development(work, split, ids, split_code, config, device, sources, checkpoint_manifest, target):
    tables, designs = [], []
    models = None
    for condition in CONDITIONS:
        folder = work / 'adaptation/development' / split
        source_table = folder / f'{condition}.csv'
        table = read_table(source_table)
        if condition == 'clean':
            source_cache = work / 'validation' / f'{split}.npz'
            if not source_cache.exists():
                source_cache = source_cache.with_name(f'{split}_outputs.npz')
            outputs = read_outputs(source_cache)
        else:
            source_cache = folder / f'{condition}.npz'
            if source_cache.exists():
                rows, labels, logits = read_outputs(source_cache)
                np.testing.assert_array_equal(rows, np.arange(len(ids)))
                outputs = ids, labels, logits
            else:
                if models is None:
                    models = load_models(checkpoint_manifest, device)
                    dataset = CIFAR10('data', train=True, download=False)
                    geometry_path = work / 'validation/novelty_stats.npz'
                    geometry = load_npz(geometry_path)
                    sources[str(geometry_path)] = sha(geometry_path)
                outputs, regenerated = noise_outputs(dataset, models, ids, condition, split_code, config, device, geometry)
                saved = table.set_index('id').loc[ids]
                np.testing.assert_array_equal(saved.label, regenerated.label)
                np.testing.assert_allclose(saved.confidence, regenerated.confidence, atol=.005, rtol=0)
                changed = int((saved.prediction.to_numpy() != regenerated.prediction).sum())
                print(split, condition, 'regenerated prediction changes', changed, flush=True)
                table = regenerated
                source_cache = target / f'{split}-{condition}.npz'
                np.savez_compressed(source_cache, id=outputs[0], label=outputs[1], logits=outputs[2],
                                    novelty=table[NOVELTY].to_numpy())

        for path in (source_cache, source_table if source_table.exists() else source_table.with_suffix('.csv.gz')):
            if path is not None:
                sources[str(path)] = sha(path)
        table, design_matrix = design(table, outputs, ids)
        tables.append(table.assign(condition=condition))
        designs.append(design_matrix)
    return pd.concat(tables, ignore_index=True), np.concatenate(designs)


def predict(state, x):
    model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 1)).eval()
    model.load_state_dict(state)
    with torch.inference_mode():
        return model(torch.as_tensor(x, dtype=torch.float32)).sigmoid().numpy().ravel()


def worker(index, device):
    work = Path('results') if index == 0 else Path(f'results/replication/ensemble_{index:02d}/results')
    target = ROOT / f'ensemble_{index:02d}'
    target.mkdir(parents=True, exist_ok=True)
    config_path = Path('configs/adaptation.json')
    config = json.loads(config_path.read_text())
    split_path = Path('splits/cifar10_seed42.npz')
    manifest = json.loads((work / 'validation/cache_manifest.json').read_text())
    assert sha(split_path) == manifest['split_sha256']
    verify(manifest['checkpoints'])
    sources = {str(path): sha(path) for path in (config_path, split_path, Path(__file__),
               Path('src/adaptation.py'), Path('src/metrics.py'), Path('src/validation.py'))}
    sources.update(manifest['checkpoints'])
    with np.load(split_path) as splits:
        train, val = splits['detector_train'], splits['val']
        assert len(set(train) | set(val) | set(splits['train'])) == 50000
    dt, tx = development(work, 'detector_train', train, 1, config, device, sources, manifest, target)
    vt, vx = development(work, 'val', val, 2, config, device, sources, manifest, target)
    selected = {}
    for regime, conditions in [('clean_trained', ['clean']), ('noise_adapted', CONDITIONS)]:
        fit_rows = dt.condition.isin(conditions)
        val_rows = vt.condition.isin(conditions)
        fit_config = dict(config, development_conditions=conditions)
        for offset, name in enumerate(FEATURE_SETS):
            width = 34 + offset
            scaler = StandardScaler().fit(tx[fit_rows, :width])
            x_train = scaler.transform(tx[fit_rows, :width])
            x_val = scaler.transform(vx[val_rows, :width])
            candidates = []
            for seed in config['mlp_seeds']:
                state, _, info = fit_mixture_mlp(x_train, dt.error[fit_rows].to_numpy(),
                                                 x_val, vt[val_rows], seed, fit_config)
                candidates.append((info['validation_objective'], seed))
                torch.save(dict(state=state, mean=scaler.mean_, scale=scaler.scale_, width=width,
                                seed=seed, **info), target / f'{regime}-{name}-{seed}.pt')
            selected[regime, name] = min(candidates)[1]
            print(index, regime, name, min(candidates), flush=True)
    frozen = {f'{regime}-{name}': seed for (regime, name), seed in selected.items()}
    checkpoints = {p.name: sha(p) for p in target.glob('*.pt')}
    (target / 'frozen.json').write_text(json.dumps(dict(selected=frozen, sources=sources,
        checkpoints=checkpoints, torch=torch.__version__, numpy=np.__version__), indent=2))
    rows = []
    for condition in CONDITIONS:
        cache_path = work / 'final' / f'{condition}.npz'
        if not cache_path.exists():
            cache_path = cache_path.with_name(f'{condition}_outputs.npz')
        feature_path = work / 'final' / condition / 'features.csv'
        if not feature_path.exists():
            feature_path = feature_path.with_suffix('.csv.gz')
        for path in (cache_path, feature_path):
            sources[str(path)] = sha(path)
        table, x = design(read_table(feature_path), read_outputs(cache_path), np.arange(10000))
        masks = {'all': np.ones(len(table), dtype=bool),
                 'confident_unanimous': table.unanimous & table.confidence.ge(.9)}
        for (regime, name), best_seed in selected.items():
            for seed in config['mlp_seeds']:
                path = target / f'{regime}-{name}-{seed}.pt'
                assert sha(path) == checkpoints[path.name]
                saved = torch.load(path, weights_only=False, map_location='cpu')
                score = predict(saved['state'], (x[:, :saved['width']] - saved['mean']) / saved['scale'])
                for subset, mask in masks.items():
                    ids, errors = table.id[mask], table.error[mask]
                    curve = risk_curve(errors, score[mask], ids)
                    kept = int(np.ceil(.9 * len(errors)))
                    rows.append(dict(ensemble=index, regime=regime, condition=condition,
                        subset=subset, feature_set=name, seed=seed, selected=seed == best_seed,
                        n=len(errors), errors=int(errors.sum()), kept90=kept,
                        aurc=curve.mean(), errors90=round(curve[kept-1] * kept)))
    (target / 'evaluated_sources.json').write_text(json.dumps(sources, indent=2))
    temporary = target / 'metrics.tmp.csv'
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(target / 'metrics.csv')


def summarize():
    frames = [pd.read_csv(ROOT / f'ensemble_{index:02d}/metrics.csv') for index in range(11)]
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(ROOT / 'all_metrics.csv', index=False)
    comparison_rows = []
    keys = ['ensemble', 'regime', 'condition', 'subset']
    for key, data in metrics[metrics.selected].groupby(keys):
        data = data.set_index('feature_set', verify_integrity=True)
        for before, after in zip(FEATURE_SETS, FEATURE_SETS[1:]):
            row = dict(zip(keys, key))
            row.update(contrast=f'{after} minus {before}', n=data.at[before, 'n'],
                       errors=data.at[before, 'errors'], baseline_errors90=data.at[before, 'errors90'])
            for metric in ('aurc', 'errors90'):
                row['delta_' + metric] = data.at[after, metric] - data.at[before, metric]
            comparison_rows.append(row)
    comparisons = pd.DataFrame(comparison_rows)
    comparisons.to_csv(ROOT / 'per_ensemble_changes.csv', index=False)
    draws = np.random.default_rng(20261202).integers(0, 10, size=(10000, 10))
    summary = []
    summary_keys = ['regime', 'condition', 'subset', 'contrast']
    for key, data in comparisons[comparisons.ensemble.ne(0)].groupby(summary_keys):
        data = data.sort_values('ensemble')
        assert data.ensemble.tolist() == list(range(1, 11))
        row = dict(zip(summary_keys, key))
        row.update(mean_n=data.n.mean(), mean_errors=data.errors.mean(),
                   mean_baseline_errors90=data.baseline_errors90.mean())
        for metric in ('delta_aurc', 'delta_errors90'):
            values = data[metric].to_numpy()
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
            row.update({metric: values.mean(), metric + '_lo': low, metric + '_hi': high,
                        metric + '_wins': int((values < 0).sum())})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(ROOT / 'summary.csv', index=False)
    headline = summary[summary.contrast.eq('mean_max_std minus mean_max')]
    lines = ['# Per-member logit ablation', '',
             'Exploratory evaluation on previously inspected CIFAR-10/CIFAR-10-C images. '
             'Intervals resample the ten paired ensembles conditional on the shared images and splits. '
             'The original ensemble is shown separately in the per-ensemble CSV.', '',
             '| Training | Test | Subset | Mean total errors | ΔAURC × 1,000 (95% CI) | Δerrors at 90% (95% CI) | AURC wins |',
             '|---|---|---|---:|---:|---:|---:|']
    for row in headline.itertuples():
        lines.append(f'| {row.regime} | {row.condition} | {row.subset} | {row.mean_errors:.1f} | '
                     f'{1000*row.delta_aurc:+.3f} [{1000*row.delta_aurc_lo:+.3f}, {1000*row.delta_aurc_hi:+.3f}] | '
                     f'{row.delta_errors90:+.1f} [{row.delta_errors90_lo:+.1f}, {row.delta_errors90_hi:+.1f}] | '
                     f'{row.delta_aurc_wins}/10 |')
    primary = headline.query("regime == 'clean_trained' and condition == 'clean' and subset == 'all'").iloc[0]
    advance = primary.delta_aurc_hi < 0 and primary.delta_errors90 <= -SEVERITY_DECISION_ERRORS
    lines.extend(['', 'The compute criterion uses the clean-trained, clean-test, full-set std contrast. '
                  'Advance to an independent setting if the AURC interval is below zero and the mean '
                  'accepted-error reduction at 90% coverage is at least five per 10,000 images.', '',
                  f'Compute criterion met **{str(advance).lower()}**.'])
    (ROOT / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ensemble', type=int, choices=range(11))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.ensemble is None:
        summarize()
    else:
        torch.set_num_threads(2)
        ROOT.mkdir(parents=True, exist_ok=True)
        name = f'ensemble_{args.ensemble:02d}'
        with (ROOT / f'{name}.worker.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (ROOT / name / 'metrics.csv').exists():
                worker(args.ensemble, args.device)


if __name__ == '__main__':
    main()
