"""Matched output-only, single-distance, and mean-distance MLP audit."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from .logit_ablation import predict
from .margin_followup import MEMBERS, REPLICATION, SPLIT, aligned, summarize, table, write_record
from .metrics import risk_curve
from .validation import FEATURES, fit_mlp, sha

ROOT = Path('results/member_swap')
SEEDS = (11, 22, 33)
EPOCHS = 200
MIN_GAIN = 5


def worker(index, root):
    work = REPLICATION / f'ensemble_{index:02d}/results'
    target = root / f'ensemble_{index:02d}'
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'pairs.csv').exists():
        return
    torch.set_num_threads(2)
    sources = {str(path): sha(path) for path in (SPLIT, Path(__file__),
        Path('src/validation.py'), Path('src/metrics.py'), Path('src/margin_followup.py'),
        Path('src/logit_ablation.py'), Path('MEMBER_SWAP.md'))}
    with np.load(SPLIT) as splits:
        train_ids, val_ids = splits['detector_train'], splits['val']
        assert len(set(train_ids) | set(val_ids) | set(splits['train'])) == 50000
    train = table(work / 'validation/detector_train_features.csv', sources)
    np.testing.assert_array_equal(train.index, np.sort(train_ids))
    val, _ = aligned(work, 'val', val_ids, sources)
    for frame in (train, val):
        np.testing.assert_array_equal(frame.error, frame.prediction.ne(frame.label))
        np.testing.assert_allclose(frame[list(MEMBERS)].mean(axis=1), frame.mean_novelty, atol=1e-6)
    definitions = {'outputs': [], 'mean': ['mean_novelty']}
    definitions.update({member: [member] for member in MEMBERS})
    candidates = {}
    for name, extra in definitions.items():
        cols = list(FEATURES['A']) + extra
        scaler = StandardScaler().fit(train[cols])
        x, xv = scaler.transform(train[cols]), scaler.transform(val[cols])
        candidates[name] = []
        for seed in SEEDS:
            state, score, epoch = fit_mlp(x, train.error.to_numpy(), xv, val.error.to_numpy(),
                                          val.index.to_numpy(), seed, EPOCHS)
            aurc = float(risk_curve(val.error, score, val.index).mean())
            path = target / f'{name}-{seed}.pt'
            torch.save(dict(state=state, mean=scaler.mean_, scale=scaler.scale_, columns=cols,
                            seed=seed, best_epoch=epoch, validation_aurc=aurc), path)
            candidates[name].append(dict(aurc=aurc, seed=seed, file=str(path), sha256=sha(path)))
    winners = {name: min(rows, key=lambda row: (row['aurc'], row['seed']))
               for name, rows in candidates.items()}
    member = min(MEMBERS, key=lambda name: (winners[name]['aurc'], name))
    selected = {'outputs': winners['outputs'], 'single': winners[member], 'mean': winners['mean']}
    write_record(target / 'frozen.json', dict(sources=sources, candidates=candidates,
        single_member=member, selected=selected, torch=torch.__version__))
    test, cached = aligned(work, 'test', np.arange(10000), sources)
    np.testing.assert_allclose(test[list(MEMBERS)].mean(axis=1), test.mean_novelty, atol=1e-6)
    risks = {'margin': cached.margin.to_numpy()}
    for name, selection in selected.items():
        assert sha(selection['file']) == selection['sha256']
        saved = torch.load(selection['file'], map_location='cpu', weights_only=False)
        values = (test[saved['columns']].to_numpy() - saved['mean']) / saved['scale']
        risks[name] = predict(saved['state'], values)
    pd.DataFrame(dict(id=test.index, prediction=test.prediction, error=test.error,
                      unanimous=test.unanimous, confidence=test.confidence, **risks)
                 ).to_csv(target / 'scores.csv.gz', index=False)
    metrics, pairs = [], []
    contrasts = [('mean', 'single'), ('mean', 'outputs'), ('single', 'outputs'),
                 ('mean', 'margin'), ('single', 'margin'), ('outputs', 'margin')]
    for subset, mask in [('all', np.ones(len(test), dtype=bool)),
                         ('confident_unanimous', test.unanimous & test.confidence.ge(.9))]:
        errors, ids = test.error[mask].to_numpy(), test.index[mask].to_numpy()
        kept = int(np.ceil(.9 * len(ids)))
        auc, accepted = {}, {}
        for name, values in risks.items():
            scores = values[mask]
            auc[name] = float(risk_curve(errors, scores, ids).mean())
            order = np.lexsort((ids, scores))[:kept]
            accepted[name] = set(ids[order][errors[order] == 1])
            metrics.append(dict(ensemble=index, subset=subset, score=name, n=len(ids),
                errors=int(errors.sum()), kept90=kept, aurc=auc[name], errors90=len(accepted[name])))
        for model, ref in contrasts:
            rejected = len(accepted[ref] - accepted[model])
            admitted = len(accepted[model] - accepted[ref])
            pairs.append(dict(ensemble=index, subset=subset, model=model, reference=ref,
                delta_aurc=auc[model] - auc[ref], delta_errors90=admitted - rejected,
                newly_rejected=rejected, newly_accepted=admitted))
    write_record(target / 'evaluated_sources.json', sources)
    pd.DataFrame(metrics).to_csv(target / 'metrics.csv', index=False)
    temp = target / 'pairs.tmp.csv'
    pd.DataFrame(pairs).to_csv(temp, index=False)
    temp.replace(target / 'pairs.csv')
    print(f'Ensemble {index} completed; selected {member}', flush=True)


def aggregate(root):
    for name in ('metrics', 'pairs'):
        frames = [pd.read_csv(root / f'ensemble_{i:02d}/{name}.csv') for i in range(1, 11)]
        pd.concat(frames, ignore_index=True).to_csv(root / f'all_{name}.csv', index=False)
    report = summarize(pd.read_csv(root / 'all_pairs.csv'))
    report.to_csv(root / 'summary.csv', index=False)
    all_images = report[report.subset.eq('all')].set_index(['model', 'reference'])
    swap = all_images.loc[('mean', 'single')]
    mean_margin = all_images.loc[('mean', 'margin')]
    single_margin = all_images.loc[('single', 'margin')]
    if mean_margin.delta_errors90_hi < 0 and swap.delta_errors90_hi <= -MIN_GAIN:
        decision = 'Carry both arms into a separately approved ImageNet confirmation.'
    elif single_margin.delta_errors90_hi < 0 and swap.delta_errors90_lo > -MIN_GAIN:
        decision = 'Lead with the single-member arm for a separately approved transfer experiment.'
    else:
        decision = 'The ensemble-specific decision is unresolved; assess transfer over margin separately.'
    write_record(root / 'decision.json', dict(minimum_errors_per_10000=MIN_GAIN, decision=decision))
    print(report.to_string(index=False))
    print(decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ensemble', type=int, choices=range(1, 11))
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.ensemble is None:
        aggregate(args.output)
    else:
        worker(args.ensemble, args.output)


if __name__ == '__main__':
    main()
