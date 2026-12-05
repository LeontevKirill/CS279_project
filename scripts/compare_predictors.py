"""Side-by-side histograms of one dataset column for AF3 and Boltz.

    python scripts/compare_predictors.py results/<run>_results/<run>/dataset.csv --column rmsd_total
    python scripts/compare_predictors.py dataset.csv --column rmsd_receptor --out Latex/figures

Reads dataset.csv from a run, keeps the prediction rows (not the Experiment rows), and draws
one panel per predictor with the same bins (several dataset.csv files are combined) and axes so the panels can be compared directly.
Each panel marks the median. Writes <column>_by_predictor.png and .pdf into --out and prints
summary statistics for each predictor.

Cases listed in --exclude-file (default benchmark/excluded_cases.csv: pdb_id, reason) are
left out, e.g. cases whose prediction input was wrong because of a pipeline problem. The
excluded cases and reasons are printed. Pass --exclude-file none to keep every case.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'AF3': '#287B9A', 'Boltz-1': '#B5651D', 'Boltz-2': '#B5651D'}
UNITS = {'binding_energy_experimental': 'kcal/mol', 'binding_energy_predicted': 'kcal/mol'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path, nargs='+', help='dataset.csv of one or more runs (rows are combined)')
    parser.add_argument('--column', required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'Latex' / 'figures')
    parser.add_argument('--bin-width', type=float, default=1.0, help='Bin width in the column unit (default 1).')
    parser.add_argument('--minus', default=None, metavar='COLUMN',
                        help='Plot --column minus this column, e.g. predicted minus experimental energy.')
    parser.add_argument('--relative-to', default=None, metavar='COLUMN',
                        help='Plot (--column - COLUMN) / |COLUMN| as a fraction; the sign is that of the difference, e.g. the predicted '
                             'energy relative to the experimental one.')
    parser.add_argument('--label', default=None, help='x-axis label (default: the column name).')
    parser.add_argument('--exclude-file', default=str(ROOT / 'benchmark' / 'excluded_cases.csv'),
                        help='CSV with pdb_id and reason columns; "none" keeps every case.')
    args = parser.parse_args()

    data = pd.concat([pd.read_csv(path) for path in args.dataset], ignore_index=True)
    for column in filter(None, (args.column, args.minus, args.relative_to)):
        if column not in data.columns:
            raise SystemExit(f'No column {column}. Columns: {", ".join(data.columns)}')
    if args.minus and args.relative_to:
        raise SystemExit('Use --minus or --relative-to, not both.')
    if args.relative_to:
        name = f'{args.column}_relative_to_{args.relative_to}'
        data[name] = (data[args.column] - data[args.relative_to]) / data[args.relative_to].abs()
        UNITS[name] = ''
        args.column = name
    if args.minus:
        name = f'{args.column}_minus_{args.minus}'
        data[name] = data[args.column] - data[args.minus]
        UNITS[name] = UNITS.get(args.column, 'Å')
        args.column = name
    data['pdb_id'] = data.experimental_structure_url.str.rsplit('/', n=1).str[-1].str.upper()
    if args.exclude_file.lower() != 'none':
        excluded = pd.read_csv(args.exclude_file)
        excluded['pdb_id'] = excluded.pdb_id.str.upper()
        present = excluded[excluded.pdb_id.isin(data.pdb_id)]
        for row in present.itertuples():
            print(f'Excluded {row.pdb_id}: {row.reason}')
        data = data[~data.pdb_id.isin(excluded.pdb_id)]
    predictions = data[data.predictor != 'Experiment']
    predictors = [p for p in ('AF3', 'Boltz-1', 'Boltz-2') if p in set(predictions.predictor)]
    values = {p: predictions.loc[predictions.predictor == p, args.column].dropna().to_numpy() for p in predictors}
    present = np.concatenate([v for v in values.values() if len(v)])
    if not len(present):
        raise SystemExit(f'{args.column} has no values.')
    low = np.floor(present.min() / args.bin_width) * args.bin_width
    high = np.ceil(present.max() / args.bin_width) * args.bin_width
    bins = np.arange(low, high + args.bin_width, args.bin_width)
    unit = UNITS.get(args.column, 'Å')

    figure, axes = plt.subplots(1, len(predictors), figsize=(4.2 * len(predictors), 3.4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for axis, predictor in zip(axes, predictors):
        v = values[predictor]
        missing = int((predictions.predictor == predictor).sum()) - len(v)
        axis.hist(v, bins=bins, color=COLORS[predictor], edgecolor='white', linewidth=0.8)
        median = np.median(v)
        axis.axvline(median, color='black', linestyle='--', linewidth=1)
        right_half = median > (bins[0] + bins[-1]) / 2
        axis.text(median, 1.0, f' median {median:.2f} {unit} '.replace('  ', ' ') if right_half else f' median {median:.2f} {unit}'.rstrip(),
                  transform=axis.get_xaxis_transform(), va='top', ha='right' if right_half else 'left', fontsize=8)
        total = len(v) + missing
        axis.set_title(f'{predictor} (n = {len(v)}' + (f' of {total} cases)' if missing else ')'),
                       fontsize=10, loc='left')
        axis.set_xlabel(f'{args.label or args.column}' + (f' ({unit})' if unit else ''), fontsize=9)
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.grid(axis='y', color='#E3E7EA', linewidth=0.6)
        axis.set_axisbelow(True)
        axis.yaxis.get_major_locator().set_params(integer=True)
    axes[0].set_ylabel('Cases', fontsize=9)
    figure.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        figure.savefig(args.out / f'{args.column}_by_predictor.{suffix}', dpi=200)
    print(f'Wrote {args.out / (args.column + "_by_predictor.png")} and .pdf')

    print(f'\n{args.column} ({unit})')
    print(f'{"predictor":<10}{"n":>4}{"median":>9}{"mean":>8}{"std":>8}{"min":>8}{"max":>8}')
    for predictor in predictors:
        v = values[predictor]
        print(f'{predictor:<10}{len(v):>4}{np.median(v):>9.2f}{v.mean():>8.2f}{v.std(ddof=1):>8.2f}'
              f'{v.min():>8.2f}{v.max():>8.2f}')


if __name__ == '__main__':
    main()
