"""Run from the repository root with python scripts/experiments/plot_dast_comparison.py [MODEL ...]."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import gzip
import pickle
import numpy as np
from scipy.stats import t
from analysis.plot_algo_ranking import ranks_from_scores
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis.stz import matched_action_value
from analysis.plot_style import baseline_label
from das_variants import DAS_ACTIONS
from refresh_experiment_figure import EVALUATION_METHODS, add_group_results, experiment_folders

ROOT = Path('exp_dec_final_wss_tol')
ARCHIVE = Path('exp_dec_final_effect_heterogeneity')
BASE = Path('exp_dec_final')
VARIANTS = list(DAS_ACTIONS)
OMIT_FROM_RANK = {'clr_dams', 'kmeans_dams', 'gmm_dams', 'mst-dams'}
METHODS = [label for _, label in EVALUATION_METHODS]


def load(path, partial=False):
    with gzip.open(path, 'rb') as f:
        data = pickle.load(f)
    if partial:
        add_group_results(path, data)
    rows = {r['seed']: r for r in data['results']}
    if len(rows) != len(data['results']):
        raise ValueError(f'Duplicate seed in {path}')
    return data['params'], rows


def collect(folder, *, include_all=False, split_rule="wss"):
    sizes = {}
    root = ARCHIVE if folder.is_relative_to(ARCHIVE) else ROOT
    paths = experiment_folders(folder, include_all=include_all).get(folder, [])
    for path in paths:
        if not path.name.startswith('sample_frac_'):
            continue
        base = BASE / path.relative_to(root)
        p, old = load(base)
        q, new = load(path, partial=True)
        keys = ('dataset','criteo_source','criteo_csv_path','data_split','cohort_size','sample_frac','pilot_frac','target_col','mu_model_type',
                'ope_mu_hparams','mu_preprocessing','lightgbm_clf_scale_pos_weight','mu_crossfit_folds','dams_mu_protocol','dams_inner_crossfit_folds','min_leaf_size','value_type','treatment_cost',
                'logistic_action_c','n_folds_dams','M_candidates','dast_action_methods','dams_tie_break')
        mismatch = [k for k in keys if p.get(k) != q.get(k)]
        if (mismatch or p.get('only_non_negative_split')
                or q.get('only_non_negative_split')
                or p.get('leaf_tie_break','first') != 'first'
                or q.get('leaf_tie_break','first') != 'first'
                or p.get('split_tie_break','original') not in ('original','covariate_variance')
                or q.get('split_tie_break','covariate_variance') != (
                    'effect_heterogeneity' if root == ARCHIVE else split_rule)
                or Path(q['reuse_seeds_from']).resolve() != base.resolve()):
            raise ValueError(f'Incompatible pair {path}: {mismatch}')
        if not new:
            print(f'No paired results yet: {path}')
            continue
        impl = [load(f.with_name(f.stem + '_stz.pkl'))[1] for f in (base,path)]
        for seed, row in new.items():
            if 'implementation' in row:
                raw = row['implementation']
                order = np.argsort(raw['customer_id'])
                for field in ('customer_id','D','y','Gamma','mu_impl'):
                    if raw[field] is not None:
                        raw[field] = np.asarray(raw[field])[order]
                raw['actions'] = {k:a[order] for k,a in raw['actions'].items()}
                impl[1][seed] = row
        seeds = sorted(old.keys() & new.keys() & impl[0].keys() & impl[1].keys())
        if not seeds:
            print(f'No shared seeds: {path}')
            continue
        values = {}
        for i, rows in enumerate((old,new)):
            for seed in seeds:
                rows[seed]['implementation'] = impl[i][seed]['implementation']
            for name in (p['ALGO_LIST'] if i == 0 else VARIANTS):
                if name in OMIT_FROM_RANK:
                    continue
                values[name + ('_new' if i else '')] = np.array([
                    [matched_action_value(rows[s],name,variance_reduced=True) if k == 'stz_vr'
                     else rows[s][name][k] for k,_ in EVALUATION_METHODS] if name in rows[s] else [np.nan]*len(METHODS) for s in seeds])
        for seed in seeds:
            a,b = (r[seed]['implementation'] for r in (old,new))
            for key in ('customer_id','D','y','mu_impl','Gamma'):
                if not np.array_equal(a[key],b[key]):
                    raise ValueError(f'{path} {seed} differs in {key}')
        sizes[p['cohort_size']] = (seeds, values)
        counts = {name: int(np.isfinite(values[name+'_new'][:,0]).sum()) for name in VARIANTS}
        print(p['dataset'],folder.parent.name, path.stem, 'paired AIPW runs', counts, flush=True)
    return dict(sorted(sizes.items()))


INK, NEW, OLD = '#182F44', '#006F68', '#8A4D16'
plt.rcParams.update({'pdf.fonttype':42, 'font.family':'DejaVu Sans', 'text.color':INK})


def rank_plot(folder, sizes, *, split_rule="wss"):
    largest_n = max(sizes)
    _, values = sizes[largest_n]
    names = [name for name, scores in values.items() if np.isfinite(scores[:, 0]).any()]
    x = np.stack([values[name] for name in names])
    valid = np.isfinite(x).all(axis=0)
    if not valid.any(axis=0).all():
        raise ValueError('No common finite scores for one or more evaluation methods')
    scores = np.nanmean(np.where(valid[None], x, np.nan), axis=1)
    counts = valid.sum(axis=0)
    ranks = np.empty_like(scores)
    for j, column in enumerate(scores.T):
        by_name = ranks_from_scores(dict(zip(names, column)), dense=True)
        ranks[:,j] = [by_name[k] for k in names]
    scores *= 100
    fig,ax = plt.subplots(figsize=(11, .355*len(names)+2.35))
    fig.subplots_adjust(left=.025,right=.975,bottom=.085,top=.86)
    dataset = folder.parents[2].name.capitalize()
    fig.text(.04,.953,f'Estimated conversion and rank on {dataset}',size=19,weight='bold')
    fig.text(.04,.912,f'μ = {folder.parent.name}    /    N = {largest_n:,}    /    Rank 1 = highest conversion',size=11)
    ax.set(xlim=(0,7),ylim=(len(names),-1))
    ax.axis('off')
    ax.text(.08,-.5,'Policy',va='center',weight='bold')
    for j,title in enumerate(METHODS):
        ax.text(2.8+1.2*j,-.5,title,ha='center',va='center',weight='bold')
    for i,k in enumerate(np.argsort(-scores[:,0],kind='stable')):
        name = names[k]
        new = name.endswith('_new')
        das = new or name in VARIANTS
        color = NEW if new else OLD if das else INK
        bg = '#DDF3EF' if new else '#FFF1DE' if das else '#F1F5F8' if i%2==0 else '#FFFFFF'
        ax.axhspan(i,i+1,facecolor=bg)
        label = baseline_label(name.removesuffix('_new'))
        if das:
            if folder.is_relative_to(ARCHIVE):
                label += '  ·  effect heterogeneity' if new else '  ·  covariate variance'
            else:
                label += ('  ·  mixed' if split_rule == 'mixed' else '  ·  ΔWSS') if new else '  ·  original'
        ax.text(.08,i+.5,label,va='center',color=color,size=9 if das else 10,weight='bold' if das else 'normal')
        for j,r in enumerate(ranks[k]):
            ax.text(2.88+j*1.2,i+.5,f'{scores[k,j]:.4f}%',ha='right',va='center',weight='bold' if r<=3 else 'normal')
            ax.text(2.96+j*1.2,i+.5,f'#{r:g}',va='center',size=9,color=NEW if r<=3 else '#53677A')
    fig.text(.04,.046,f'Paired runs for AIPW: {counts[0]}.',size=10)
    fig.text(.04,.02,f'Matched-Action uses {counts[2]} shared valid runs. '
             'Sorted by AIPW. Ties share a rank, with no gaps.',size=9)
    fig.savefig(folder/'estimated_conversion_rank.pdf')
    plt.close(fig)


def print_summary(sizes):
    for key in VARIANTS:
        # The same seeds recur across sizes. Average within seed before computing the SE.
        paired = [{s: d for s,d in zip(seeds, (v[key+'_new'][:,0]-v[key][:,0])*10000)
                   if np.isfinite(d)} for seeds,v in sizes.values()]
        common = set.intersection(*(set(block) for block in paired))
        if len(common) >= 2:
            means = np.mean([[block[s] for s in sorted(common)] for block in paired], axis=0)
            margin = t.ppf(.975,len(common)-1)*means.std(ddof=1)/np.sqrt(len(common))
            m = means.mean()
            print(f'{key} across {len(sizes)} sizes, {len(common)} shared seeds: '
                  f'{m:+.3f} [{m-margin:+.3f}, {m+margin:+.3f}] per 10,000 (AIPW)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare conversion with the original split rule.')
    parser.add_argument('--dataset', choices=['criteo', 'hillstrom'], help='Default: both datasets.')
    parser.add_argument('--root', type=Path, help='Comparison directory relative to the repository root.')
    parser.add_argument('--baseline-root', type=Path, default=BASE, help='Directory holding the original runs.')
    parser.add_argument('--include-all', action='store_true', help='Include the full cohort with tuning rows.')
    parser.add_argument('models', nargs='*', help='Model names under the comparison sweep. Default: all.')
    args = parser.parse_args()
    BASE = args.baseline_root
    if args.root is not None:
        ROOT = args.root.resolve().relative_to(Path.cwd())
    split_rule = ('mixed' if ROOT.name.endswith('_mixed') else 'wss')
    datasets = [args.dataset] if args.dataset else ['criteo', 'hillstrom']
    roots = [directory for dataset in datasets
             for directory in sorted((ROOT / dataset / 'conversion').glob('*'))
             if directory.is_dir() and (not args.models or directory.name in args.models)]
    missing = set(args.models) - {directory.name for directory in roots}
    if missing:
        parser.error(f'Missing models: {sorted(missing)}')
    if not roots:
        parser.error(f'No conversion experiments found under {ROOT} for {datasets}')
    for directory in roots:
        for folder in sorted(directory.glob('*pilot_frac')):
            sizes = collect(folder, include_all=args.include_all, split_rule=split_rule)
            if sizes:
                rank_plot(folder, sizes, split_rule=split_rule)
                print_summary(sizes)
