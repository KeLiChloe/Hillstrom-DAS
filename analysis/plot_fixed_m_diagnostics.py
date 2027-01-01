"""Summarize paired AIPW changes, preserving dependence across mu for each seed."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

OUT = Path(__file__).resolve().parents[1] / "exp_jan_scale" / "fixed_M_diagnostics"
MS = tuple(range(1, 9))
DATASETS = ["hillstrom", "criteo"]
COLORS = {"DAS":"#9d362f", "K-Means":"#2365a2", "GMM":"#037c67",
          "CLR":"#855295", "MST":"#b57913"}
NAMES = {"dast-dim-action":"DiM", "dast-dr-action":"DR", "dast-logistic-action":"Logistic"}


def stats(frame):
    # A seed can qualify under several mu. Keep them together in the standard error.
    delta = frame.delta_bp
    residuals = (delta - delta.mean()).groupby(frame.seed).sum()
    n = len(residuals)
    half = (t.ppf(.975, n-1) * np.linalg.norm(residuals) * np.sqrt(n/(n-1)) / len(delta)
            if n > 1 else np.nan)
    return dict(pairs=len(frame), seeds=n, mean_segments=frame.segments.mean(),
                aipw_pct=100*frame.aipw.mean(), root_pct=100*frame.root_aipw.mean(),
                delta_bp=delta.mean(), low_bp=delta.mean()-half, high_bp=delta.mean()+half,
                wins=int((delta>1e-8).sum()), ties=int((delta.abs()<=1e-8).sum()))


def summarize(frame, keys):
    rows = []
    for group, part in frame.groupby(keys):
        rows.append(dict(zip(keys,group), **stats(part)))
    return pd.DataFrame(rows)


def root_plot(selected):
    summary = []
    for label, frame in [('all',selected), ('split',selected[selected.M>1])]:
        for keys in [['dataset','policy'], ['dataset','policy','mu']]:
            table = summarize(frame, keys)
            table['subset'] = label
            summary.append(table)
    table = pd.concat(summary).fillna({'mu':'pooled'})
    table.to_csv(OUT/'selected_vs_single.csv', index=False)
    fig, axes = plt.subplots(1,2,figsize=(10,4.4),sharex=True)
    for ds, ax in zip(DATASETS,axes):
        ax.set_title(ds.title(),fontsize=15,weight='bold',loc='left')
        ax.set_yticks(range(3), list(NAMES.values()))
        ax.set_ylim(2.6,-.6)
        ax.axvline(0,color='#536371',lw=1)
        ax.grid(axis='x',alpha=.2)
        for label,offset,color in [('all',-.14,'#2365a2'),('split',.14,'#9d362f')]:
            data = table.query('dataset==@ds and mu=="pooled" and subset==@label').set_index('policy').loc[list(NAMES)]
            ax.errorbar(data.delta_bp,np.arange(3)+offset,xerr=data.high_bp-data.delta_bp,
                        fmt='o',ms=6,capsize=3,color=color,
                        label='All runs' if label=='all' else 'Selected M > 1')
    fig.suptitle("DAS with DAMS versus its single-leaf policy",fontsize=17,weight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),
               frameon=False,ncol=2)
    fig.text(.5,.105,'Paired change in AIPW conversion (basis points)',ha='center',fontsize=11)
    fig.text(.5,.036,'Bars show 95% Monte Carlo intervals clustered by seed. The split subset is selected separately for each variant.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.095,right=.98,top=.72,bottom=.21,wspace=.31)
    fig.savefig(OUT/'selected_vs_single.pdf')
    plt.close(fig)


def das_plot(frame):
    """Fixed-M DiM on every seed, plus the paired value of the CV-selected policy."""
    curves = frame[frame.policy == 'DAS']
    selected = frame[frame.policy == 'dast-dim-action']
    data = summarize(curves, ['dataset','M'])
    data.to_csv(OUT/'DAS_fixed_M.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    for ds, ax in zip(DATASETS, axes):
        sub = data[data.dataset == ds]
        chosen = stats(selected[selected.dataset == ds])
        ax.set_title(f'{ds.title()}   /   {chosen["seeds"]} seeds', loc='left', weight='bold')
        ax.axhline(0, color='#334155', lw=1, ls=':')
        ax.axhline(chosen['delta_bp'], color='#2365a2', lw=1.6, ls='--', label='DAMS-selected M')
        ax.plot(sub.M, sub.delta_bp, '-o', color=COLORS['DAS'], label='Fixed M', lw=2)
        ax.fill_between(sub.M.to_numpy(), sub.low_bp.to_numpy(), sub.high_bp.to_numpy(),
                        color=COLORS['DAS'], alpha=.13, lw=0, label='95% Monte Carlo interval')
        ax.set_xticks(MS)
        ax.set_xlabel('Number of leaves (M)')
        ax.set_ylabel('AIPW change from M = 1 (basis points)')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('DAS with difference-in-means actions', fontsize=17, weight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5,.91), ncol=3, frameon=False)
    fig.subplots_adjust(left=.085, right=.985, top=.73, bottom=.19, wspace=.28)
    fig.text(.5,.037,'All paired runs across eight outcome models. The dashed line averages the policies selected on the pilot sample.',
             ha='center', fontsize=9)
    fig.savefig(OUT/'DAS_fixed_M.pdf')
    plt.close(fig)


def fixed_contrasts(fixed, output=OUT):
    """Match DAS to each baseline on dataset, outcome model, seed and nominal M."""
    keys = ['dataset', 'mu', 'seed', 'M']
    das = fixed[fixed.policy == 'DAS'][keys + ['aipw', 'segments']]
    others = fixed[fixed.policy != 'DAS']
    pairs = others.merge(das, on=keys, suffixes=('', '_das'), validate='many_to_one')
    if len(pairs) != len(others):
        raise ValueError('Missing paired DAS run')
    pairs['delta_bp'] = 1e4 * (pairs.aipw_das - pairs.aipw)
    rows = []
    for (ds, name, m), part in pairs.groupby(['dataset', 'policy', 'M']):
        result = stats(part)
        exact = part[(part.segments == m) & (part.segments_das == m)]
        rows.append(dict(dataset=ds, baseline=name, M=m, pairs=result['pairs'],
                         seeds=result['seeds'], das_minus_baseline_bp=result['delta_bp'],
                         low_bp=result['low_bp'], high_bp=result['high_bp'],
                         both_reached_M=len(exact),
                         exact_M_delta_bp=exact.delta_bp.mean(),
                         same_size_pairs=int((part.segments == part.segments_das).sum())))
    pd.DataFrame(rows).to_csv(output/'DAS_minus_baselines.csv', index=False)


def curve_plot(fixed, output=OUT):
    summary = summarize(fixed,['dataset','policy','M'])
    summary.to_csv(output/'fixed_M_summary.csv', index=False)
    summarize(fixed,['dataset','mu','policy','M']).to_csv(output/'fixed_M_by_mu.csv',index=False)
    datasets = [ds for ds in DATASETS if ds in set(fixed.dataset)]
    fig, axes = plt.subplots(2,len(datasets),figsize=(11 if len(datasets)>1 else 8,8.5),squeeze=False)
    for j,ds in enumerate(datasets):
        panel = summary[summary.dataset==ds]
        axes[0,j].set_title(f'{ds.title()}   /   {panel.seeds.iloc[0]} seeds',loc='left',
                            fontsize=14,weight='bold')
        das = panel[panel.policy == 'DAS'].sort_values('M')
        for i in range(2):
            ax = axes[i,j]
            ax.grid(axis='y',alpha=.24)
            ax.set_axisbelow(True)
            ax.set_xticks(range(1,9))
            if i:
                ax.axhline(0,color='#374151',lw=1,ls='--')
                ax.set_xlabel('Target number of segments (M)')
            ax.set_ylabel('AIPW conversion (%)' if not i else 'DAS minus comparator (basis points)')
            for (name,color),marker in zip(COLORS.items(),['o','s','^','D','v']):
                part = panel[panel.policy==name].sort_values('M')
                if i == 1 and name == 'DAS':
                    continue
                values = part.aipw_pct if i == 0 else das.delta_bp.to_numpy() - part.delta_bp.to_numpy()
                ax.plot(part.M, values, marker=marker, color=color, label=name, ms=5,
                        lw=2.6 if name=='DAS' else 1.65, zorder=5 if name=='DAS' else 3)
    fig.suptitle('Fixed M with difference-in-means actions',fontsize=18,weight='bold',y=.975)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.933),
               ncol=5,frameon=False,fontsize=11)
    fig.subplots_adjust(left=.12,right=.98,bottom=.13,top=.832,wspace=.27,hspace=.22)
    fig.text(.5,.043,'Lower panels show paired AIPW differences. Values above zero favor DAS.',ha='center',fontsize=10)
    fig.text(.5,.018,'M is the requested size. See the accompanying CSV for realized segment counts.',ha='center',fontsize=9)
    fig.savefig(output/'fixed_M_curves.pdf')
    plt.close(fig)


def report(frame):
    frame=frame.copy()
    frame['delta_bp']=(frame.aipw-frame.root_aipw)*10000
    fixed=frame[frame.policy.isin(COLORS)]
    selected=frame[frame.policy.isin(NAMES)]
    assert not frame.duplicated(['dataset','mu','seed','policy','M']).any()
    assert fixed.groupby(['dataset','seed']).size().eq(8*8*5).all()
    assert selected.groupby(['dataset','seed']).size().eq(8*3).all()
    assert np.allclose(fixed[fixed.M==1].delta_bp,0,atol=1e-6)
    frame.to_csv(OUT/'paired_values.csv',index=False)
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
    root_plot(selected)
    das_plot(frame)
    curve_plot(fixed)
    fixed_contrasts(fixed)


if __name__ == '__main__':
    report(pd.read_csv(OUT/'paired_values.csv'))
