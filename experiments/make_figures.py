"""
Regenerates the two figures used in the paper from results/main_results.csv
and results/synthetic_recovery.csv (run run_main_results.py and
run_synthetic_recovery.py first). Writes PDFs to experiments/figures/.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_order_ablation_figure():
    path = 'results/main_results.csv'
    if not os.path.exists(path):
        print(f"skip: {path} not found, run run_main_results.py first")
        return
    df = pd.read_csv(path)
    ours = df[df['variant'].isin(['global', 'compositional', 'local'])]
    # collapse global's 3 bases to chebyshev only, for a clean order-vs-accuracy curve
    ours = ours[(ours['variant'] != 'global') | (ours['basis'] == 'chebyshev')]

    datasets = sorted(ours['dataset'].unique())
    n = len(datasets)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    colors = {'global': 'tab:blue', 'compositional': 'tab:orange', 'local': 'tab:green'}

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.4 * nrows), sharex=True)
    axes = axes.flatten() if n > 1 else [axes]
    for i, ds in enumerate(datasets):
        ax = axes[i]
        sub = ours[ours['dataset'] == ds]
        for variant, g in sub.groupby('variant'):
            g = g.sort_values('order')
            ax.plot(g['order'], g['accuracy'] * 100, marker='o', ms=3, lw=1.2,
                    color=colors[variant], label=variant)
        ax.set_title(ds, fontsize=8.5)
        ax.tick_params(labelsize=7)
        if i % ncols == 0:
            ax.set_ylabel('accuracy (%)', fontsize=7.5)
    for j in range(n, len(axes)):
        axes[j].axis('off')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right', fontsize=9, frameon=False)
    plt.tight_layout()
    os.makedirs('experiments/figures', exist_ok=True)
    plt.savefig('experiments/figures/order_ablation.pdf', dpi=200, bbox_inches='tight')
    print("wrote experiments/figures/order_ablation.pdf")


def make_synthetic_recovery_figure():
    path = 'results/synthetic_recovery.csv'
    if not os.path.exists(path):
        print(f"skip: {path} not found, run run_synthetic_recovery.py first")
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(4.3, 3))
    rel = [max(v, 1e-5) for v in df['relative_rmse_pct']]
    ax.semilogy(df['width'], rel, marker='o', color='tab:orange')
    ax.axvline(3, color='gray', linestyle='--', lw=1, label="$r_{\\min}(f)=3$")
    ax.set_xlabel("compositional width $r'$")
    ax.set_ylabel("relative test RMSE (%, log scale)")
    ax.set_xticks(df['width'])
    ax.legend(fontsize=8)
    plt.tight_layout()
    os.makedirs('experiments/figures', exist_ok=True)
    plt.savefig('experiments/figures/synthetic_recovery.pdf', dpi=200, bbox_inches='tight')
    print("wrote experiments/figures/synthetic_recovery.pdf")


if __name__ == '__main__':
    make_order_ablation_figure()
    make_synthetic_recovery_figure()
