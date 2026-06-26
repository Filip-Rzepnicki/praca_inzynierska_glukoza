"""
Modul wizualizacji wynikow analizy HSI glukozy.
Generuje wykresy zgodne z artykulem referencyjnym.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os

# Ustawienia matplotlib
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['figure.dpi'] = 150
matplotlib.rcParams['savefig.dpi'] = 300
matplotlib.rcParams['figure.figsize'] = (12, 8)

# Kolory dla modeli
MODEL_COLORS = {
    'Ridge': '#9B59B6',
    'SVR (RBF)': '#4472C4',
    'MLP': '#ED7D31',
    'Random Forest': '#70AD47',
    'Gradient Boosting': '#FFC000',
    'Stacking': '#FF0000',
}


def _get_color(model_name):
    return MODEL_COLORS.get(model_name, '#999999')


def plot_raw_spectra_from_means(wavelengths: np.ndarray, mean_spectra: list,
                                concentrations: list, output_dir: str):
    """Wykres widm reflektancji z pre-obliczonych srednich widm."""
    fig, ax = plt.subplots(figsize=(14, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(concentrations)))

    for mean_spectrum, conc, color in zip(mean_spectra, concentrations, colors):
        ax.plot(wavelengths[:len(mean_spectrum)], mean_spectrum,
                label=f'{conc}%', color=color, linewidth=1.5)

    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Reflectance [a.u.]')
    ax.set_title('Reflectance spectra for different glucose concentrations')
    ax.legend(title='Concentration', loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spectra_raw.png'))
    plt.close()
    print(f"  Zapisano: spectra_raw.png")


def plot_preprocessed_spectra(wavelengths: np.ndarray, X_per_conc: dict,
                              output_dir: str):
    """Wykres widm po preprocessingu (normalizacja + rozniczkowanie)."""
    fig, ax = plt.subplots(figsize=(14, 8))
    wl_deriv = wavelengths[1:-1]
    colors = plt.cm.viridis(np.linspace(0, 1, len(X_per_conc)))

    for (conc, spectra), color in zip(sorted(X_per_conc.items()), colors):
        mean_spectrum = spectra.mean(axis=0)
        plot_wl = wl_deriv[:len(mean_spectrum)] if len(mean_spectrum) <= len(wl_deriv) else wl_deriv
        plot_spec = mean_spectrum[:len(plot_wl)]
        ax.plot(plot_wl, plot_spec, label=f'{conc}%', color=color, linewidth=1.5)

    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Intensity [a.u.]')
    ax.set_title('Spectral characteristics after normalization and differentiation')
    ax.legend(title='Concentration', loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spectra_preprocessed.png'))
    plt.close()
    print(f"  Zapisano: spectra_preprocessed.png")


def plot_pca_scatter(X_pca: np.ndarray, y: np.ndarray,
                     explained_variance: np.ndarray, output_dir: str):
    """Wykres rozrzutu glownych skladowych PCA."""
    n_components = min(X_pca.shape[1], 4)
    unique_concs = np.unique(y)
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_concs)))
    conc_to_color = dict(zip(unique_concs, colors))

    fig, axes = plt.subplots(n_components, n_components, figsize=(16, 16))

    total_var = sum(explained_variance[:n_components]) * 100

    for i in range(n_components):
        for j in range(n_components):
            ax = axes[i, j] if n_components > 1 else axes
            if i == j:
                for conc in unique_concs:
                    mask = y == conc
                    ax.hist(X_pca[mask, i], bins=30, alpha=0.5,
                            color=conc_to_color[conc], density=True)
            else:
                for conc in unique_concs:
                    mask = y == conc
                    ax.scatter(X_pca[mask, j], X_pca[mask, i],
                              s=1, alpha=0.3, color=conc_to_color[conc])

            if i == n_components - 1:
                ax.set_xlabel(f'PC {j+1} ({explained_variance[j]*100:.1f}%)')
            if j == 0:
                ax.set_ylabel(f'PC {i+1} ({explained_variance[i]*100:.1f}%)')

    fig.suptitle(f'PCA scatter plot\n'
                 f'Total explained variance: {total_var:.2f}%', fontsize=14)

    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=conc_to_color[c], markersize=8,
                              label=f'{c}%') for c in unique_concs]
    fig.legend(handles=legend_elements, title='Concentration',
              loc='center right', fontsize=9)

    plt.tight_layout(rect=[0, 0, 0.92, 0.95])
    plt.savefig(os.path.join(output_dir, 'pca_scatter.png'))
    plt.close()
    print(f"  Zapisano: pca_scatter.png")


def plot_predictions(results: dict, output_dir: str):
    """Wykres predykcji vs wartosci rzeczywistych dla modelu."""
    y_test = results['y_test']
    y_pred = results['y_pred']
    model_name = results['model_name']
    metrics = results['test_metrics']
    color = _get_color(model_name)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 1. Scatter: predykcje vs rzeczywiste
    ax = axes[0]
    ax.scatter(y_test, y_pred, s=8, alpha=0.4, color=color)
    min_val = min(y_test.min(), y_pred.min()) - 1
    max_val = max(y_test.max(), y_pred.max()) + 1
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    ax.set_xlabel('True concentration [%]')
    ax.set_ylabel('Predicted concentration [%]')
    ax.set_title(f'{model_name}\n'
                 f'RMSE={metrics["RMSE"]:.3f}, R2={metrics["R2"]:.3f}, MAE={metrics["MAE"]:.3f}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Wykres slupkowy: srednia predykcja per stezenie
    ax = axes[1]
    per_conc = results['per_concentration']
    concs = sorted(per_conc.keys())
    means = [per_conc[c]['mean'] for c in concs]
    stds = [per_conc[c]['std'] for c in concs]
    true_vals = [per_conc[c]['true'] for c in concs]

    x = np.arange(len(concs))
    width = 0.35
    ax.bar(x - width/2, true_vals, width, label='True', color='#4472C4', alpha=0.7)
    ax.bar(x + width/2, means, width, yerr=stds, label='Predicted',
           color=color, alpha=0.7, capsize=3)

    ax.set_xlabel('Sample')
    ax.set_ylabel('Concentration [%]')
    ax.set_title(f'{model_name} - Predictions per concentration')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{c}%' for c in concs], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(os.path.join(output_dir, f'predictions_{safe_name}.png'))
    plt.close()
    print(f"  Zapisano: predictions_{safe_name}.png")


def plot_all_models_comparison(all_results: list, output_dir: str):
    """
    Wykres porownawczy wszystkich modeli:
    - slupki metryk (RMSE, R2, MAE)
    - scatter predykcje vs true dla kazdego modelu
    """
    n_models = len(all_results)

    # --- 1. Metryki ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics_names = ['RMSE', 'R2', 'MAE']
    titles = ['RMSE (lower = better)', 'R2 (higher = better)', 'MAE (lower = better)']
    names = [r['model_name'] for r in all_results]
    colors = [_get_color(n) for n in names]

    for ax, metric, title in zip(axes, metrics_names, titles):
        vals = [r['test_metrics'][metric] for r in all_results]
        cv_stds = [r['cv_metrics'].get(f'{metric}_std', 0) for r in all_results]
        bars = ax.bar(names, vals, color=colors, alpha=0.85, yerr=cv_stds, capsize=4)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=30)

    fig.suptitle('Model quality metrics comparison', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_comparison.png'))
    plt.close()
    print(f"  Zapisano: metrics_comparison.png")

    # --- 2. Scatter all models ---
    cols = min(n_models, 3)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7*cols, 6*rows), squeeze=False)

    for idx, res in enumerate(all_results):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        y_test = res['y_test']
        y_pred = res['y_pred']
        m = res['test_metrics']
        color = _get_color(res['model_name'])

        ax.scatter(y_test, y_pred, s=8, alpha=0.4, color=color)
        ax.plot([-2, 22], [-2, 22], 'r--', linewidth=1.5)
        ax.set_xlim(-2, 22)
        ax.set_ylim(-2, 22)
        ax.set_xlabel('True [%]')
        ax.set_ylabel('Predicted [%]')
        ax.set_title(f'{res["model_name"]}\nR2={m["R2"]:.3f}  RMSE={m["RMSE"]:.3f}')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    # Ukryj puste subploty
    for idx in range(n_models, rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].set_visible(False)

    fig.suptitle('Predictions vs True concentration - all models', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_models_scatter.png'))
    plt.close()
    print(f"  Zapisano: all_models_scatter.png")


def plot_comparison_table(all_results: list, output_dir: str):
    """Tabela porownawcza predykcji wszystkich modeli."""
    fig_width = 4 + 3 * len(all_results)
    fig, ax = plt.subplots(figsize=(fig_width, 10))
    ax.axis('off')

    columns = ['True\nconcentration'] + [f'{r["model_name"]}\nPrediction' for r in all_results]

    concs = sorted(all_results[0]['per_concentration'].keys())
    table_data = []
    for conc in concs:
        row = [f'{conc:.1f}%']
        for res in all_results:
            p = res['per_concentration'][conc]
            row.append(f'{p["mean"]:.2f} +- {p["std"]:.3f}')
        table_data.append(row)

    # Wiersz z metrykami
    table_data.append([''] * len(columns))
    for metric in ['RMSE', 'R2', 'MAE']:
        row = [metric]
        for res in all_results:
            row.append(f'{res["test_metrics"][metric]:.4f}')
        table_data.append(row)

    table = ax.table(cellText=table_data, colLabels=columns, loc='center',
                     cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    for j in range(len(columns)):
        table[0, j].set_facecolor('#4472C4')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Podswietl wiersz z najlepszym R2
    best_r2_idx = np.argmax([r['test_metrics']['R2'] for r in all_results])
    for row_idx in range(len(table_data)):
        if row_idx < len(concs):
            table[row_idx + 1, best_r2_idx + 1].set_facecolor('#E2EFDA')

    ax.set_title('Glucose concentration predictions - all models comparison',
                 fontsize=14, pad=20)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_table.png'))
    plt.close()
    print(f"  Zapisano: comparison_table.png")


def plot_correlation_heatmap(X: np.ndarray, y: np.ndarray,
                             wavelengths: np.ndarray, output_dir: str):
    """Wykres korelacji miedzy intensywnoscia a stezeniem glukozy per pasmo."""
    correlations = []
    for band_idx in range(X.shape[1]):
        corr = np.corrcoef(X[:, band_idx], y)[0, 1]
        correlations.append(corr)

    correlations = np.array(correlations)

    fig, ax = plt.subplots(figsize=(14, 6))
    wl = wavelengths[:len(correlations)]
    ax.plot(wl, correlations, color='steelblue', linewidth=1.5)
    ax.fill_between(wl, correlations, alpha=0.3, color='steelblue')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xlabel('Wavelength [nm]')
    ax.set_ylabel('Pearson correlation coefficient')
    ax.set_title('Correlation between spectral intensity and glucose concentration')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_wavelength.png'))
    plt.close()
    print(f"  Zapisano: correlation_wavelength.png")
