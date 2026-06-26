"""
Główny skrypt pipeline'u analizy stężenia glukozy
metodą obrazowania hiperspektralnego (HSI) i sztucznej inteligencji.

Na podstawie: Wawerski et al., "Machine Learning Method and Hyperspectral Imaging
for Precise Determination of Glucose and Silicon Levels", Sensors 2024, 24, 1306.

Sensor: Specim FX10 (VNIR 400-999 nm, 448 pasm)
Stężenia glukozy: 0-20% (co 2%, metoda wagowa m/m)
Modele: SVR (RBF) i MLP (ReLU)
"""

import os
import sys
import gc
import time
import numpy as np

# Moduły projektu
from data_loader import find_sample_dirs, load_sample, radiometric_calibration
from roi_extraction import select_roi_center, extract_pixels, filter_pixels, extract_subroi_means
from preprocessing import PreprocessingPipeline, snv, apply_savgol, numerical_derivative
from models import train_and_evaluate
from visualization import (
    plot_raw_spectra_from_means,
    plot_preprocessed_spectra,
    plot_pca_scatter,
    plot_predictions,
    plot_comparison_table,
    plot_all_models_comparison,
    plot_correlation_heatmap
)

# ============================================================
# KONFIGURACJA
# ============================================================

# Ścieżka do danych
DATA_ROOT = r"C:\Users\troll\Desktop\inżynierka\dane\cukier\cukier"

# Katalog wyjściowy na wyniki
OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki"
LOG_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki\modele"

# Parametry ROI
ROI_HEIGHT = 200   # piksele
ROI_WIDTH = 400    # piksele

# Selekcja pasm (odciecie szumnych krawedzi detektora)
WAVELENGTH_MIN = 750.0  # nm - kompromis: trend glukozy + punkt zero
WAVELENGTH_MAX = 960.0  # nm - odciecie szumnej krawedzi detektora

# Parametry preprocessingu
SAVGOL_WINDOW = 13
SAVGOL_POLYORDER = 2
PCA_VARIANCE = 0.99  # prog wariancji PCA
PCA_MAX_COMPONENTS = 45  # twardy limit komponentow PCA

# Podział danych - po stężeniach (interpolacja)
TRAIN_CONCENTRATIONS = [0, 4, 8, 10, 12, 16, 18, 20]
TEST_CONCENTRATIONS = [2, 6, 14]
RANDOM_STATE = 42

# Augmentacja: liczba losowych sub-ROI per probka (srednie widma)
N_SUBROIS = 500
SUBROI_PATCH_H = 30   # wysokosc patcha sub-ROI
SUBROI_PATCH_W = 60   # szerokosc patcha sub-ROI

# Mixup augmentacja (interpolacja miedzy sasiednimi stezeniami)
N_MIXUP_PER_PAIR = 500  # ile syntetycznych probek na pare sasiadujacych stezen

# ============================================================


def save_model_log(results: dict, log_dir: str):
    """Zapisuje logi z wynikami modelu do pliku tekstowego."""
    os.makedirs(log_dir, exist_ok=True)
    model_name = results['model_name']
    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    log_path = os.path.join(log_dir, f'{safe_name}.txt')

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"Model: {model_name}\n")
        f.write("=" * 50 + "\n\n")

        f.write("--- ZBIOR TRENINGOWY ---\n")
        for metric, val in results['train_metrics'].items():
            f.write(f"  {metric}: {val:.6f}\n")

        f.write("\n--- ZBIOR TESTOWY ---\n")
        for metric, val in results['test_metrics'].items():
            f.write(f"  {metric}: {val:.6f}\n")

        f.write("\n--- CROSS-VALIDATION ---\n")
        cv = results['cv_metrics']
        for metric in ['RMSE', 'R2', 'MAE']:
            f.write(f"  {metric}: {cv[metric]:.6f} +/- {cv.get(f'{metric}_std', 0):.6f}\n")

        f.write("\n--- PREDYKCJE PER STEZENIE (TEST) ---\n")
        for conc in sorted(results['per_concentration'].keys()):
            p = results['per_concentration'][conc]
            f.write(f"  {conc:.1f}% -> pred: {p['mean']:.4f} +/- {p['std']:.4f}\n")

        if results.get('per_concentration_train'):
            f.write("\n--- PREDYKCJE PER STEZENIE (TRAIN, dyskretne) ---\n")
            discrete_concs = [c for c in sorted(results['per_concentration_train'].keys())
                              if c == int(c)]
            for conc in discrete_concs:
                p = results['per_concentration_train'][conc]
                f.write(f"  {conc:.1f}% -> pred: {p['mean']:.4f} +/- {p['std']:.4f}\n")

    print(f"  Log zapisany: {log_path}")


def main():
    start_time = time.time()

    # Utwórz katalog wyjściowy
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("ANALIZA STEZENIA GLUKOZY - HSI + AI")
    print("=" * 70)

    # ----------------------------------------------------------
    # ETAP 1-3: Ladowanie danych, kalibracja, ekstrakcja ROI
    # (przetwarzanie po jednej probce - oszczednosc RAM)
    # ----------------------------------------------------------
    print("\n[1/6] Ladowanie danych hiperspektralnych i kalibracja radiometryczna...")
    print("[2/6] Ekstrakcja ROI i budowa datasetu...")

    sample_dirs = find_sample_dirs(DATA_ROOT)
    if not sample_dirs:
        raise FileNotFoundError(f"Nie znaleziono probek w {DATA_ROOT}")

    all_pixels = []
    all_labels = []
    mean_spectra = []  # srednie widma do wizualizacji
    concentrations = []
    wavelengths = None

    for conc, sample_dir in sample_dirs:
        print(f"  Ladowanie probki {conc}% z {os.path.basename(sample_dir)}...")

        sample_data = load_sample(sample_dir)
        if wavelengths is None:
            wavelengths = sample_data['wavelengths']

        refl = radiometric_calibration(
            sample_data['raw'], sample_data['white'], sample_data['dark']
        )
        del sample_data  # zwolnij pamiec

        # Srednie widmo z centralnego ROI (do wizualizacji)
        h, w, b = refl.shape
        cy, cx = h // 2, w // 2
        roi_viz = refl[cy-50:cy+50, cx-100:cx+100, :]
        mean_spectra.append(roi_viz.mean(axis=(0, 1)))

        # Ekstrakcja ROI i srednie widma z losowych sub-ROI (augmentacja)
        roi = select_roi_center(refl, ROI_HEIGHT, ROI_WIDTH)
        del refl  # zwolnij pelna kostke
        gc.collect()

        subroi_means = extract_subroi_means(
            roi, n_subrois=N_SUBROIS,
            patch_h=SUBROI_PATCH_H, patch_w=SUBROI_PATCH_W,
            random_state=42 + int(conc)
        )
        del roi

        all_pixels.append(subroi_means)
        all_labels.append(np.full(subroi_means.shape[0], conc, dtype=np.float32))
        concentrations.append(conc)

        print(f"    {subroi_means.shape[0]} sub-ROI srednich, srednia reflektancja: {subroi_means.mean():.4f}")

    X_raw = np.vstack(all_pixels)
    y = np.concatenate(all_labels)
    del all_pixels, all_labels
    gc.collect()

    print(f"\n  Zaladowano {len(concentrations)} probek")
    print(f"  Stezenia: {concentrations}")
    print(f"  Zakres spektralny: {wavelengths[0]:.1f} - {wavelengths[-1]:.1f} nm")
    print(f"  Liczba pasm: {len(wavelengths)}")
    print(f"  Laczny dataset: {X_raw.shape[0]} probek, {X_raw.shape[1]} cech")

    # ----------------------------------------------------------
    # Wizualizacja surowych widm (pelny zakres)
    # ----------------------------------------------------------
    print("\n  Generowanie wykresow surowych widm...")
    plot_raw_spectra_from_means(wavelengths, mean_spectra, concentrations, OUTPUT_DIR)

    # Korelacja przed preprocessingiem (pelny zakres)
    plot_correlation_heatmap(X_raw, y, wavelengths, OUTPUT_DIR)

    # ----------------------------------------------------------
    # Selekcja pasm - odciecie szumnych krawedzi detektora
    # ----------------------------------------------------------
    band_mask = (wavelengths >= WAVELENGTH_MIN) & (wavelengths <= WAVELENGTH_MAX)
    wavelengths = wavelengths[band_mask]
    X_raw = X_raw[:, band_mask]
    mean_spectra = [s[band_mask] for s in mean_spectra]
    print(f"\n  Selekcja pasm: {WAVELENGTH_MIN}-{WAVELENGTH_MAX} nm")
    print(f"  Pasma po selekcji: {len(wavelengths)} (z {band_mask.shape[0]})")
    print(f"  Zakres: {wavelengths[0]:.1f} - {wavelengths[-1]:.1f} nm")

    # ----------------------------------------------------------
    # ETAP 4: Preprocessing
    # ----------------------------------------------------------
    print("\n[4/6] Preprocessing danych...")

    # Podział na train/test po stężeniach (interpolacja)
    # Train: stężenia widziane podczas treningu
    # Test: stężenia niewidziane - testowanie interpolacji
    train_mask = np.isin(y, TRAIN_CONCENTRATIONS)
    test_mask = np.isin(y, TEST_CONCENTRATIONS)

    X_train_raw = X_raw[train_mask]
    y_train = y[train_mask]
    X_test_raw = X_raw[test_mask]
    y_test = y[test_mask]

    print(f"  Stezenia treningowe: {TRAIN_CONCENTRATIONS}")
    print(f"  Stezenia testowe:    {TEST_CONCENTRATIONS}")
    print(f"  Zbior treningowy: {X_train_raw.shape[0]} probek ({len(TRAIN_CONCENTRATIONS)} stezen)")
    print(f"  Zbior testowy:    {X_test_raw.shape[0]} probek ({len(TEST_CONCENTRATIONS)} stezen)")

    # Przygotowanie widm do wizualizacji (przed PCA)
    print("\n  Preprocessing (widma do wizualizacji):")
    X_viz = snv(X_raw.copy())
    X_viz = apply_savgol(X_viz, SAVGOL_WINDOW, SAVGOL_POLYORDER)
    X_viz = numerical_derivative(X_viz)

    # Widma po preprocessingu per stezenie
    X_per_conc = {}
    for conc in np.unique(y):
        mask = y == conc
        X_per_conc[conc] = X_viz[mask]

    plot_preprocessed_spectra(wavelengths, X_per_conc, OUTPUT_DIR)

    # Pipeline preprocessingu (z PCA)
    print("\n  Preprocessing pipeline (trening):")
    pipeline = PreprocessingPipeline(
        savgol_window=SAVGOL_WINDOW,
        savgol_polyorder=SAVGOL_POLYORDER,
        pca_variance=PCA_VARIANCE,
        pca_max_components=PCA_MAX_COMPONENTS
    )

    X_train = pipeline.fit_transform(X_train_raw, verbose=True)
    X_test = pipeline.transform(X_test_raw)

    print(f"\n  Wymiary po preprocessingu:")
    print(f"    Train: {X_train.shape}")
    print(f"    Test:  {X_test.shape}")

    # Mixup augmentacja - interpolacja miedzy sasiednimi stezeniami
    # Tworzy syntetyczne probki o posrednich stezeniach, ucząc model interpolacji
    print(f"\n  Mixup augmentacja ({N_MIXUP_PER_PAIR} probek/pare)...")
    rng_mix = np.random.RandomState(RANDOM_STATE + 1)
    sorted_train_concs = sorted(TRAIN_CONCENTRATIONS)
    X_mixup = []
    y_mixup = []
    for i in range(len(sorted_train_concs) - 1):
        c1, c2 = sorted_train_concs[i], sorted_train_concs[i + 1]
        mask1 = y_train == c1
        mask2 = y_train == c2
        X1 = X_train[mask1]
        X2 = X_train[mask2]
        for _ in range(N_MIXUP_PER_PAIR):
            idx1 = rng_mix.randint(0, len(X1))
            idx2 = rng_mix.randint(0, len(X2))
            lam = rng_mix.uniform(0.0, 1.0)
            X_mixup.append(lam * X1[idx1] + (1 - lam) * X2[idx2])
            y_mixup.append(lam * c1 + (1 - lam) * c2)
    X_train = np.vstack([X_train, np.array(X_mixup)])
    y_train = np.concatenate([y_train, np.array(y_mixup)])
    print(f"    Train po mixup: {X_train.shape}")
    print(f"    Zakres etykiet treningowych: {y_train.min():.2f} - {y_train.max():.2f}")

    # PCA scatter plot
    X_all_pca = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    plot_pca_scatter(X_all_pca, y_all, pipeline.explained_variance, OUTPUT_DIR)

    # ----------------------------------------------------------
    # ETAP 5: Trening i ewaluacja modeli
    # ----------------------------------------------------------
    print("\n[5/6] Trening i ewaluacja modeli...")

    all_results = []

    # --- Tylko SVR (pozostale modele zakomentowane) ---
    print("\n" + "-" * 50)
    print("MODEL: SVR (Support Vector Regression, jadro RBF)")
    print("-" * 50)
    results = train_and_evaluate(X_train, y_train, X_test, y_test,
                                 model_type='svr', verbose=True)
    all_results.append(results)
    save_model_log(results, LOG_DIR)

    # model_types_disabled = [
    #     ('ridge', 'Ridge Regression (baseline liniowy)'),
    #     ('mlp', 'MLP (Multi-Layer Perceptron, aktywacja ReLU)'),
    #     ('rf',  'Random Forest'),
    #     ('gb',  'Gradient Boosting'),
    # ]
    # for mtype, description in model_types_disabled:
    #     print("\n" + "-" * 50)
    #     print(f"MODEL: {description}")
    #     print("-" * 50)
    #     results = train_and_evaluate(X_train, y_train, X_test, y_test,
    #                                  model_type=mtype, verbose=True)
    #     all_results.append(results)
    #     save_model_log(results, LOG_DIR)

    # Stacking zakomentowany (wymaga modeli bazowych)
    # print("\n" + "-" * 50)
    # print("MODEL: Stacking (SVR + MLP + RF + GB -> Ridge)")
    # print("-" * 50)
    # base_models = { ... }
    # stacking_results = train_and_evaluate(...)
    # all_results.append(stacking_results)
    # save_model_log(stacking_results, LOG_DIR)

    # ----------------------------------------------------------
    # ETAP 6: Wizualizacja wyników
    # ----------------------------------------------------------
    print("\n[6/6] Generowanie wykresow wynikowych...")

    for res in all_results:
        plot_predictions(res, OUTPUT_DIR)

    plot_comparison_table(all_results, OUTPUT_DIR)
    plot_all_models_comparison(all_results, OUTPUT_DIR)

    # ----------------------------------------------------------
    # PODSUMOWANIE
    # ----------------------------------------------------------
    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("PODSUMOWANIE WYNIKOW")
    print("=" * 70)

    # Naglowek tabeli - TRENING
    names = [r['model_name'] for r in all_results]
    print(f"\n  --- ZBIOR TRENINGOWY (stezenia: {TRAIN_CONCENTRATIONS}) ---")
    header = f"  {'Metryka':<12}" + "".join(f"{n:>16}" for n in names)
    print(f"\n{header}")
    print(f"  {'-'*12}" + "".join(f" {'-'*15}" for _ in names))
    for metric in ['RMSE', 'R2', 'MAE']:
        row = f"  {metric:<12}"
        for r in all_results:
            row += f"{r['train_metrics'][metric]:>16.4f}"
        print(row)

    # Naglowek tabeli - TEST
    print(f"\n  --- ZBIOR TESTOWY (stezenia: {TEST_CONCENTRATIONS}) ---")
    header = f"  {'Metryka':<12}" + "".join(f"{n:>16}" for n in names)
    print(f"\n{header}")
    print(f"  {'-'*12}" + "".join(f" {'-'*15}" for _ in names))
    for metric in ['RMSE', 'R2', 'MAE']:
        row = f"  {metric:<12}"
        for r in all_results:
            row += f"{r['test_metrics'][metric]:>16.4f}"
        print(row)

    # Najlepszy model
    best = max(all_results, key=lambda r: r['test_metrics']['R2'])
    print(f"\n  >>> Najlepszy model: {best['model_name']}")
    print(f"      Train: R2={best['train_metrics']['R2']:.4f}, RMSE={best['train_metrics']['RMSE']:.4f}")
    print(f"      Test:  R2={best['test_metrics']['R2']:.4f}, RMSE={best['test_metrics']['RMSE']:.4f}")

    print(f"\n  Liczba komponentow PCA: {pipeline.n_components}")
    print(f"  Wyjasniona wariancja:  {sum(pipeline.explained_variance)*100:.2f}%")
    print(f"\n  Czas wykonania: {elapsed:.1f}s")
    print(f"  Wyniki zapisano w: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()
