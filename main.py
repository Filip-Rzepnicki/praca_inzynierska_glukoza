"""
Główny skrypt pipeline'u analizy stężenia glukozy
metodą obrazowania hiperspektralnego (HSI) i sztucznej inteligencji.

Na podstawie: Wawerski et al., "Machine Learning Method and Hyperspectral Imaging
for Precise Determination of Glucose and Silicon Levels", Sensors 2024, 24, 1306.

Sensor: Specim FX10 (VNIR 400-999 nm, 448 pasm)
Stężenia glukozy: 0-20% (co 2%, metoda wagowa m/m)
Modele: SVR (RBF) i MLP (ReLU)

================================ OPIS SKRYPTU ================================
To główny ORKIESTRATOR całego pipeline'u - spina ze sobą pozostałe moduły:
  data_loader     -> wczytanie i kalibracja radiometryczna
  roi_extraction  -> wycięcie ROI + augmentacja sub-ROI
  preprocessing   -> SNV -> MinMax -> SavGol -> pochodna -> PCA
  models          -> trening i ewaluacja SVR (i innych)
  visualization   -> wykresy wyników

Przepływ danych (kształty tablic):
  11x kostka (650,1024,448) -> sub-ROI (N,448) -> selekcja pasm (N,~101)
  -> podział train/test -> preprocessing (n, k_pca) -> Mixup -> SVR -> metryki

Pipeline ma 10 wariantów (liczba sub-ROI + opcjonalny "test-leak"),
wybieranych interaktywnie na starcie - patrz choose_pipeline_variant().
============================================================================
"""

import os
import sys
import gc
import time
import numpy as np

# Moduły projektu
from data_loader import find_sample_dirs, load_sample, radiometric_calibration
from roi_extraction import select_roi_center, extract_pixels, filter_pixels, extract_subroi_means
from preprocessing import (
    PreprocessingPipeline, SelectKBestPipeline, SNVOnlyPipeline,
    snv, apply_savgol, numerical_derivative
)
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

# Katalog wyjściowy na wyniki (ustawiany dynamicznie wg wybranego wariantu)
OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki"
LOG_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki\modele"

# Wariant test-leak (ustawiany dynamicznie wg wybranego wariantu)
USE_TEST_LEAK = False
N_TEST_LEAK_PER_CONC = 50  # liczba patchy per stezenie testowe przenoszona do treningu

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

# Tryb absorbancji (log(1/R)) - prawo Lamberta-Beera
USE_ABSORBANCE = False  # domyslnie wylaczony, wlaczany dla drugiego przebiegu

# SelectKBest - selekcja cech zamiast PCA (testujemy dwie wartosci)
SELECTKBEST_K_VALUES = [20, 50]

# Water Peak - waski zakres wokol nadtonu absorpcji wody/glukozy
WATER_PEAK_MIN = 900.0  # nm
WATER_PEAK_MAX = 970.0  # nm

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


def choose_pipeline_variant():
    """Interaktywny wybor wariantu pipeline'u i ustawienie parametrow.

    Każdy wariant różni się dwiema rzeczami: liczbą sub-ROI (N_SUBROIS)
    oraz tym, czy stosujemy test-leak (USE_TEST_LEAK) i ile próbek przenosimy
    (N_TEST_LEAK_PER_CONC). Funkcja modyfikuje zmienne GLOBALNE (stąd 'global'),
    aby reszta main() korzystała z wybranych ustawień, i tworzy folder wyjściowy
    wraz z plikiem README opisującym konfigurację.
    """
    global N_SUBROIS, OUTPUT_DIR, LOG_DIR, USE_TEST_LEAK, N_TEST_LEAK_PER_CONC

    print("=" * 70)
    print("WYBOR WARIANTU PIPELINE'U")
    print("=" * 70)
    print("  1) 500 sub-ROI per stezenie (baseline, szybszy)")
    print("  2) 1000 sub-ROI per stezenie (wiecej augmentacji, wolniejszy)")
    print("  3) 500 sub-ROI + 150 patchy testowych w treningu")
    print("     (50 patchy z kazdego stezenia testowego 2%/6%/14% dodanych do treningu)")
    print("  4) 1500 sub-ROI per stezenie (duza augmentacja)")
    print("  5) 2000 sub-ROI per stezenie (maksymalna augmentacja, najwolniejszy)")
    print("  6) 1000 sub-ROI + 300 patchy testowych w treningu")
    print("     (100 patchy z kazdego stezenia testowego 2%/6%/14% dodanych do treningu)")
    print("  7) 1000 sub-ROI + 450 patchy testowych w treningu")
    print("     (150 patchy z kazdego stezenia testowego 2%/6%/14% dodanych do treningu)")
    print("  8) 1000 sub-ROI + 900 patchy testowych w treningu")
    print("     (300 patchy z kazdego stezenia testowego 2%/6%/14% dodanych do treningu)")
    print("  9) 1200 sub-ROI + 1200 patchy testowych w treningu")
    print("     (400 patchy z kazdego stezenia testowego 2%/6%/14% dodanych do treningu)")
    print(" 10) 1200 sub-ROI + 1200 patchy test w treningu [model Voting SVR+CNN]")
    print("     (400 patchy z kazdego stezenia testowego 2%/6%/14% dodanych do treningu)")
    print("-" * 70)

    while True:
        choice = input("Wybierz wariant [1/2/3/4/5/6/7/8/9/10]: ").strip()
        if choice in ('1', '2', '3', '4', '5', '6', '7', '8', '9', '10'):
            break
        print("  Nieprawidlowy wybor - wpisz 1, 2, 3, 4, 5, 6, 7, 8, 9 lub 10.")

    if choice == '1':
        N_SUBROIS = 500
        USE_TEST_LEAK = False
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_500subroi"
        variant_name = "Wariant 1: 500 sub-ROI (baseline)"
        variant_desc = (
            "500 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "Scisly podzial train/test po stezeniach - zaden piksel ze stezen testowych\n"
            "(2%, 6%, 14%) NIE wystepuje w zbiorze treningowym. Test: 1500 probek (3x500)."
        )
    elif choice == '2':
        N_SUBROIS = 1000
        USE_TEST_LEAK = False
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_1000subroi"
        variant_name = "Wariant 2: 1000 sub-ROI (wiecej danych)"
        variant_desc = (
            "1000 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "Scisly podzial train/test po stezeniach - zaden piksel ze stezen testowych\n"
            "(2%, 6%, 14%) NIE wystepuje w zbiorze treningowym. Test: 3000 probek (3x1000).\n"
            "Cel: sprawdzic czy wiecej augmentacji poprawia generalizacje modelu."
        )
    elif choice == '3':
        N_SUBROIS = 500
        USE_TEST_LEAK = True
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_500subroi_testmix"
        variant_name = "Wariant 3: 500 sub-ROI + test leak (150 patchy)"
        variant_desc = (
            "500 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego\n"
            "(2%, 6%, 14%) losowo wybranych 50 patchy jest PRZENOSZONYCH do zbioru treningowego.\n"
            "Lacznie 150 prawdziwych probek test dodanych do treningu (bez mixup).\n"
            "Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 50 probkami kazde.\n"
            "Zbior testowy: 1350 probek (3x450). Cel: sprawdzic, czy model potrafi interpolowac\n"
            "gdy widzial kilka przykladow ze stezen docelowych."
        )
    elif choice == '4':
        N_SUBROIS = 1500
        USE_TEST_LEAK = False
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_1500subroi"
        variant_name = "Wariant 4: 1500 sub-ROI (duza augmentacja)"
        variant_desc = (
            "1500 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "Scisly podzial train/test po stezeniach - zaden piksel ze stezen testowych\n"
            "(2%, 6%, 14%) NIE wystepuje w zbiorze treningowym. Test: 4500 probek (3x1500).\n"
            "Cel: sprawdzic czy dalsze zwiekszenie augmentacji (ponad 1000) poprawia wyniki."
        )
    elif choice == '5':
        N_SUBROIS = 2000
        USE_TEST_LEAK = False
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_2000subroi"
        variant_name = "Wariant 5: 2000 sub-ROI (maksymalna augmentacja)"
        variant_desc = (
            "2000 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "Scisly podzial train/test po stezeniach - zaden piksel ze stezen testowych\n"
            "(2%, 6%, 14%) NIE wystepuje w zbiorze treningowym. Test: 6000 probek (3x2000).\n"
            "Cel: sprawdzic czy maksymalna augmentacja (2000) poprawia wyniki wzgledem mniejszych wariantow."
        )
    elif choice == '6':
        N_SUBROIS = 1000
        USE_TEST_LEAK = True
        N_TEST_LEAK_PER_CONC = 100
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_1000subroi_testmix"
        variant_name = "Wariant 6: 1000 sub-ROI + test leak (300 patchy)"
        variant_desc = (
            "1000 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego\n"
            "(2%, 6%, 14%) losowo wybranych 100 patchy jest PRZENOSZONYCH do zbioru treningowego.\n"
            "Lacznie 300 prawdziwych probek test dodanych do treningu (bez mixup).\n"
            "Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 100 probkami kazde.\n"
            "Zbior testowy: 2700 probek (3x900). Cel: sprawdzic, czy model potrafi interpolowac\n"
            "gdy widzial wiecej przykladow ze stezen docelowych (przy 1000 sub-ROI)."
        )
    elif choice == '7':
        N_SUBROIS = 1000
        USE_TEST_LEAK = True
        N_TEST_LEAK_PER_CONC = 150
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_1000subroi_testmix450"
        variant_name = "Wariant 7: 1000 sub-ROI + test leak (450 patchy)"
        variant_desc = (
            "1000 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego\n"
            "(2%, 6%, 14%) losowo wybranych 150 patchy jest PRZENOSZONYCH do zbioru treningowego.\n"
            "Lacznie 450 prawdziwych probek test dodanych do treningu (bez mixup).\n"
            "Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 150 probkami kazde.\n"
            "Zbior testowy: 2550 probek (3x850). Cel: sprawdzic, czy jeszcze wiecej przykladow\n"
            "ze stezen docelowych (150 vs 100 z wariantu 6) poprawia interpolacje."
        )
    elif choice == '8':
        N_SUBROIS = 1000
        USE_TEST_LEAK = True
        N_TEST_LEAK_PER_CONC = 300
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_1000subroi_testmix900"
        variant_name = "Wariant 8: 1000 sub-ROI + test leak (900 patchy)"
        variant_desc = (
            "1000 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego\n"
            "(2%, 6%, 14%) losowo wybranych 300 patchy jest PRZENOSZONYCH do zbioru treningowego.\n"
            "Lacznie 900 prawdziwych probek test dodanych do treningu (bez mixup).\n"
            "Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 300 probkami kazde.\n"
            "Zbior testowy: 2100 probek (3x700). Cel: sprawdzic, czy bardzo duza liczba przykladow\n"
            "ze stezen docelowych (300 vs 150 z wariantu 7) poprawia interpolacje."
        )
    elif choice == '9':
        N_SUBROIS = 1200
        USE_TEST_LEAK = True
        N_TEST_LEAK_PER_CONC = 400
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_1200subroi_testmix1200"
        variant_name = "Wariant 9: 1200 sub-ROI + test leak (1200 patchy)"
        variant_desc = (
            "1200 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego\n"
            "(2%, 6%, 14%) losowo wybranych 400 patchy jest PRZENOSZONYCH do zbioru treningowego.\n"
            "Lacznie 1200 prawdziwych probek test dodanych do treningu (bez mixup).\n"
            "Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 400 probkami kazde.\n"
            "Zbior testowy: 2400 probek (3x800). Cel: sprawdzic skrajny przypadek - duzo sub-ROI\n"
            "(1200) i jeszcze wiecej przykladow testowych w treningu (400 per stezenie)."
        )
    else:  # '10'
        N_SUBROIS = 1200
        USE_TEST_LEAK = True
        N_TEST_LEAK_PER_CONC = 400
        OUTPUT_DIR = r"C:\Users\troll\Desktop\inżynierka\kod\wyniki_1200subroi_testmix1200_voting"
        variant_name = "Wariant 10: 1200 sub-ROI + test leak (1200 patchy) [Voting SVR+CNN]"
        variant_desc = (
            "1200 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).\n"
            "MODEL: Voting (SVR + 1D-CNN) - hybrydowy, SVR i CNN trenowane osobno,\n"
            "predykcja to srednia (wagi 0.5/0.5). SVR samodzielnie - ZAKOMENTOWANY.\n"
            "UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego\n"
            "(2%, 6%, 14%) losowo wybranych 400 patchy jest PRZENOSZONYCH do zbioru treningowego.\n"
            "Lacznie 1200 prawdziwych probek test dodanych do treningu (bez mixup).\n"
            "Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 400 probkami kazde.\n"
            "Zbior testowy: 2400 probek (3x800). Cel: porownac wyniki CNN+SVR z wariantem 9 (sam SVR)\n"
            "przy identycznej konfiguracji danych."
        )

    LOG_DIR = os.path.join(OUTPUT_DIR, "modele")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # Zapisz README z opisem wariantu
    readme_path = os.path.join(OUTPUT_DIR, "README.txt")
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(variant_name + "\n")
        f.write("=" * 70 + "\n\n")
        f.write(variant_desc + "\n\n")
        f.write("Parametry:\n")
        f.write(f"  N_SUBROIS            = {N_SUBROIS}\n")
        f.write(f"  USE_TEST_LEAK        = {USE_TEST_LEAK}\n")
        if USE_TEST_LEAK:
            f.write(f"  N_TEST_LEAK_PER_CONC = {N_TEST_LEAK_PER_CONC}\n")
        f.write(f"  TRAIN_CONCENTRATIONS = {TRAIN_CONCENTRATIONS}\n")
        f.write(f"  TEST_CONCENTRATIONS  = {TEST_CONCENTRATIONS}\n")
        f.write(f"  WAVELENGTH_MIN/MAX   = {WAVELENGTH_MIN}-{WAVELENGTH_MAX} nm\n")
        f.write(f"  SAVGOL_WINDOW/POLY   = {SAVGOL_WINDOW}/{SAVGOL_POLYORDER}\n")
        f.write(f"  PCA_MAX_COMPONENTS   = {PCA_MAX_COMPONENTS} (var>={PCA_VARIANCE})\n")
        f.write(f"  N_MIXUP_PER_PAIR     = {N_MIXUP_PER_PAIR}\n")
        f.write(f"  SELECTKBEST_K        = {SELECTKBEST_K_VALUES}\n")
        f.write(f"  WATER_PEAK           = {WATER_PEAK_MIN}-{WATER_PEAK_MAX} nm\n")

    print(f"\n  Wybrany wariant: {variant_name}")
    print(f"  Folder wyjsciowy: {OUTPUT_DIR}")
    print(f"  README: {readme_path}\n")


def main():
    start_time = time.time()

    # Interaktywny wybor wariantu pipeline'u (ustawia N_SUBROIS, OUTPUT_DIR, LOG_DIR, USE_TEST_LEAK)
    choose_pipeline_variant()

    print("=" * 70)
    print("ANALIZA STEZENIA GLUKOZY - HSI + AI")
    print("=" * 70)

    # ----------------------------------------------------------
    # ETAP 1-3: Ladowanie danych, kalibracja, ekstrakcja ROI
    # (przetwarzanie po jednej probce - oszczednosc RAM)
    # ----------------------------------------------------------
    print("\n[1/6] Ladowanie danych hiperspektralnych i kalibracja radiometryczna...")
    print("[2/6] Ekstrakcja ROI i budowa datasetu...")

    # Znajdź foldery próbek (stężenie zakodowane w nazwie "p<N>_...")
    sample_dirs = find_sample_dirs(DATA_ROOT)
    if not sample_dirs:
        raise FileNotFoundError(f"Nie znaleziono probek w {DATA_ROOT}")

    all_pixels = []        # lista macierzy sub-ROI (po jednej na stężenie)
    all_labels = []        # lista etykiet (stężeń) odpowiadających sub-ROI
    mean_spectra = []      # srednie widma do wizualizacji (1 na stężenie)
    concentrations = []    # lista stężeń w kolejności wczytywania
    wavelengths = None     # wektor długości fal (wczytany raz - wspólny)

    # --- Pętla po próbkach: przetwarzamy JEDNĄ naraz (oszczędność RAM) ---
    # Pełna kostka float32 to ~1.2 GB; trzymanie 11 naraz wysadziłoby pamięć.
    for conc, sample_dir in sample_dirs:
        print(f"  Ladowanie probki {conc}% z {os.path.basename(sample_dir)}...")

        # Wczytaj raw + white + dark dla tej próbki
        sample_data = load_sample(sample_dir)
        if wavelengths is None:
            wavelengths = sample_data['wavelengths']

        # Surowe zliczenia detektora -> reflektancja fizyczna
        refl = radiometric_calibration(
            sample_data['raw'], sample_data['white'], sample_data['dark']
        )
        del sample_data  # zwolnij surowe kostki - już niepotrzebne

        # Srednie widmo z małego centralnego okna (tylko do wykresu surowych widm)
        h, w, b = refl.shape
        cy, cx = h // 2, w // 2
        roi_viz = refl[cy-50:cy+50, cx-100:cx+100, :]
        mean_spectra.append(roi_viz.mean(axis=(0, 1)))

        # Wytnij właściwy ROI (200x400), a potem natychmiast zwolnij pełną kostkę
        roi = select_roi_center(refl, ROI_HEIGHT, ROI_WIDTH)
        del refl              # zwolnij ~1.2 GB pełnej kostki reflektancji
        gc.collect()          # wymuś odzyskanie pamięci przez garbage collector

        # Augmentacja: N losowych patchy 30x60 -> N uśrednionych widm.
        # Ziarno 42+conc daje różne (ale powtarzalne) patche dla każdego stężenia.
        subroi_means = extract_subroi_means(
            roi, n_subrois=N_SUBROIS,
            patch_h=SUBROI_PATCH_H, patch_w=SUBROI_PATCH_W,
            random_state=42 + int(conc)
        )
        del roi

        # Zapamiętaj tylko lekką macierz (N, 448) i etykiety = stężenie
        all_pixels.append(subroi_means)
        all_labels.append(np.full(subroi_means.shape[0], conc, dtype=np.float32))
        concentrations.append(conc)

        print(f"    {subroi_means.shape[0]} sub-ROI srednich, srednia reflektancja: {subroi_means.mean():.4f}")

    # Sklej wszystkie stężenia w jeden zbiór: X_raw (suma_N, 448), y (suma_N,)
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
    # Zachowaj pelny zakres (448 pasm) do eksperymentu Water Peak
    wavelengths_full = wavelengths.copy()
    X_raw_full = X_raw.copy()

    # Maska logiczna: True dla pasm w oknie 750-960 nm. Odcinamy pasma
    # zdominowane przez chlorofil (<750) i szum detektora (>960).
    band_mask = (wavelengths >= WAVELENGTH_MIN) & (wavelengths <= WAVELENGTH_MAX)
    wavelengths = wavelengths[band_mask]           # ~101 długości fal
    X_raw = X_raw[:, band_mask]                    # (N, 448) -> (N, ~101)
    mean_spectra = [s[band_mask] for s in mean_spectra]
    print(f"\n  Selekcja pasm: {WAVELENGTH_MIN}-{WAVELENGTH_MAX} nm")
    print(f"  Pasma po selekcji: {len(wavelengths)} (z {band_mask.shape[0]})")
    print(f"  Zakres: {wavelengths[0]:.1f} - {wavelengths[-1]:.1f} nm")

    # ----------------------------------------------------------
    # ETAP 4: Preprocessing
    # ----------------------------------------------------------
    print("\n[4/6] Preprocessing danych...")

    # --- Podział na train/test PO STĘŻENIACH (zadanie interpolacji) ---
    # Train: stężenia [0,4,8,10,12,16,18,20]% - widziane podczas treningu.
    # Test:  stężenia [2,6,14]% - NIEwidziane; model musi je zinterpolować.
    # isin() zwraca maskę True tam, gdzie y należy do danej listy stężeń.
    train_mask = np.isin(y, TRAIN_CONCENTRATIONS)
    test_mask = np.isin(y, TEST_CONCENTRATIONS)

    # --- Opcjonalny "test-leak" (warianty 3,6,7,8,9,10) ---
    # Świadomie przenosimy część próbek stężeń testowych do treningu,
    # aby zbadać GÓRNĄ GRANICĘ modelu, gdy zna kilka przykładów stężeń docelowych.
    # UWAGA: to NIE jest uczciwa ewaluacja - tylko eksperyment badawczy.
    if USE_TEST_LEAK:
        rng_leak = np.random.RandomState(RANDOM_STATE + 100)  # osobne ziarno losowania
        n_moved = 0
        for tc in TEST_CONCENTRATIONS:
            # Indeksy wszystkich próbek danego stężenia testowego
            conc_indices = np.where(y == tc)[0]
            # Wylosuj N_TEST_LEAK_PER_CONC z nich (bez powtórzeń) do przeniesienia
            leak_indices = rng_leak.choice(conc_indices, size=N_TEST_LEAK_PER_CONC, replace=False)
            train_mask[leak_indices] = True   # dodaj do treningu
            test_mask[leak_indices] = False   # usuń z testu
            n_moved += len(leak_indices)
        print(f"  [Wariant 3] Przeniesiono {n_moved} patchy z testu do treningu "
              f"({N_TEST_LEAK_PER_CONC} per stezenie testowe)")

    X_train_raw = X_raw[train_mask]
    y_train = y[train_mask]
    X_test_raw = X_raw[test_mask]
    y_test = y[test_mask]

    effective_train_concs = sorted(np.unique(y_train).tolist())
    effective_test_concs = sorted(np.unique(y_test).tolist())

    print(f"  Stezenia treningowe: {TRAIN_CONCENTRATIONS}")
    print(f"  Stezenia testowe:    {TEST_CONCENTRATIONS}")
    if USE_TEST_LEAK:
        print(f"  Efektywne stezenia w treningu: {effective_train_concs}")
    print(f"  Zbior treningowy: {X_train_raw.shape[0]} probek ({len(effective_train_concs)} unikalnych stezen)")
    print(f"  Zbior testowy:    {X_test_raw.shape[0]} probek ({len(effective_test_concs)} unikalnych stezen)")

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

    # fit_transform UCZY parametry (scaler, PCA) na treningu...
    X_train = pipeline.fit_transform(X_train_raw, verbose=True)
    # ...a transform STOSUJE te same parametry na teście (brak data leakage)
    X_test = pipeline.transform(X_test_raw)

    print(f"\n  Wymiary po preprocessingu:")
    print(f"    Train: {X_train.shape}")
    print(f"    Test:  {X_test.shape}")

    # Zachowaj dane PRZED mixup do walidacji krzyżowej.
    # CV ma oceniać model na REALNYCH danych, nie na syntetycznych interpolacjach.
    X_train_cv = X_train.copy()
    y_train_cv = y_train.copy()
    groups_cv = y_train.copy()  # grupy = stezenia (GroupKFold trzyma stężenie w 1 foldzie)

    # Mixup augmentacja - interpolacja miedzy sasiednimi stezeniami
    # Tworzy syntetyczne probki o posrednich stezeniach, ucząc model interpolacji
    print(f"\n  Mixup augmentacja ({N_MIXUP_PER_PAIR} probek/pare)...")
    rng_mix = np.random.RandomState(RANDOM_STATE + 1)
    # Pary tworzymy tylko z SĄSIEDNICH stężeń (posortowanych), by interpolacja
    # była fizycznie sensowna (widmo 5% leży między 4% a 8%, nie między 4% a 18%).
    sorted_train_concs = effective_train_concs
    print(f"    Pary mixup po stezeniach: {sorted_train_concs}")
    X_mixup = []
    y_mixup = []
    for i in range(len(sorted_train_concs) - 1):
        c1, c2 = sorted_train_concs[i], sorted_train_concs[i + 1]  # para sąsiednich stężeń
        mask1 = y_train_cv == c1
        mask2 = y_train_cv == c2
        X1 = X_train_cv[mask1]    # widma stężenia c1
        X2 = X_train_cv[mask2]    # widma stężenia c2
        for _ in range(N_MIXUP_PER_PAIR):
            # Wylosuj po jednym widmie z każdego stężenia i współczynnik mieszania λ
            idx1 = rng_mix.randint(0, len(X1))
            idx2 = rng_mix.randint(0, len(X2))
            lam = rng_mix.uniform(0.0, 1.0)   # λ ~ U(0,1) - rozkład jednostajny
            # Próbka syntetyczna: liniowa interpolacja widma I etykiety tym samym λ
            X_mixup.append(lam * X1[idx1] + (1 - lam) * X2[idx2])
            y_mixup.append(lam * c1 + (1 - lam) * c2)
    # Dołącz próbki syntetyczne do oryginalnych -> finalny zbiór treningowy
    X_train = np.vstack([X_train_cv, np.array(X_mixup)])
    y_train = np.concatenate([y_train_cv, np.array(y_mixup)])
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

    # === GRUPA A: Modele na standardowym preprocessingu (PCA) ===

    # --- Model 1: SVR (model GŁÓWNY pracy) ---
    # X_train/y_train  -> finalny trening (Z augmentacją Mixup)
    # X_cv/y_cv/groups -> GridSearchCV i CV (BEZ Mixup, GroupKFold po stężeniu)
    print("\n" + "-" * 50)
    print("MODEL 1: SVR (Support Vector Regression, jadro RBF)")
    print("-" * 50)
    results_svr = train_and_evaluate(X_train, y_train, X_test, y_test,
                                     model_type='svr', verbose=True,
                                     X_cv=X_train_cv, y_cv=y_train_cv, groups_cv=groups_cv)
    all_results.append(results_svr)
    save_model_log(results_svr, LOG_DIR)  # zapis wyników do pliku .txt

    # # --- Model 2: PLS (Partial Least Squares - klasyka chemometrii) ---
    # print("\n" + "-" * 50)
    # print("MODEL 2: PLS (Partial Least Squares Regression)")
    # print("-" * 50)
    # results_pls = train_and_evaluate(X_train, y_train, X_test, y_test,
    #                                  model_type='pls', verbose=True,
    #                                  X_cv=X_train_cv, y_cv=y_train_cv, groups_cv=groups_cv)
    # all_results.append(results_pls)
    # save_model_log(results_pls, LOG_DIR)

    # # --- Model 3: 1D-CNN (PyTorch) ---
    # print("\n" + "-" * 50)
    # print("MODEL 3: 1D-CNN (Convolutional Neural Network)")
    # print("-" * 50)
    # results_cnn = train_and_evaluate(X_train, y_train, X_test, y_test,
    #                                  model_type='cnn', verbose=True,
    #                                  X_cv=X_train_cv, y_cv=y_train_cv, groups_cv=groups_cv)
    # all_results.append(results_cnn)
    # save_model_log(results_cnn, LOG_DIR)

    # # --- Model 4: Voting SVR+CNN (hybrydowy) ---
    # print("\n" + "-" * 50)
    # print("MODEL 4: Voting (SVR + 1D-CNN)")
    # print("-" * 50)
    # results_voting = train_and_evaluate(X_train, y_train, X_test, y_test,
    #                                     model_type='voting_svr_cnn', verbose=True,
    #                                     X_cv=X_train_cv, y_cv=y_train_cv, groups_cv=groups_cv)
    # all_results.append(results_voting)
    # save_model_log(results_voting, LOG_DIR)

    # ====================================================================
    # GRUPY B, C, D - ZAKOMENTOWANE (uruchamiany tylko Voting SVR+CNN)
    # Ustaw RUN_EXTRA_EXPERIMENTS=True aby przywrocic SelectKBest, Absorbancje, WaterPeak.
    # ====================================================================
    RUN_EXTRA_EXPERIMENTS = False
    if RUN_EXTRA_EXPERIMENTS:
        # === GRUPA B: SVR + SelectKBest (selekcja cech zamiast PCA) ===

        y_train_orig = y[train_mask]
        model_num = 5
        for k_val in SELECTKBEST_K_VALUES:
            print("\n" + "=" * 50)
            print(f"EKSPERYMENT: SelectKBest k={k_val} (selekcja cech zamiast PCA)")
            print("=" * 50)
            pipeline_skb = SelectKBestPipeline(
                k=k_val, score_func='f_regression',
                savgol_window=SAVGOL_WINDOW, savgol_polyorder=SAVGOL_POLYORDER
            )
            X_train_skb = pipeline_skb.fit_transform(X_train_raw, y_train_orig, verbose=True)
            X_test_skb = pipeline_skb.transform(X_test_raw)

            # Mixup dla SelectKBest
            rng_skb = np.random.RandomState(RANDOM_STATE + 3 + k_val)
            X_mixup_skb, y_mixup_skb = [], []
            for i in range(len(sorted_train_concs) - 1):
                c1, c2 = sorted_train_concs[i], sorted_train_concs[i + 1]
                X1 = X_train_skb[y_train_orig == c1]
                X2 = X_train_skb[y_train_orig == c2]
                for _ in range(N_MIXUP_PER_PAIR):
                    idx1 = rng_skb.randint(0, len(X1))
                    idx2 = rng_skb.randint(0, len(X2))
                    lam = rng_skb.uniform(0.0, 1.0)
                    X_mixup_skb.append(lam * X1[idx1] + (1 - lam) * X2[idx2])
                    y_mixup_skb.append(lam * c1 + (1 - lam) * c2)
            X_train_skb_aug = np.vstack([X_train_skb, np.array(X_mixup_skb)])
            y_train_skb_aug = np.concatenate([y_train_orig, np.array(y_mixup_skb)])
            print(f"  Train (SelectKBest k={k_val}) po mixup: {X_train_skb_aug.shape}")

            # Dane CV dla SelectKBest (przed mixup, z grupami)
            groups_cv_skb = y_train_orig.copy()

            print("\n" + "-" * 50)
            print(f"MODEL {model_num}: SVR + SelectKBest (k={k_val})")
            print("-" * 50)
            results_skb = train_and_evaluate(X_train_skb_aug, y_train_skb_aug,
                                             X_test_skb, y_test,
                                             model_type='svr', verbose=True,
                                             X_cv=X_train_skb, y_cv=y_train_orig,
                                             groups_cv=groups_cv_skb)
            results_skb['model_name'] = f'SVR (SelectK={k_val})'
            all_results.append(results_skb)
            save_model_log(results_skb, LOG_DIR)
            model_num += 1

        # === GRUPA C: Absorbancja (log(1/R)) ===

        print("\n" + "=" * 50)
        print("EKSPERYMENT: Absorbancja (log(1/R), prawo Lamberta-Beera)")
        print("=" * 50)
        pipeline_abs = PreprocessingPipeline(
            savgol_window=SAVGOL_WINDOW,
            savgol_polyorder=SAVGOL_POLYORDER,
            pca_variance=PCA_VARIANCE,
            pca_max_components=PCA_MAX_COMPONENTS,
            use_absorbance=True
        )
        X_train_abs = pipeline_abs.fit_transform(X_train_raw, verbose=True)
        X_test_abs = pipeline_abs.transform(X_test_raw)

        rng_abs = np.random.RandomState(RANDOM_STATE + 2)
        X_mixup_abs, y_mixup_abs = [], []
        for i in range(len(sorted_train_concs) - 1):
            c1, c2 = sorted_train_concs[i], sorted_train_concs[i + 1]
            X1 = X_train_abs[y_train_orig == c1]
            X2 = X_train_abs[y_train_orig == c2]
            for _ in range(N_MIXUP_PER_PAIR):
                idx1 = rng_abs.randint(0, len(X1))
                idx2 = rng_abs.randint(0, len(X2))
                lam = rng_abs.uniform(0.0, 1.0)
                X_mixup_abs.append(lam * X1[idx1] + (1 - lam) * X2[idx2])
                y_mixup_abs.append(lam * c1 + (1 - lam) * c2)
        X_train_abs_aug = np.vstack([X_train_abs, np.array(X_mixup_abs)])
        y_train_abs_aug = np.concatenate([y_train_orig, np.array(y_mixup_abs)])
        print(f"  Train (absorbancja) po mixup: {X_train_abs_aug.shape}")

        # --- Model 6: SVR + Absorbancja ---
        print("\n" + "-" * 50)
        print("MODEL 6: SVR + Absorbancja")
        print("-" * 50)
        groups_cv_abs = y_train_orig.copy()
        results_abs = train_and_evaluate(X_train_abs_aug, y_train_abs_aug,
                                         X_test_abs, y_test,
                                         model_type='svr', verbose=True,
                                         X_cv=X_train_abs, y_cv=y_train_orig,
                                         groups_cv=groups_cv_abs)
        results_abs['model_name'] = 'SVR (Absorbancja)'
        all_results.append(results_abs)
        save_model_log(results_abs, LOG_DIR)

        # --- Model 7: PLS + Absorbancja ---
        print("\n" + "-" * 50)
        print("MODEL 7: PLS + Absorbancja")
        print("-" * 50)
        results_pls_abs = train_and_evaluate(X_train_abs_aug, y_train_abs_aug,
                                             X_test_abs, y_test,
                                             model_type='pls', verbose=True,
                                             X_cv=X_train_abs, y_cv=y_train_orig,
                                             groups_cv=groups_cv_abs)
        results_pls_abs['model_name'] = 'PLS (Absorbancja)'
        all_results.append(results_pls_abs)
        save_model_log(results_pls_abs, LOG_DIR)

        # === GRUPA D: Water Peak Focusing (900-970nm, bez PCA) ===

        print("\n" + "=" * 50)
        print(f"EKSPERYMENT: Water Peak ({WATER_PEAK_MIN}-{WATER_PEAK_MAX} nm, bez PCA)")
        print("=" * 50)
        wp_mask = (wavelengths_full >= WATER_PEAK_MIN) & (wavelengths_full <= WATER_PEAK_MAX)
        X_raw_wp = X_raw_full[:, wp_mask]
        n_wp_bands = wp_mask.sum()
        print(f"  Pasma water peak: {n_wp_bands} (z {len(wavelengths_full)})")
        print(f"  Zakres: {wavelengths_full[wp_mask][0]:.1f} - {wavelengths_full[wp_mask][-1]:.1f} nm")

        X_train_wp_raw = X_raw_wp[train_mask]
        X_test_wp_raw = X_raw_wp[test_mask]

        pipeline_wp = SNVOnlyPipeline(use_minmax=True)
        X_train_wp = pipeline_wp.fit_transform(X_train_wp_raw, verbose=True)
        X_test_wp = pipeline_wp.transform(X_test_wp_raw)

        rng_wp = np.random.RandomState(RANDOM_STATE + 4)
        X_mixup_wp, y_mixup_wp = [], []
        for i in range(len(sorted_train_concs) - 1):
            c1, c2 = sorted_train_concs[i], sorted_train_concs[i + 1]
            X1 = X_train_wp[y_train_orig == c1]
            X2 = X_train_wp[y_train_orig == c2]
            for _ in range(N_MIXUP_PER_PAIR):
                idx1 = rng_wp.randint(0, len(X1))
                idx2 = rng_wp.randint(0, len(X2))
                lam = rng_wp.uniform(0.0, 1.0)
                X_mixup_wp.append(lam * X1[idx1] + (1 - lam) * X2[idx2])
                y_mixup_wp.append(lam * c1 + (1 - lam) * c2)
        X_train_wp_aug = np.vstack([X_train_wp, np.array(X_mixup_wp)])
        y_train_wp_aug = np.concatenate([y_train_orig, np.array(y_mixup_wp)])
        print(f"  Train (water peak) po mixup: {X_train_wp_aug.shape}")

        # --- Model 8: SVR + Water Peak (bez PCA) ---
        print("\n" + "-" * 50)
        print(f"MODEL 8: SVR + Water Peak ({WATER_PEAK_MIN}-{WATER_PEAK_MAX} nm, bez PCA)")
        print("-" * 50)
        groups_cv_wp = y_train_orig.copy()
        results_wp = train_and_evaluate(X_train_wp_aug, y_train_wp_aug,
                                        X_test_wp, y_test,
                                        model_type='svr', verbose=True,
                                        X_cv=X_train_wp, y_cv=y_train_orig,
                                        groups_cv=groups_cv_wp)
        results_wp['model_name'] = 'SVR (WaterPeak)'
        all_results.append(results_wp)
        save_model_log(results_wp, LOG_DIR)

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
