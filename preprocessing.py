"""
Moduł preprocessingu danych hiperspektralnych.
Zgodnie z metodyką artykułu (Wawerski et al., Sensors 2024):
1. Normalizacja (w tej wersji SNV - Standard Normal Variate)
2. Skalowanie liniowe do zakresu [0, 1]
3. Filtr Savitzky-Golay (okno=13, stopień=2)
4. Różniczkowanie numeryczne pierwszego rzędu (metoda różnic centralnych)
5. PCA - redukcja wymiarowości (>=99% wariancji)

================================ OPIS MODUŁU ================================
Surowe widma reflektancji są zaszumione i obarczone efektami rozproszenia
światła (różna jasność, kąt padania, grubość warstwy cieczy). Aby model
mógł "zobaczyć" subtelny sygnał glukozy, widma trzeba ustandaryzować.

Kluczowa zasada anty-wyciekowa (data leakage):
  - fit_transform()  -> uczy parametry (scaler, PCA) NA ZBIORZE TRENINGOWYM
  - transform()      -> stosuje TE SAME parametry na zbiorze testowym
Zbiór testowy NIGDY nie wpływa na parametry przekształceń.

Kolejność operacji (per widmo, jeśli nie zaznaczono inaczej):
  SNV -> MinMax -> Savitzky-Golay -> pochodna -> PCA
============================================================================
"""

import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression


def reflectance_to_absorbance(X: np.ndarray) -> np.ndarray:
    """
    Konwersja reflektancji na absorbancje wg prawa Lamberta-Beera:
    A = log10(1/R)

    Stezenie jest liniowo zalezne od absorbancji, co ulatwia modelowanie.

    Args:
        X: np.ndarray (n_samples, n_bands) - reflektancja (wartosci > 0)

    Returns:
        np.ndarray absorbancja

    Prawo Lamberta-Beera: A = ε·c·l, czyli absorbancja rośnie LINIOWO ze
    stężeniem c. Reflektancja takiej liniowości nie ma, stąd konwersja
    bywa korzystna dla modeli liniowych (tu testowana jako wariant).
    """
    # clip do >= 1e-6 zapobiega log(0) = -inf dla pikseli o zerowej reflektancji
    X_safe = np.clip(X, 1e-6, None)
    return np.log10(1.0 / X_safe)


def normalize_l2(X: np.ndarray) -> np.ndarray:
    """
    Normalizacja L2 (Euklidesowa) każdego wiersza (piksela).
    Każdy wektor spektralny jest dzielony przez swoją normę L2.

    Args:
        X: np.ndarray (n_samples, n_bands)

    Returns:
        np.ndarray znormalizowane dane

    Po normalizacji każde widmo ma długość (normę) równą 1 - usuwa to
    różnice w bezwzględnej intensywności. (Alternatywa dla SNV, obecnie
    nieużywana w głównym pipeline.)
    """
    # Norma L2 każdego wiersza; keepdims=True umożliwia dzielenie z broadcastingiem
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    # Zabezpieczenie przed dzieleniem przez zero
    norms = np.where(norms < 1e-10, 1e-10, norms)
    return X / norms


def snv(X: np.ndarray) -> np.ndarray:
    """
    Standard Normal Variate (SNV) - standardowa normalizacja w chemometrii.
    Kazde widmo jest centrowane (mean=0) i skalowane (std=1).
    Usuwa efekty rozproszenia swiatla i roznice w jasnosci bazowej miedzy probkami.

    Args:
        X: np.ndarray (n_samples, n_bands)

    Returns:
        np.ndarray znormalizowane dane

    WAŻNE: SNV działa WIERSZAMI (axis=1) - osobno dla każdego widma.
    Dwa widma o tym samym KSZTAŁCIE, ale różnej jasności bazowej, po SNV
    stają się niemal identyczne. To odróżnia SNV od skalowania MinMax,
    które działa kolumnami (per pasmo).
    """
    # Średnia i odchylenie standardowe liczone w obrębie KAŻDEGO widma
    means = X.mean(axis=1, keepdims=True)
    stds = X.std(axis=1, keepdims=True)
    # Zabezpieczenie przed dzieleniem przez zero (widmo płaskie -> std=0)
    stds = np.where(stds < 1e-10, 1e-10, stds)
    # Wzór SNV: (x - μ) / σ  -> wynik ma μ=0, σ=1 dla każdego widma
    return (X - means) / stds


def scale_minmax(X: np.ndarray, scaler: MinMaxScaler = None) -> tuple:
    """
    Skalowanie liniowe do zakresu [0, 1] per cecha (pasmo).

    Args:
        X: np.ndarray (n_samples, n_bands)
        scaler: opcjonalnie istniejący scaler (do transformacji zbioru testowego)

    Returns:
        tuple (X_scaled, scaler)

    Działa KOLUMNAMI (per pasmo): dla każdego pasma znajduje min i max
    i przeskalowuje do [0,1]. Gdy scaler=None, uczy się go na danych
    (zbiór treningowy); gdy podano gotowy scaler, tylko transformuje
    (zbiór testowy) - to chroni przed wyciekiem danych.
    """
    if scaler is None:
        # Tryb treningowy: naucz min/max z tych danych i przekształć
        scaler = MinMaxScaler(feature_range=(0, 1))
        X_scaled = scaler.fit_transform(X)
    else:
        # Tryb testowy: użyj min/max nauczonych wcześniej (na treningu)
        X_scaled = scaler.transform(X)
    return X_scaled, scaler


def apply_savgol(X: np.ndarray, window_length: int = 17, polyorder: int = 2) -> np.ndarray:
    """
    Filtr Savitzky-Golay stosowany wzdłuż osi spektralnej.

    Args:
        X: np.ndarray (n_samples, n_bands)
        window_length: szerokość okna filtra (nieparzysta)
        polyorder: stopień wielomianu

    Returns:
        np.ndarray przefiltrowane dane

    Filtr dopasowuje wielomian stopnia 'polyorder' do okna 'window_length'
    kolejnych pasm i zastępuje punkt środkowy wartością z wielomianu.
    Wygładza szum detektora ZACHOWUJĄC kształt pasm absorpcji (w przeciwieństwie
    do średniej kroczącej, która rozmywałaby piki). axis=1 -> wzdłuż pasm.
    """
    return savgol_filter(X, window_length=window_length, polyorder=polyorder, axis=1)


def numerical_derivative(X: np.ndarray) -> np.ndarray:
    """
    Różniczkowanie numeryczne pierwszego rzędu metodą różnic centralnych.
    Zmniejsza liczbę cech o 2 (brak wartości na krańcach).

    Args:
        X: np.ndarray (n_samples, n_bands)

    Returns:
        np.ndarray (n_samples, n_bands - 2) pochodna pierwszego rzędu

    Pochodna eksponuje ZMIANY w widmie (zbocza pasm absorpcji) i usuwa
    wolnozmienne tło / stały offset. Standardowy zabieg chemometryczny
    poprawiający rozdzielczość nakładających się nadtonów.
    """
    # Metoda różnic centralnych: f'(x) ≈ (f(x+h) - f(x-h)) / (2h), h = 1 pasmo.
    # X[:, 2:] to f(x+1), X[:, :-2] to f(x-1) -> wynik krótszy o 2 pasma.
    derivative = (X[:, 2:] - X[:, :-2]) / 2.0
    return derivative


def apply_pca(X: np.ndarray, variance_threshold: float = 0.95,
              pca_model: PCA = None, max_components: int = None) -> tuple:
    """
    PCA - redukcja wymiarowości z zachowaniem określonego % wariancji.

    Args:
        X: np.ndarray (n_samples, n_features)
        variance_threshold: próg skumulowanej wariancji (domyślnie 95%)
        pca_model: opcjonalnie istniejący model PCA (do transformacji zbioru testowego)
        max_components: twardy limit na liczbę komponentów PCA

    Returns:
        tuple (X_pca, pca_model, n_components, explained_variance_ratio)

    PCA znajduje nowe osie (składowe główne) będące kombinacjami liniowymi
    pasm, uporządkowane wg ilości wyjaśnianej wariancji. Pozwala opisać
    dane kilkunastoma liczbami zamiast ~99 pasmami, usuwając redundancję
    (sąsiednie pasma są silnie skorelowane).
    """
    if pca_model is None:
        # --- TRYB TRENINGOWY ---
        # Krok 1: dopasuj PCA z PEŁNĄ liczbą komponentów, by poznać
        # rozkład wariancji na poszczególne składowe.
        pca_full = PCA()
        pca_full.fit(X)

        # Skumulowana wariancja: ile % informacji wyjaśnia pierwszych k składowych
        cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
        # Najmniejsze k, dla którego skumulowana wariancja >= próg (np. 0.99).
        # argmax na masce logicznej zwraca indeks PIERWSZEGO True; +1 bo liczba > indeks.
        n_components = np.argmax(cumulative_variance >= variance_threshold) + 1

        # Twardy limit, by uniknąć zbyt wielu komponentów (ryzyko przeuczenia)
        if max_components is not None and n_components > max_components:
            n_components = max_components

        # Krok 2: dopasuj DOCELOWE PCA z wybraną liczbą komponentów i przekształć
        pca_model = PCA(n_components=n_components)
        X_pca = pca_model.fit_transform(X)

        return X_pca, pca_model, n_components, pca_model.explained_variance_ratio_
    else:
        # --- TRYB TESTOWY ---
        # Użyj komponentów nauczonych na treningu (bez ponownego dopasowania)
        X_pca = pca_model.transform(X)
        return X_pca, pca_model, pca_model.n_components_, pca_model.explained_variance_ratio_


class PreprocessingPipeline:
    """
    Klasa łącząca cały pipeline preprocessingu.
    Przechowuje stan (scalery, PCA) do zastosowania na zbiorze testowym.

    Użycie:
        pipe = PreprocessingPipeline(...)
        X_train = pipe.fit_transform(X_train_raw)  # uczy scaler + PCA
        X_test  = pipe.transform(X_test_raw)       # stosuje te same parametry
    """

    def __init__(self, savgol_window: int = 17, savgol_polyorder: int = 2,
                 pca_variance: float = 0.95, pca_max_components: int = None,
                 use_absorbance: bool = False):
        # Parametry filtra Savitzky-Golay
        self.savgol_window = savgol_window
        self.savgol_polyorder = savgol_polyorder
        # Parametry PCA
        self.pca_variance = pca_variance
        self.pca_max_components = pca_max_components
        # Czy konwertować reflektancję na absorbancję przed resztą kroków
        self.use_absorbance = use_absorbance

        # --- Stan uczony w fit_transform() (potrzebny w transform()) ---
        self.scaler = None             # nauczony MinMaxScaler (min/max per pasmo)
        self.pca_model = None          # nauczony model PCA (komponenty)
        self.n_components = None       # wybrana liczba komponentów PCA
        self.explained_variance = None # udział wariancji każdej składowej
        self.is_fitted = False         # zabezpieczenie przed transform() bez fit

    def fit_transform(self, X: np.ndarray, verbose: bool = True) -> np.ndarray:
        """Dopasowuje pipeline i transformuje dane treningowe."""
        if verbose:
            print(f"  Wejscie: {X.shape}")

        # 0. Opcjonalna konwersja na absorbancje (przed SNV)
        if self.use_absorbance:
            X = reflectance_to_absorbance(X)
            if verbose:
                print(f"  Po konwersji na absorbancje: {X.shape}")

        # 1. SNV - usuwa offset/skalę bazową każdego widma (efekty rozproszenia)
        X = snv(X)
        if verbose:
            print(f"  Po SNV: {X.shape}")

        # 2. Skalowanie MinMax [0,1] per pasmo - UCZY scaler na danych treningowych
        X, self.scaler = scale_minmax(X)
        if verbose:
            print(f"  Po skalowaniu [0,1]: {X.shape}")

        # 3. Filtr Savitzky-Golay - wygładzenie szumu detektora
        X = apply_savgol(X, self.savgol_window, self.savgol_polyorder)
        if verbose:
            print(f"  Po filtrze Savitzky-Golay (okno={self.savgol_window}, "
                  f"stopien={self.savgol_polyorder}): {X.shape}")

        # 4. Pochodna 1. rzędu - eksponuje zbocza pasm, usuwa tło (-2 pasma)
        X = numerical_derivative(X)
        if verbose:
            print(f"  Po rozniczkowaniu: {X.shape}")

        # 5. PCA - redukcja wymiarowości; UCZY model PCA i zapamiętuje go
        X, self.pca_model, self.n_components, self.explained_variance = \
            apply_pca(X, self.pca_variance, max_components=self.pca_max_components)
        if verbose:
            total_var = sum(self.explained_variance) * 100
            print(f"  Po PCA: {X.shape} ({self.n_components} komponentow, "
                  f"{total_var:.2f}% wariancji)")

        # Oznacz pipeline jako nauczony -> transform() jest teraz dozwolony
        self.is_fitted = True
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transformuje nowe dane używając dopasowanego pipeline'u.

        Wykonuje DOKŁADNIE te same kroki co fit_transform, ale używa
        parametrów nauczonych wcześniej (scaler, pca_model) - dane testowe
        nie wpływają na te parametry (brak data leakage).
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline nie zostal dopasowany. Uzyj fit_transform().")

        if self.use_absorbance:
            X = reflectance_to_absorbance(X)
        X = snv(X)                                   # SNV jest bezstanowy (per wiersz)
        X, _ = scale_minmax(X, self.scaler)          # użyj scalera z treningu
        X = apply_savgol(X, self.savgol_window, self.savgol_polyorder)
        X = numerical_derivative(X)
        X, _, _, _ = apply_pca(X, pca_model=self.pca_model)  # użyj PCA z treningu
        return X


class SelectKBestPipeline:
    """
    Pipeline z SelectKBest zamiast PCA.
    Wybiera k pasm o najwyzszej korelacji z etykietami (f_regression lub mutual_info).
    Kroki: SNV -> MinMax -> SavGol -> Deriv -> SelectKBest(k).

    Różnica vs PCA: tu zachowujemy ORYGINALNE pasma (interpretowalne -
    wiadomo które długości fal), zamiast abstrakcyjnych składowych głównych.
    Eksperymentalna alternatywa - w pracy dała gorsze wyniki niż PCA.
    """

    def __init__(self, k: int = 20, score_func: str = 'f_regression',
                 savgol_window: int = 17, savgol_polyorder: int = 2):
        self.k = k                       # ile pasm zachować
        self.score_func = score_func     # miara istotności: f_regression / mutual_info
        self.savgol_window = savgol_window
        self.savgol_polyorder = savgol_polyorder

        self.scaler = None
        self.selector = None             # nauczony SelectKBest (które pasma)
        self.is_fitted = False

    def fit_transform(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> np.ndarray:
        """Dopasowuje pipeline z selekcja cech i transformuje dane treningowe.

        Uwaga: SelectKBest potrzebuje etykiet y (wybiera pasma najlepiej
        skorelowane ze stężeniem) - dlatego sygnatura ma dodatkowy argument y.
        """
        if verbose:
            print(f"  Wejscie: {X.shape}")

        X = snv(X)
        if verbose:
            print(f"  Po SNV: {X.shape}")

        X, self.scaler = scale_minmax(X)
        if verbose:
            print(f"  Po skalowaniu [0,1]: {X.shape}")

        X = apply_savgol(X, self.savgol_window, self.savgol_polyorder)
        if verbose:
            print(f"  Po Savitzky-Golay: {X.shape}")

        X = numerical_derivative(X)
        if verbose:
            print(f"  Po rozniczkowaniu: {X.shape}")

        # Wybór funkcji oceny istotności pasm
        func = f_regression if self.score_func == 'f_regression' else mutual_info_regression
        # Nie można wybrać więcej pasm niż jest dostępnych
        k = min(self.k, X.shape[1])
        self.selector = SelectKBest(score_func=func, k=k)
        X = self.selector.fit_transform(X, y)
        if verbose:
            print(f"  Po SelectKBest (k={k}, {self.score_func}): {X.shape}")
            # Wypisz, które konkretnie pasma (indeksy) zostały wybrane
            mask = self.selector.get_support()
            selected_idx = np.where(mask)[0]
            print(f"  Wybrane indeksy cech: {selected_idx}")

        self.is_fitted = True
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transformuje nowe dane uzywajac dopasowanego pipeline'u."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline nie zostal dopasowany. Uzyj fit_transform().")
        X = snv(X)
        X, _ = scale_minmax(X, self.scaler)
        X = apply_savgol(X, self.savgol_window, self.savgol_polyorder)
        X = numerical_derivative(X)
        X = self.selector.transform(X)  # zachowaj te same pasma co na treningu
        return X


class SNVOnlyPipeline:
    """
    Minimalny pipeline: tylko SNV (+ opcjonalnie MinMax).
    Do eksperymentu z waskim zakresem spektralnym (np. 900-970nm)
    gdzie PCA/SavGol/deriwatyw moga nie miec sensu przy malej liczbie pasm.

    Przy bardzo wąskim oknie (kilkanaście pasm) różniczkowanie i PCA
    mogłyby usunąć cały sygnał - stąd uproszczony wariant.
    """

    def __init__(self, use_minmax: bool = True):
        self.use_minmax = use_minmax
        self.scaler = None
        self.is_fitted = False

    def fit_transform(self, X: np.ndarray, verbose: bool = True) -> np.ndarray:
        if verbose:
            print(f"  Wejscie: {X.shape}")
        X = snv(X)
        if verbose:
            print(f"  Po SNV: {X.shape}")
        if self.use_minmax:
            X, self.scaler = scale_minmax(X)
            if verbose:
                print(f"  Po skalowaniu [0,1]: {X.shape}")
        self.is_fitted = True
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Pipeline nie zostal dopasowany.")
        X = snv(X)
        if self.use_minmax:
            X, _ = scale_minmax(X, self.scaler)
        return X
