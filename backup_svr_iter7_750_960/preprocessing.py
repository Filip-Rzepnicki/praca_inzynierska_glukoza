"""
Moduł preprocessingu danych hiperspektralnych.
Zgodnie z metodyką artykułu (Wawerski et al., Sensors 2024):
1. Normalizacja L2 (Euklidesowa)
2. Skalowanie liniowe do zakresu [0, 1]
3. Filtr Savitzky-Golay (okno=17, stopień=2)
4. Różniczkowanie numeryczne pierwszego rzędu (metoda różnic centralnych)
5. PCA - redukcja wymiarowości (>95% wariancji)
"""

import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA


def normalize_l2(X: np.ndarray) -> np.ndarray:
    """
    Normalizacja L2 (Euklidesowa) każdego wiersza (piksela).
    Każdy wektor spektralny jest dzielony przez swoją normę L2.

    Args:
        X: np.ndarray (n_samples, n_bands)

    Returns:
        np.ndarray znormalizowane dane
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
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
    """
    means = X.mean(axis=1, keepdims=True)
    stds = X.std(axis=1, keepdims=True)
    stds = np.where(stds < 1e-10, 1e-10, stds)
    return (X - means) / stds


def scale_minmax(X: np.ndarray, scaler: MinMaxScaler = None) -> tuple:
    """
    Skalowanie liniowe do zakresu [0, 1] per cecha (pasmo).

    Args:
        X: np.ndarray (n_samples, n_bands)
        scaler: opcjonalnie istniejący scaler (do transformacji zbioru testowego)

    Returns:
        tuple (X_scaled, scaler)
    """
    if scaler is None:
        scaler = MinMaxScaler(feature_range=(0, 1))
        X_scaled = scaler.fit_transform(X)
    else:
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
    """
    # Metoda różnic centralnych: f'(x) ≈ (f(x+h) - f(x-h)) / (2h)
    # h = 1 (indeks pasma)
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
    """
    if pca_model is None:
        # Dopasuj PCA z pełną liczbą komponentów
        pca_full = PCA()
        pca_full.fit(X)

        # Znajdź liczbę komponentów dla progu wariancji
        cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
        n_components = np.argmax(cumulative_variance >= variance_threshold) + 1

        # Zastosuj twardy limit
        if max_components is not None and n_components > max_components:
            n_components = max_components

        # Dopasuj PCA z wybraną liczbą komponentów
        pca_model = PCA(n_components=n_components)
        X_pca = pca_model.fit_transform(X)

        return X_pca, pca_model, n_components, pca_model.explained_variance_ratio_
    else:
        X_pca = pca_model.transform(X)
        return X_pca, pca_model, pca_model.n_components_, pca_model.explained_variance_ratio_


class PreprocessingPipeline:
    """
    Klasa łącząca cały pipeline preprocessingu.
    Przechowuje stan (scalery, PCA) do zastosowania na zbiorze testowym.
    """

    def __init__(self, savgol_window: int = 17, savgol_polyorder: int = 2,
                 pca_variance: float = 0.95, pca_max_components: int = None):
        self.savgol_window = savgol_window
        self.savgol_polyorder = savgol_polyorder
        self.pca_variance = pca_variance
        self.pca_max_components = pca_max_components

        self.scaler = None
        self.pca_model = None
        self.n_components = None
        self.explained_variance = None
        self.is_fitted = False

    def fit_transform(self, X: np.ndarray, verbose: bool = True) -> np.ndarray:
        """Dopasowuje pipeline i transformuje dane treningowe."""
        if verbose:
            print(f"  Wejscie: {X.shape}")

        # 1. SNV (Standard Normal Variate) - usuwa offset bazowy
        X = snv(X)
        if verbose:
            print(f"  Po SNV: {X.shape}")

        # 2. Skalowanie MinMax [0, 1]
        X, self.scaler = scale_minmax(X)
        if verbose:
            print(f"  Po skalowaniu [0,1]: {X.shape}")

        # 3. Filtr Savitzky-Golay
        X = apply_savgol(X, self.savgol_window, self.savgol_polyorder)
        if verbose:
            print(f"  Po filtrze Savitzky-Golay (okno={self.savgol_window}, "
                  f"stopien={self.savgol_polyorder}): {X.shape}")

        # 4. Różniczkowanie numeryczne
        X = numerical_derivative(X)
        if verbose:
            print(f"  Po rozniczkowaniu: {X.shape}")

        # 5. PCA
        X, self.pca_model, self.n_components, self.explained_variance = \
            apply_pca(X, self.pca_variance, max_components=self.pca_max_components)
        if verbose:
            total_var = sum(self.explained_variance) * 100
            print(f"  Po PCA: {X.shape} ({self.n_components} komponentow, "
                  f"{total_var:.2f}% wariancji)")

        self.is_fitted = True
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transformuje nowe dane używając dopasowanego pipeline'u."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline nie zostal dopasowany. Uzyj fit_transform().")

        X = snv(X)
        X, _ = scale_minmax(X, self.scaler)
        X = apply_savgol(X, self.savgol_window, self.savgol_polyorder)
        X = numerical_derivative(X)
        X, _, _, _ = apply_pca(X, pca_model=self.pca_model)
        return X
