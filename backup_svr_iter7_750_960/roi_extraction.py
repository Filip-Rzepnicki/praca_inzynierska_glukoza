"""
Moduł do wyboru ROI (Region of Interest) i ekstrakcji pikseli.
Każdy piksel z ROI traktowany jest jako osobna próbka ucząca (augmentacja danych).
"""

import numpy as np


def select_roi_center(cube: np.ndarray, roi_height: int = 200, roi_width: int = 400) -> np.ndarray:
    """
    Wybiera centralny ROI z kostki hiperspektralnej.

    Args:
        cube: np.ndarray (lines, samples, bands)
        roi_height: wysokość ROI w pikselach
        roi_width: szerokość ROI w pikselach

    Returns:
        np.ndarray (roi_height, roi_width, bands)
    """
    h, w, b = cube.shape

    # Oblicz środek obrazu
    center_y = h // 2
    center_x = w // 2

    # Oblicz granice ROI
    y_start = max(0, center_y - roi_height // 2)
    y_end = min(h, y_start + roi_height)
    x_start = max(0, center_x - roi_width // 2)
    x_end = min(w, x_start + roi_width)

    return cube[y_start:y_end, x_start:x_end, :]


def extract_pixels(roi: np.ndarray) -> np.ndarray:
    """
    Przekształca ROI 2D w zbiór pikseli 1D (augmentacja danych).
    Każdy piksel to wektor spektralny.

    Args:
        roi: np.ndarray (height, width, bands)

    Returns:
        np.ndarray (n_pixels, bands) gdzie n_pixels = height * width
    """
    h, w, b = roi.shape
    return roi.reshape(h * w, b)


def filter_pixels(pixels: np.ndarray, min_reflectance: float = 0.01,
                  max_reflectance: float = 1.5) -> np.ndarray:
    """
    Filtruje piksele o nieprawidłowych wartościach reflektancji.
    Usuwa piksele z wartościami bliskimi zera (cienie) lub zbyt wysokimi (nasycenie).

    Args:
        pixels: np.ndarray (n_pixels, bands)
        min_reflectance: minimalna średnia reflektancja piksela
        max_reflectance: maksymalna średnia reflektancja piksela

    Returns:
        np.ndarray przefiltrowanych pikseli
    """
    mean_refl = pixels.mean(axis=1)
    mask = (mean_refl >= min_reflectance) & (mean_refl <= max_reflectance)
    return pixels[mask]


def extract_subroi_means(roi: np.ndarray, n_subrois: int = 50,
                         patch_h: int = 40, patch_w: int = 80,
                         random_state: int = 42) -> np.ndarray:
    """
    Augmentacja danych: losuje sub-ROI z glownego ROI i oblicza srednie widmo
    kazdego sub-ROI. Daje n_subrois probek per stezenie zamiast tysiecy pikseli.

    Args:
        roi: np.ndarray (height, width, bands) - wybrany ROI
        n_subrois: liczba losowych sub-ROI do wyekstrahowania
        patch_h: wysokosc patcha sub-ROI
        patch_w: szerokosc patcha sub-ROI
        random_state: ziarno generatora losowego

    Returns:
        np.ndarray (n_subrois, bands) - srednie widma sub-ROI
    """
    h, w, b = roi.shape
    rng = np.random.RandomState(random_state)

    means = []
    for _ in range(n_subrois):
        y0 = rng.randint(0, h - patch_h + 1)
        x0 = rng.randint(0, w - patch_w + 1)
        patch = roi[y0:y0+patch_h, x0:x0+patch_w, :]
        patch_pixels = patch.reshape(-1, b)
        # Filtruj piksele z nierealistyczna reflektancja
        mean_refl = patch_pixels.mean(axis=1)
        valid = (mean_refl >= 0.01) & (mean_refl <= 1.5)
        if valid.sum() > 0:
            means.append(patch_pixels[valid].mean(axis=0))
        else:
            means.append(patch_pixels.mean(axis=0))

    return np.array(means)


def build_dataset(reflectances: list, concentrations: list,
                  roi_height: int = 200, roi_width: int = 400,
                  subsample: int = None, verbose: bool = True) -> tuple:
    """
    Buduje dataset uczący z listy kostek reflektancji.

    Args:
        reflectances: lista np.ndarray (lines, samples, bands)
        concentrations: lista stężeń [%]
        roi_height: wysokość ROI
        roi_width: szerokość ROI
        subsample: jeśli podane, losowo próbkuje N pikseli z każdej próbki
        verbose: wypisuj informacje o postępie

    Returns:
        X: np.ndarray (n_total_pixels, bands) - cechy spektralne
        y: np.ndarray (n_total_pixels,) - stężenia glukozy [%]
    """
    all_pixels = []
    all_labels = []

    for refl, conc in zip(reflectances, concentrations):
        # Wybierz ROI
        roi = select_roi_center(refl, roi_height, roi_width)
        # Wyodrębnij piksele
        pixels = extract_pixels(roi)
        # Filtruj nieprawidłowe piksele
        pixels = filter_pixels(pixels)

        if subsample is not None and pixels.shape[0] > subsample:
            indices = np.random.choice(pixels.shape[0], subsample, replace=False)
            pixels = pixels[indices]

        all_pixels.append(pixels)
        all_labels.append(np.full(pixels.shape[0], conc, dtype=np.float32))

        if verbose:
            print(f"  Stezenie {conc:5.1f}%: {pixels.shape[0]} pikseli, "
                  f"srednia reflektancja: {pixels.mean():.4f}")

    X = np.vstack(all_pixels)
    y = np.concatenate(all_labels)

    if verbose:
        print(f"\n  Laczny dataset: {X.shape[0]} probek, {X.shape[1]} cech (pasm)")

    return X, y
