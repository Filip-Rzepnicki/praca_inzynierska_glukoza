"""
Moduł do wyboru ROI (Region of Interest) i ekstrakcji pikseli.
Każdy piksel z ROI traktowany jest jako osobna próbka ucząca (augmentacja danych).

================================ OPIS MODUŁU ================================
Po kalibracji radiometrycznej mamy kostkę reflektancji o wymiarach
(650, 1024, 448) - czyli ~665 tys. pikseli, każdy z widmem 448-pasmowym.
Nie wszystkie piksele są użyteczne (krawędzie kuwety, cienie, refleksy),
a ich liczba jest zbyt duża dla modeli typu SVR.

Ten moduł:
  1) wycina centralny ROI - najlepiej oświetlony, jednorodny fragment cieczy,
  2) augmentuje dane metodą "sub-ROI": losuje wiele małych okien i uśrednia
     każde do jednego widma, redukując szum i kontrolując liczbę próbek.
============================================================================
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

    Środek obrazu jest najlepiej oświetlony przez liniowe źródło światła
    i wolny od winietowania / aberracji na krawędziach pola widzenia.
    Ciecz w kuwecie jest jednorodna, więc każdy piksel centralnego ROI
    niesie podobną (powtarzalną) informację spektralną.
    """
    h, w, b = cube.shape

    # Współrzędne geometrycznego środka obrazu
    center_y = h // 2
    center_x = w // 2

    # Granice prostokąta ROI wyśrodkowanego względem środka obrazu.
    # max(0, ...) i min(h/w, ...) zabezpieczają przed wyjściem poza obraz,
    # gdyby żądany ROI był większy niż dostępny wycinek.
    y_start = max(0, center_y - roi_height // 2)
    y_end = min(h, y_start + roi_height)
    x_start = max(0, center_x - roi_width // 2)
    x_end = min(w, x_start + roi_width)

    # Wytnij prostokąt ze WSZYSTKICH pasm (':' na ostatniej osi)
    return cube[y_start:y_end, x_start:x_end, :]


def extract_pixels(roi: np.ndarray) -> np.ndarray:
    """
    Przekształca ROI 2D w zbiór pikseli 1D (augmentacja danych).
    Każdy piksel to wektor spektralny.

    Args:
        roi: np.ndarray (height, width, bands)

    Returns:
        np.ndarray (n_pixels, bands) gdzie n_pixels = height * width

    "Spłaszczenie" przestrzenne: tracimy informację o pozycji (x,y) piksela,
    ale zachowujemy jego pełne widmo. Każdy wiersz wyniku = jeden piksel.
    """
    h, w, b = roi.shape
    # reshape łączy osie przestrzenne (h, w) w jedną oś próbek (h*w)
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

    Piksel o średniej reflektancji ~0 to najczęściej cień lub martwy piksel,
    a >1.5 to odbicie lustrzane / nasycenie detektora - oba zaburzają model.
    """
    # Średnia reflektancja każdego piksela po wszystkich pasmach
    mean_refl = pixels.mean(axis=1)
    # Maska logiczna: True dla pikseli w sensownym zakresie jasności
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

    --- Idea metody sub-ROI ---
    Zamiast traktować każdy z ~80 000 pikseli ROI jako osobną próbkę
    (zbyt wiele, silnie skorelowane), losujemy n_subrois małych okien
    (patchy) i uśredniamy każde do JEDNEGO widma. Zalety:
      * uśrednianie redukuje szum detektora w obrębie patcha,
      * kontrolujemy dokładną liczbę próbek (n_subrois) per stężenie,
      * losowe pozycje dają różnorodność (lekka augmentacja).
    """
    h, w, b = roi.shape
    # Własny generator z ustalonym ziarnem -> wyniki są REPRODUKOWALNE.
    # W main.py ziarno = 42 + int(conc), więc każde stężenie losuje inne
    # patche (różnorodność), ale przy ponownym uruchomieniu te same.
    rng = np.random.RandomState(random_state)

    means = []
    for _ in range(n_subrois):
        # Losowy lewy-górny róg patcha. Górne ograniczenie "- patch + 1"
        # gwarantuje, że cały patch zmieści się w ROI (nie wyjdzie poza brzeg).
        y0 = rng.randint(0, h - patch_h + 1)
        x0 = rng.randint(0, w - patch_w + 1)

        # Wytnij okno (patch) i spłaszcz do listy pikseli (patch_h*patch_w, bands)
        patch = roi[y0:y0+patch_h, x0:x0+patch_w, :]
        patch_pixels = patch.reshape(-1, b)

        # Odrzuć z patcha piksele o nierealistycznej reflektancji
        # (cienie blisko 0, nasycenie/refleksy powyżej 1.5)
        mean_refl = patch_pixels.mean(axis=1)
        valid = (mean_refl >= 0.01) & (mean_refl <= 1.5)
        if valid.sum() > 0:
            # Średnie widmo z WAŻNYCH pikseli patcha -> jedna próbka wynikowa
            means.append(patch_pixels[valid].mean(axis=0))
        else:
            # Awaryjnie: gdyby cały patch był "nieważny", użyj wszystkich pikseli
            # (lepsze niż pominięcie i rozjechanie liczby n_subrois)
            means.append(patch_pixels.mean(axis=0))

    # Lista wektorów -> macierz (n_subrois, bands)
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

    UWAGA: to STARSZA wersja budowania datasetu (każdy piksel = próbka).
    Główny pipeline w main.py używa zamiast tego extract_subroi_means().
    Funkcja zachowana do porównań / eksperymentów.
    """
    all_pixels = []
    all_labels = []

    # Dla każdej próbki (jednego stężenia): ROI -> piksele -> filtr -> (opcjonalnie) podpróbkowanie
    for refl, conc in zip(reflectances, concentrations):
        # Wybierz centralny ROI
        roi = select_roi_center(refl, roi_height, roi_width)
        # Spłaszcz ROI do listy pikseli
        pixels = extract_pixels(roi)
        # Usuń piksele o nieprawidłowej reflektancji
        pixels = filter_pixels(pixels)

        # Opcjonalne losowe podpróbkowanie (gdy pikseli jest za dużo)
        if subsample is not None and pixels.shape[0] > subsample:
            indices = np.random.choice(pixels.shape[0], subsample, replace=False)
            pixels = pixels[indices]

        all_pixels.append(pixels)
        # Każdemu pikselowi przypisz etykietę = stężenie tej próbki
        all_labels.append(np.full(pixels.shape[0], conc, dtype=np.float32))

        if verbose:
            print(f"  Stezenie {conc:5.1f}%: {pixels.shape[0]} pikseli, "
                  f"srednia reflektancja: {pixels.mean():.4f}")

    # Sklej piksele i etykiety ze wszystkich próbek w dwie wspólne macierze
    X = np.vstack(all_pixels)
    y = np.concatenate(all_labels)

    if verbose:
        print(f"\n  Laczny dataset: {X.shape[0]} probek, {X.shape[1]} cech (pasm)")

    return X, y
