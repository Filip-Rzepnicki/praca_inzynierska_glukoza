"""
Moduł do ładowania danych hiperspektralnych z kamery Specim FX10.
Format: ENVI RAW (.raw + .hdr), BIL interleave, uint16.
Kalibracja radiometryczna: R = (I_raw - I_dark) / (I_white - I_dark)

================================ OPIS MODUŁU ================================
Ten moduł odpowiada za PIERWSZY etap pipeline'u - wczytanie surowych danych
z dysku do pamięci i zamianę ich z surowych zliczeń detektora na fizyczną
wielkość, jaką jest reflektancja (współczynnik odbicia światła).

Kamera hiperspektralna NIE zapisuje od razu reflektancji - zapisuje surową
liczbę fotonów zarejestrowanych przez detektor (tzw. "digital number", DN).
Aby uzyskać reflektancję niezależną od jasności oświetlacza i szumu detektora,
trzeba wykonać kalibrację radiometryczną z użyciem dwóch referencji:
  - WHITEREF (biała) - panel o znanej, wysokiej reflektancji (~100%)
  - DARKREF (ciemna) - pomiar przy zasłoniętym obiektywie (sam szum/offset)
============================================================================
"""

import numpy as np
import os
import re
from pathlib import Path


def parse_hdr(hdr_path: str) -> dict:
    """Parsuje plik nagłówkowy ENVI .hdr i zwraca słownik parametrów.

    Plik .hdr to zwykły plik TEKSTOWY opisujący strukturę binarnego .raw.
    Bez niego nie wiadomo, jak zinterpretować ciąg bajtów w pliku .raw
    (ile jest pasm, linii, próbek, jaki typ danych).

    Przykładowa zawartość pliku .hdr:
        ENVI
        samples = 1024
        lines = 650
        bands = 448
        data type = 12
        interleave = bil
        Wavelength = {400.21, 401.45, ..., 998.76}
    """
    metadata = {}
    # Wczytaj całą zawartość pliku tekstowego do jednego stringa
    with open(hdr_path, 'r') as f:
        content = f.read()

    # --- Krok 1: parsowanie wartości WIELOLINIOWYCH w nawiasach klamrowych ---
    # Wzorzec regex: "klucz = { ... }" gdzie zawartość klamr może być
    # rozbita na wiele linii (flaga re.DOTALL pozwala '.' dopasować '\n').
    # Dotyczy głównie pola "Wavelength = {400.21, 401.45, ...}".
    pattern = r'(\w[\w\s]*?)\s*=\s*\{([^}]*)\}'
    for match in re.finditer(pattern, content, re.DOTALL):
        key = match.group(1).strip()    # nazwa pola, np. "Wavelength"
        value = match.group(2).strip()  # zawartość klamr, np. "400.21, 401.45, ..."
        if ',' in value:
            # Wiele wartości oddzielonych przecinkami -> spróbuj zamienić na listę float
            try:
                metadata[key] = [float(v.strip()) for v in value.split(',') if v.strip()]
            except ValueError:
                # Jeśli nie są to liczby (np. lista nazw pasm), zostaw jako tekst
                metadata[key] = value
        else:
            metadata[key] = value

    # --- Krok 2: parsowanie wartości JEDNOLINIOWYCH "klucz = wartość" ---
    # Pomijamy linie z klamrą '{', bo te obsłużył już krok 1.
    for line in content.split('\n'):
        if '=' in line and '{' not in line:
            parts = line.split('=', 1)       # podział tylko na pierwszym '='
            key = parts[0].strip()
            value = parts[1].strip()
            # Nie nadpisuj kluczy już sparsowanych w kroku 1
            if key and key not in metadata:
                try:
                    # Heurystyka typu: kropka -> float, inaczej -> int
                    if '.' in value:
                        metadata[key] = float(value)
                    else:
                        metadata[key] = int(value)
                except ValueError:
                    # Nie liczba (np. "bil", "ENVI") -> zostaw jako tekst
                    metadata[key] = value

    return metadata


def load_raw_cube(raw_path: str, hdr_path: str) -> np.ndarray:
    """
    Ładuje kostkę hiperspektralną z pliku ENVI RAW.

    Returns:
        np.ndarray o kształcie (lines, samples, bands) - [Y, X, λ]

    Plik .raw to czysty ciąg bajtów bez nagłówka - dopiero parametry
    z .hdr mówią, jak go pociąć na wymiary (linie x pasma x próbki).
    """
    # Odczytaj wymiary kostki z nagłówka
    meta = parse_hdr(hdr_path)
    samples = int(meta['samples'])  # szerokość obrazu (oś X) - liczba pikseli w linii
    bands = int(meta['bands'])      # liczba pasm spektralnych (oś λ)
    lines = int(meta['lines'])      # wysokość obrazu (oś Y) - liczba wierszy skanu

    # data type 12 w standardzie ENVI = unsigned 16-bit integer (uint16)
    dtype = np.uint16

    # Wczytaj CAŁY plik binarny jako jednowymiarowy ciąg liczb uint16
    data = np.fromfile(raw_path, dtype=dtype)

    # Walidacja: liczba wczytanych liczb musi dokładnie pasować do wymiarów z .hdr.
    # Jeśli się nie zgadza, plik jest uszkodzony lub .hdr nie pasuje do .raw.
    expected_size = samples * bands * lines
    if data.size != expected_size:
        raise ValueError(
            f"Rozmiar pliku ({data.size}) nie zgadza sie z oczekiwanym ({expected_size}): "
            f"{lines}x{samples}x{bands}"
        )

    # --- Interpretacja układu BIL (Band Interleaved by Line) ---
    # W formacie BIL dane na dysku ułożone są tak, że dla każdej LINII
    # zapisane są kolejno wszystkie pasma. Stąd naturalny kształt to:
    #   (lines, bands, samples)
    data = data.reshape((lines, bands, samples))

    # Zamiana osi na intuicyjny układ [Y, X, λ] = (linie, próbki, pasma).
    # Dzięki temu cube[y, x, :] to całe widmo jednego piksela.
    #   oś 0: lines   (Y - wiersz obrazu)
    #   oś 1: samples (X - kolumna obrazu)
    #   oś 2: bands   (λ - długość fali)
    data = np.transpose(data, (0, 2, 1))

    return data


def load_sample(sample_dir: str) -> dict:
    """
    Ładuje kompletną próbkę: surowe dane + white ref + dark ref.

    Args:
        sample_dir: ścieżka do folderu próbki (np. p0_2026-04-01_10-54-36)

    Returns:
        dict z kluczami: 'raw', 'white', 'dark', 'wavelengths', 'metadata'

    Każda próbka (jedno stężenie glukozy) ma własny folder, a w nim
    podkatalog 'capture' z trzema parami plików .raw/.hdr:
    pomiar właściwy, referencja biała (WHITEREF) i ciemna (DARKREF).
    """
    capture_dir = os.path.join(sample_dir, 'capture')

    # --- Rozpoznanie trzech typów plików po prefiksie nazwy ---
    # Pomiar właściwy NIE zaczyna się od WHITEREF/DARKREF.
    files = os.listdir(capture_dir)
    raw_files = [f for f in files if f.endswith('.raw') and not f.startswith(('WHITEREF', 'DARKREF'))]
    white_files = [f for f in files if f.startswith('WHITEREF') and f.endswith('.raw')]
    dark_files = [f for f in files if f.startswith('DARKREF') and f.endswith('.raw')]

    # Bez kompletu (pomiar + 2 referencje) kalibracja jest niemożliwa
    if not raw_files or not white_files or not dark_files:
        raise FileNotFoundError(f"Brak wymaganych plikow w {capture_dir}")

    # Nazwy bazowe (bez rozszerzenia) - do złożenia ścieżek .raw i .hdr
    raw_name = raw_files[0].replace('.raw', '')
    white_name = white_files[0].replace('.raw', '')
    dark_name = dark_files[0].replace('.raw', '')

    # --- Wczytanie trzech kostek do pamięci ---
    raw_cube = load_raw_cube(
        os.path.join(capture_dir, f"{raw_name}.raw"),
        os.path.join(capture_dir, f"{raw_name}.hdr")
    )
    white_cube = load_raw_cube(
        os.path.join(capture_dir, f"{white_name}.raw"),
        os.path.join(capture_dir, f"{white_name}.hdr")
    )
    dark_cube = load_raw_cube(
        os.path.join(capture_dir, f"{dark_name}.raw"),
        os.path.join(capture_dir, f"{dark_name}.hdr")
    )

    # Metadane (w tym wektor długości fal) bierzemy z głównego pliku pomiarowego
    metadata = parse_hdr(os.path.join(capture_dir, f"{raw_name}.hdr"))
    # Wavelength = lista 448 długości fal [nm] odpowiadających kolejnym pasmom
    wavelengths = np.array(metadata.get('Wavelength', []))

    return {
        'raw': raw_cube,        # (lines, samples, bands) - pomiar właściwy
        'white': white_cube,    # referencja biała (zwykle mniej linii)
        'dark': dark_cube,      # referencja ciemna (zwykle mniej linii)
        'wavelengths': wavelengths,
        'metadata': metadata
    }


def radiometric_calibration(raw: np.ndarray, white: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """
    Kalibracja radiometryczna: R = (I_raw - I_dark) / (I_white - I_dark)

    White i dark reference mają mniej linii - uśredniamy je wzdłuż osi Y.

    Returns:
        np.ndarray reflektancji o kształcie (lines, samples, bands), float32

    --- Sens fizyczny wzoru ---
    I_raw   : surowe zliczenia detektora dla próbki (zależą od jasności lampy)
    I_dark  : tło/szum detektora (prąd ciemny + offset elektroniczny)
    I_white : odpowiedź na panel o ~100% odbiciu (maksymalny sygnał)

    Odjęcie I_dark usuwa stały offset detektora.
    Podzielenie przez (I_white - I_dark) normalizuje sygnał względem
    maksymalnej możliwej odpowiedzi -> wynik to ułamek [0..1] (reflektancja),
    niezależny od bezwzględnej jasności oświetlacza.
    """
    # --- Uśrednienie referencji wzdłuż osi linii (Y) ---
    # White i dark to skany jednorodnego obiektu (panel / zasłonięta soczewka),
    # więc każda linia niesie tę samą informację + szum. Uśredniamy po Y,
    # aby zredukować szum i uzyskać jeden "profil" na (kolumna x pasmo).
    # keepdims=True zachowuje wymiar (1, samples, bands) -> umożliwia broadcasting.
    white_mean = white.astype(np.float32).mean(axis=0, keepdims=True)  # (1, samples, bands)
    dark_mean = dark.astype(np.float32).mean(axis=0, keepdims=True)    # (1, samples, bands)

    # Konwersja pomiaru na float32 (uint16 nie nadaje się do dzielenia)
    raw_f = raw.astype(np.float32)

    # Mianownik = dynamiczny zakres detektora (max - min) dla każdego (kolumna, pasmo)
    denominator = white_mean - dark_mean
    # Zabezpieczenie przed dzieleniem przez zero (martwe piksele / brak sygnału)
    denominator = np.where(np.abs(denominator) < 1e-6, 1e-6, denominator)

    # Właściwy wzór kalibracji. Broadcasting NumPy automatycznie rozszerza
    # referencje (1, samples, bands) na pełny kształt (lines, samples, bands).
    reflectance = (raw_f - dark_mean) / denominator

    # Przycięcie do fizycznie sensownego zakresu. Teoretycznie R ∈ [0,1],
    # ale szum i odbicia lustrzane mogą dać przekroczenia - clip do [0, 2]
    # odrzuca skrajne artefakty bez utraty użytecznego sygnału.
    reflectance = np.clip(reflectance, 0.0, 2.0)

    return reflectance


def find_sample_dirs(data_root: str) -> list:
    """
    Znajduje wszystkie katalogi próbek w katalogu danych.

    Returns:
        Lista tupli (concentration_percent, sample_dir_path) posortowana wg stężenia.

    Stężenie glukozy jest zakodowane w nazwie folderu wzorcem "p<N>_",
    np. folder "p14_2026-04-01_..." oznacza próbkę 14% glukozy.
    """
    samples = []
    for entry in os.listdir(data_root):
        full_path = os.path.join(data_root, entry)
        # Interesują nas tylko podkatalogi (pomijamy luźne pliki)
        if not os.path.isdir(full_path):
            continue
        # Dopasuj wzorzec "p<liczba>_" na początku nazwy folderu
        match = re.match(r'^p(\d+)_', entry)
        if match:
            # Wyciągnięta liczba = stężenie procentowe glukozy
            concentration = int(match.group(1))
            samples.append((concentration, full_path))

    # Sortowanie rosnąco po stężeniu - ułatwia późniejsze tworzenie par mixup
    samples.sort(key=lambda x: x[0])
    return samples


def load_all_samples(data_root: str, verbose: bool = True) -> dict:
    """
    Ładuje wszystkie próbki i wykonuje kalibrację radiometryczną.

    Returns:
        dict z kluczami:
            'reflectances': lista np.ndarray (lines, samples, bands) dla każdej próbki
            'concentrations': lista stężeń [%]
            'wavelengths': np.ndarray długości fal [nm]

    UWAGA: ta funkcja trzyma WSZYSTKIE skalibrowane kostki w pamięci naraz
    (~1.2 GB każda po float32). Główny pipeline w main.py NIE używa tej
    funkcji - zamiast tego przetwarza próbki pojedynczo (oszczędność RAM).
    Funkcja jest pomocnicza / do eksperymentów na małej liczbie próbek.
    """
    sample_dirs = find_sample_dirs(data_root)

    if not sample_dirs:
        raise FileNotFoundError(f"Nie znaleziono probek w {data_root}")

    reflectances = []
    concentrations = []
    wavelengths = None  # wczytamy raz z pierwszej próbki (dla wszystkich identyczne)

    for conc, sample_dir in sample_dirs:
        if verbose:
            print(f"  Ladowanie probki {conc}% z {os.path.basename(sample_dir)}...")

        sample_data = load_sample(sample_dir)

        # Wektor długości fal jest taki sam dla każdej próbki - zapisz tylko raz
        if wavelengths is None:
            wavelengths = sample_data['wavelengths']

        # Surowe DN -> reflektancja fizyczna
        refl = radiometric_calibration(
            sample_data['raw'],
            sample_data['white'],
            sample_data['dark']
        )

        reflectances.append(refl)
        concentrations.append(conc)

        if verbose:
            print(f"    Ksztalt: {refl.shape}, "
                  f"Zakres reflektancji: [{refl.min():.4f}, {refl.max():.4f}]")

    return {
        'reflectances': reflectances,
        'concentrations': concentrations,
        'wavelengths': wavelengths
    }
