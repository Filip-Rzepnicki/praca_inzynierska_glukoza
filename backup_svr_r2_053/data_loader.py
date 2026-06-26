"""
Moduł do ładowania danych hiperspektralnych z kamery Specim FX10.
Format: ENVI RAW (.raw + .hdr), BIL interleave, uint16.
Kalibracja radiometryczna: R = (I_raw - I_dark) / (I_white - I_dark)
"""

import numpy as np
import os
import re
from pathlib import Path


def parse_hdr(hdr_path: str) -> dict:
    """Parsuje plik nagłówkowy ENVI .hdr i zwraca słownik parametrów."""
    metadata = {}
    with open(hdr_path, 'r') as f:
        content = f.read()

    # Parsowanie wieloliniowych wartości w nawiasach klamrowych
    pattern = r'(\w[\w\s]*?)\s*=\s*\{([^}]*)\}'
    for match in re.finditer(pattern, content, re.DOTALL):
        key = match.group(1).strip()
        value = match.group(2).strip()
        if ',' in value:
            # Lista wartości numerycznych
            try:
                metadata[key] = [float(v.strip()) for v in value.split(',') if v.strip()]
            except ValueError:
                metadata[key] = value
        else:
            metadata[key] = value

    # Parsowanie jednoliniowych wartości
    for line in content.split('\n'):
        if '=' in line and '{' not in line:
            parts = line.split('=', 1)
            key = parts[0].strip()
            value = parts[1].strip()
            if key and key not in metadata:
                try:
                    if '.' in value:
                        metadata[key] = float(value)
                    else:
                        metadata[key] = int(value)
                except ValueError:
                    metadata[key] = value

    return metadata


def load_raw_cube(raw_path: str, hdr_path: str) -> np.ndarray:
    """
    Ładuje kostkę hiperspektralną z pliku ENVI RAW.

    Returns:
        np.ndarray o kształcie (lines, samples, bands) - [Y, X, λ]
    """
    meta = parse_hdr(hdr_path)
    samples = int(meta['samples'])
    bands = int(meta['bands'])
    lines = int(meta['lines'])

    # data type 12 = unsigned 16-bit integer
    dtype = np.uint16

    data = np.fromfile(raw_path, dtype=dtype)
    expected_size = samples * bands * lines
    if data.size != expected_size:
        raise ValueError(
            f"Rozmiar pliku ({data.size}) nie zgadza sie z oczekiwanym ({expected_size}): "
            f"{lines}x{samples}x{bands}"
        )

    # BIL: Band Interleaved by Line -> (lines, bands, samples)
    data = data.reshape((lines, bands, samples))
    # Transpozycja do (lines, samples, bands) -> [Y, X, λ]
    data = np.transpose(data, (0, 2, 1))

    return data


def load_sample(sample_dir: str) -> dict:
    """
    Ładuje kompletną próbkę: surowe dane + white ref + dark ref.

    Args:
        sample_dir: ścieżka do folderu próbki (np. p0_2026-04-01_10-54-36)

    Returns:
        dict z kluczami: 'raw', 'white', 'dark', 'wavelengths', 'metadata'
    """
    capture_dir = os.path.join(sample_dir, 'capture')

    # Znajdź pliki na podstawie wzorca nazwy
    files = os.listdir(capture_dir)
    raw_files = [f for f in files if f.endswith('.raw') and not f.startswith(('WHITEREF', 'DARKREF'))]
    white_files = [f for f in files if f.startswith('WHITEREF') and f.endswith('.raw')]
    dark_files = [f for f in files if f.startswith('DARKREF') and f.endswith('.raw')]

    if not raw_files or not white_files or not dark_files:
        raise FileNotFoundError(f"Brak wymaganych plikow w {capture_dir}")

    raw_name = raw_files[0].replace('.raw', '')
    white_name = white_files[0].replace('.raw', '')
    dark_name = dark_files[0].replace('.raw', '')

    # Ładowanie kostek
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

    # Metadane z głównego pliku HDR
    metadata = parse_hdr(os.path.join(capture_dir, f"{raw_name}.hdr"))
    wavelengths = np.array(metadata.get('Wavelength', []))

    return {
        'raw': raw_cube,
        'white': white_cube,
        'dark': dark_cube,
        'wavelengths': wavelengths,
        'metadata': metadata
    }


def radiometric_calibration(raw: np.ndarray, white: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """
    Kalibracja radiometryczna: R = (I_raw - I_dark) / (I_white - I_dark)

    White i dark reference mają mniej linii - uśredniamy je wzdłuż osi Y.

    Returns:
        np.ndarray reflektancji o kształcie (lines, samples, bands), float32
    """
    # Uśrednienie referencji wzdłuż osi linii (Y)
    white_mean = white.astype(np.float32).mean(axis=0, keepdims=True)  # (1, samples, bands)
    dark_mean = dark.astype(np.float32).mean(axis=0, keepdims=True)    # (1, samples, bands)

    raw_f = raw.astype(np.float32)

    denominator = white_mean - dark_mean
    # Unikanie dzielenia przez zero
    denominator = np.where(np.abs(denominator) < 1e-6, 1e-6, denominator)

    reflectance = (raw_f - dark_mean) / denominator

    # Ograniczenie wartości do rozsądnego zakresu
    reflectance = np.clip(reflectance, 0.0, 2.0)

    return reflectance


def find_sample_dirs(data_root: str) -> list:
    """
    Znajduje wszystkie katalogi próbek w katalogu danych.

    Returns:
        Lista tupli (concentration_percent, sample_dir_path) posortowana wg stężenia.
    """
    samples = []
    for entry in os.listdir(data_root):
        full_path = os.path.join(data_root, entry)
        if not os.path.isdir(full_path):
            continue
        # Dopasuj wzorzec pN_ gdzie N to stężenie
        match = re.match(r'^p(\d+)_', entry)
        if match:
            concentration = int(match.group(1))
            samples.append((concentration, full_path))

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
    """
    sample_dirs = find_sample_dirs(data_root)

    if not sample_dirs:
        raise FileNotFoundError(f"Nie znaleziono probek w {data_root}")

    reflectances = []
    concentrations = []
    wavelengths = None

    for conc, sample_dir in sample_dirs:
        if verbose:
            print(f"  Ladowanie probki {conc}% z {os.path.basename(sample_dir)}...")

        sample_data = load_sample(sample_dir)

        if wavelengths is None:
            wavelengths = sample_data['wavelengths']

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
