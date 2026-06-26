"""
Pomocniczy skrypt diagnostyczny: liczy DOKLADNIE, ile komponentow PCA
wybiera pipeline w obecnej konfiguracji (750-960 nm, prog 0.99, limit 45),
BEZ trenowania SVR. Uzywa tych samych modulow co main.py.
"""
import os, gc
import numpy as np
from data_loader import find_sample_dirs, load_sample, radiometric_calibration
from roi_extraction import select_roi_center, extract_subroi_means
from preprocessing import snv, scale_minmax, apply_savgol, numerical_derivative
from sklearn.decomposition import PCA

DATA_ROOT = r"C:\Users\troll\Desktop\inżynierka\dane\cukier\cukier"
ROI_H, ROI_W = 200, 400
N_SUBROIS = 500            # liczba komponentow PCA jest praktycznie niezalezna od tego
SUBROI_H, SUBROI_W = 30, 60
WL_MIN, WL_MAX = 750.0, 960.0
SAVGOL_WINDOW, SAVGOL_POLY = 13, 2
PCA_VARIANCE = 0.99
PCA_MAX = 45
TRAIN_CONC = [0, 4, 8, 10, 12, 16, 18, 20]
TEST_CONC = [2, 6, 14]

all_pixels, all_labels = [], []
wavelengths = None

for conc, sample_dir in find_sample_dirs(DATA_ROOT):
    sd = load_sample(sample_dir)
    if wavelengths is None:
        wavelengths = sd['wavelengths']
    refl = radiometric_calibration(sd['raw'], sd['white'], sd['dark'])
    del sd
    roi = select_roi_center(refl, ROI_H, ROI_W)
    del refl; gc.collect()
    means = extract_subroi_means(roi, n_subrois=N_SUBROIS,
                                 patch_h=SUBROI_H, patch_w=SUBROI_W,
                                 random_state=42 + int(conc))
    del roi
    all_pixels.append(means)
    all_labels.append(np.full(means.shape[0], conc, dtype=np.float32))
    print(f"  zaladowano {conc}% -> {means.shape[0]} sub-ROI")

X_raw = np.vstack(all_pixels)
y = np.concatenate(all_labels)

# selekcja pasm 750-960 nm
band_mask = (wavelengths >= WL_MIN) & (wavelengths <= WL_MAX)
X_raw = X_raw[:, band_mask]
print(f"\nPasma po selekcji {WL_MIN}-{WL_MAX} nm: {band_mask.sum()} (z {len(wavelengths)})")

# podzial po stezeniach (bez test-leak)
train_mask = np.isin(y, TRAIN_CONC)
X_train_raw = X_raw[train_mask]
print(f"Zbior treningowy do PCA: {X_train_raw.shape[0]} probek x {X_train_raw.shape[1]} pasm")

# preprocessing dokladnie jak w PreprocessingPipeline.fit_transform (bez PCA na razie)
X = snv(X_train_raw)
X, _ = scale_minmax(X)
X = apply_savgol(X, SAVGOL_WINDOW, SAVGOL_POLY)
X = numerical_derivative(X)
print(f"Wejscie do PCA po preprocessingu: {X.shape}  (cech = {X.shape[1]})")

# pelne PCA -> krzywa skumulowanej wariancji
pca_full = PCA().fit(X)
cum = np.cumsum(pca_full.explained_variance_ratio_)
need_for_99 = int(np.argmax(cum >= PCA_VARIANCE) + 1) if cum.max() >= PCA_VARIANCE else None

# liczba komponentow z twardym limitem (tak jak w apply_pca)
if need_for_99 is None:
    k = PCA_MAX
else:
    k = min(need_for_99, PCA_MAX)

print("\n================= WYNIK PCA =================")
print(f"Cech wejsciowych (po pochodnej):        {X.shape[1]}")
print(f"Komponentow dla >=99% wariancji:        "
      f"{need_for_99 if need_for_99 else '> '+str(len(cum))+' (nie osiagnieto)'}")
print(f"Twardy limit PCA_MAX_COMPONENTS:        {PCA_MAX}")
print(f"WYBRANA liczba komponentow (k):         {k}")
print(f"Wariancja zachowana przez k={k}:        {cum[k-1]*100:.2f}%")
print("\nSkumulowana wariancja (pierwsze komponenty):")
for i in [1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 45]:
    if i <= len(cum):
        print(f"  {i:>2} komponentow -> {cum[i-1]*100:6.2f}%")
print("=============================================")
