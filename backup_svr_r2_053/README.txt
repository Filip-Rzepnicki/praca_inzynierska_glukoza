Backup pipeline SVR - najlepszy wynik R2=0.5322 na zbiorze testowym
Data: 2026-04-07

Parametry:
- PCA_MAX_COMPONENTS = 50 (96.94% wariancji)
- WAVELENGTH_MIN = 450.0, WAVELENGTH_MAX = 960.0
- SAVGOL_WINDOW = 17, SAVGOL_POLYORDER = 2
- N_MIXUP_PER_PAIR = 500
- SVR najlepsze: C=100, epsilon=0.05, gamma='scale'

Wyniki SVR (RBF):
- Train: R2=0.9759, RMSE=0.9489
- Test:  R2=0.5322, RMSE=3.4121
- CV:    R2=0.9434
