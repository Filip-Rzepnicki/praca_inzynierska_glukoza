Wariant 5: 2000 sub-ROI (maksymalna augmentacja)
======================================================================

2000 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).
Scisly podzial train/test po stezeniach - zaden piksel ze stezen testowych
(2%, 6%, 14%) NIE wystepuje w zbiorze treningowym. Test: 6000 probek (3x2000).
Cel: sprawdzic czy maksymalna augmentacja (2000) poprawia wyniki wzgledem mniejszych wariantow.

Parametry:
  N_SUBROIS            = 2000
  USE_TEST_LEAK        = False
  TRAIN_CONCENTRATIONS = [0, 4, 8, 10, 12, 16, 18, 20]
  TEST_CONCENTRATIONS  = [2, 6, 14]
  WAVELENGTH_MIN/MAX   = 750.0-960.0 nm
  SAVGOL_WINDOW/POLY   = 13/2
  PCA_MAX_COMPONENTS   = 45 (var>=0.99)
  N_MIXUP_PER_PAIR     = 500
  SELECTKBEST_K        = [20, 50]
  WATER_PEAK           = 900.0-970.0 nm
