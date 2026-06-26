Wariant 6: 1000 sub-ROI + test leak (300 patchy)
======================================================================

1000 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).
UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego
(2%, 6%, 14%) losowo wybranych 100 patchy jest PRZENOSZONYCH do zbioru treningowego.
Lacznie 300 prawdziwych probek test dodanych do treningu (bez mixup).
Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 100 probkami kazde.
Zbior testowy: 2700 probek (3x900). Cel: sprawdzic, czy model potrafi interpolowac
gdy widzial wiecej przykladow ze stezen docelowych (przy 1000 sub-ROI).

Parametry:
  N_SUBROIS            = 1000
  USE_TEST_LEAK        = True
  N_TEST_LEAK_PER_CONC = 100
  TRAIN_CONCENTRATIONS = [0, 4, 8, 10, 12, 16, 18, 20]
  TEST_CONCENTRATIONS  = [2, 6, 14]
  WAVELENGTH_MIN/MAX   = 750.0-960.0 nm
  SAVGOL_WINDOW/POLY   = 13/2
  PCA_MAX_COMPONENTS   = 45 (var>=0.99)
  N_MIXUP_PER_PAIR     = 500
  SELECTKBEST_K        = [20, 50]
  WATER_PEAK           = 900.0-970.0 nm
