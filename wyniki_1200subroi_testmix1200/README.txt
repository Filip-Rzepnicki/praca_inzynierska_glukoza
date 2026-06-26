Wariant 9: 1200 sub-ROI + test leak (1200 patchy)
======================================================================

1200 losowych sub-ROI per stezenie (patche 30x60px z ROI 200x400px).
UWAGA - wyciek danych testowych (test leak): z kazdego stezenia testowego
(2%, 6%, 14%) losowo wybranych 400 patchy jest PRZENOSZONYCH do zbioru treningowego.
Lacznie 1200 prawdziwych probek test dodanych do treningu (bez mixup).
Zbior treningowy: 8 stezen oryginalnych + 3 stezenia posrednie z 400 probkami kazde.
Zbior testowy: 2400 probek (3x800). Cel: sprawdzic skrajny przypadek - duzo sub-ROI
(1200) i jeszcze wiecej przykladow testowych w treningu (400 per stezenie).

Parametry:
  N_SUBROIS            = 1200
  USE_TEST_LEAK        = True
  N_TEST_LEAK_PER_CONC = 400
  TRAIN_CONCENTRATIONS = [0, 4, 8, 10, 12, 16, 18, 20]
  TEST_CONCENTRATIONS  = [2, 6, 14]
  WAVELENGTH_MIN/MAX   = 750.0-960.0 nm
  SAVGOL_WINDOW/POLY   = 13/2
  PCA_MAX_COMPONENTS   = 45 (var>=0.99)
  N_MIXUP_PER_PAIR     = 500
  SELECTKBEST_K        = [20, 50]
  WATER_PEAK           = 900.0-970.0 nm
