"""
Modul modeli predykcyjnych: SVR, MLP, Random Forest, Gradient Boosting, Stacking.
Bazowo zgodne z metodyka artykulu (Wawerski et al., Sensors 2024),
rozszerzone o modele ensemble i stacking.

================================ OPIS MODUŁU ================================
Ten moduł trenuje i ocenia modele regresji przewidujące stężenie glukozy
na podstawie cech spektralnych (po PCA).

Najważniejsza idea metodologiczna (powtarzana w każdym builderze):
  * GridSearchCV i cross-validation działają na danych BEZ augmentacji
    Mixup (X_cv/y_cv) z podziałem GroupKFold po stężeniu - to daje UCZCIWĄ
    ocenę zdolności modelu do interpolacji na niewidziane stężenia.
  * Finalny model jest dopiero potem trenowany na PEŁNYM X_train (z Mixup).

Model główny pracy: SVR (RBF). Pozostałe (MLP, RF, GB, PLS, Ridge, CNN,
Voting, Stacking) służą do porównania.
============================================================================
"""

import numpy as np
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor,
    VotingRegressor
)
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Wspolny obiekt CV z shuffle - uzywany gdy brak informacji o grupach.
# Losowy podział na 5 foldów (ze stałym ziarnem dla powtarzalności).
SHUFFLED_CV = KFold(n_splits=5, shuffle=True, random_state=42)


def _make_cv(groups=None, n_splits=5):
    """Tworzy odpowiedni splitter CV: GroupKFold gdy podano grupy, inaczej KFold.

    GroupKFold gwarantuje, że całe stężenie (grupa) trafia w całości do
    jednego foldu - nie ma sytuacji, w której część próbek danego stężenia
    jest w treningu, a część w walidacji (co zawyżałoby wyniki).
    Liczba foldów nie może przekroczyć liczby unikalnych grup (stężeń).
    """
    if groups is not None:
        n_unique = len(np.unique(groups))
        return GroupKFold(n_splits=min(n_splits, n_unique))
    return SHUFFLED_CV


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Oblicza metryki jakosci modelu: RMSE, R2, MAE.

    RMSE - pierwiastek błędu średniokwadratowego [% glukozy]; karze duże błędy.
    R2   - współczynnik determinacji; 1=idealnie, 0=jak średnia, <0=gorzej niż średnia.
    MAE  - średni błąd bezwzględny [% glukozy]; odporny na pojedyncze odchyłki.
    """
    return {
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred)
    }


def kfold_cross_validation(model, X: np.ndarray, y: np.ndarray,
                           n_splits: int = 5, verbose: bool = True,
                           groups: np.ndarray = None) -> dict:
    """K-fold cross-validation (GroupKFold gdy podano grupy stezen).

    Ręczna pętla po foldach (zamiast cross_val_score), bo potrzebujemy
    pełnej kontroli: klonowania modelu i raportowania metryk per fold.
    """
    cv = _make_cv(groups, n_splits)
    fold_metrics = []

    # GroupKFold wymaga przekazania 'groups' do split(); KFold dzieli tylko X
    splits = cv.split(X, y, groups) if groups is not None else cv.split(X)

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        # Podział na część uczącą i walidacyjną tego foldu
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # KLON modelu - świeża, nienauczona kopia (każdy fold uczony od zera)
        from sklearn.base import clone
        fold_model = clone(model)
        fold_model.fit(X_train, y_train)

        # Predykcja i metryki na zbiorze walidacyjnym tego foldu
        y_pred = fold_model.predict(X_val)
        metrics = evaluate_model(y_val, y_pred)
        fold_metrics.append(metrics)

        if verbose:
            print(f"    Fold {fold_idx + 1}/{n_splits}: "
                  f"RMSE={metrics['RMSE']:.4f}, "
                  f"R2={metrics['R2']:.4f}, "
                  f"MAE={metrics['MAE']:.4f}")

    # Uśrednienie metryk po wszystkich foldach + odchylenia (miara stabilności)
    avg_metrics = {
        'RMSE': np.mean([m['RMSE'] for m in fold_metrics]),
        'R2': np.mean([m['R2'] for m in fold_metrics]),
        'MAE': np.mean([m['MAE'] for m in fold_metrics]),
        'RMSE_std': np.std([m['RMSE'] for m in fold_metrics]),
        'R2_std': np.std([m['R2'] for m in fold_metrics]),
        'MAE_std': np.std([m['MAE'] for m in fold_metrics]),
        'fold_metrics': fold_metrics
    }

    if verbose:
        print(f"    Srednie: RMSE={avg_metrics['RMSE']:.4f}+-{avg_metrics['RMSE_std']:.4f}, "
              f"R2={avg_metrics['R2']:.4f}+-{avg_metrics['R2_std']:.4f}, "
              f"MAE={avg_metrics['MAE']:.4f}+-{avg_metrics['MAE_std']:.4f}")

    return avg_metrics


def _build_svr(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje SVR z GridSearchCV (GroupKFold gdy podano grupy).

    SVR (Support Vector Regression) z jądrem RBF - GŁÓWNY MODEL PRACY.
    Szuka funkcji, która mieści się w "tubie" o szerokości epsilon wokół
    danych, karząc tylko odchyłki większe niż epsilon (ε-insensitive loss).
    """
    model_name = 'SVR (RBF)'
    # Do strojenia używamy danych CV (bez Mixup) jeśli podane, inaczej X_train
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    n_samples = X_gs.shape[0]
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({n_samples} probek)...")

    # Siatka hiperparametrów przeszukiwana wyczerpująco:
    #   C       - kara za odchyłki: małe C = mocniejsza regularyzacja (gładziej)
    #   epsilon - szerokość "tuby" nieczułości: większe = model toleruje więcej
    #   gamma   - zasięg jądra RBF: 'scale'/'auto' lub konkretne wartości
    param_grid = {
        'C': [10, 50, 100, 200],
        'epsilon': [0.01, 0.05, 0.1, 0.2],
        'gamma': ['scale', 'auto', 0.005, 0.01]
    }
    # Policz liczbę kombinacji (4*4*4 = 64) -> 64 * 5 foldów = 320 treningów
    n_combos = 1
    for v in param_grid.values():
        n_combos *= len(v)
    if verbose:
        print(f"  Liczba kombinacji: {n_combos} x 5 foldow = {n_combos * 5} fitow")

    # GroupKFold po stężeniach - uczciwa ocena interpolacji
    cv = _make_cv(groups_cv)
    grid = GridSearchCV(
        SVR(kernel='rbf'), param_grid,
        cv=cv, scoring='r2', n_jobs=-1, verbose=1  # n_jobs=-1 = wszystkie rdzenie CPU
    )
    # groups=groups_cv przekazuje przynależność do stężeń do GroupKFold
    grid.fit(X_gs, y_gs, groups=groups_cv)

    if verbose:
        print(f"  Najlepsze parametry: {grid.best_params_}")
        print(f"  Najlepszy CV R2: {grid.best_score_:.4f}")

    # Zwróć NAJLEPSZY estymator (już dostrojony, gotowy do finalnego treningu)
    return grid.best_estimator_, model_name


def _build_mlp(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje MLP z GridSearchCV (GroupKFold gdy podano grupy).

    MLP - perceptron wielowarstwowy (sieć gęsta). Testowany jako alternatywa;
    przy małej liczbie unikalnych stężeń skłonny do przeuczenia.
    """
    model_name = 'MLP'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    n_features = X_gs.shape[1]
    n_samples = X_gs.shape[0]

    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({n_samples} probek, {n_features} cech)...")

    # Kandydaci architektur ukrytych warstw (rozmiary i liczba warstw)
    hidden_candidates = [(64, 32), (128, 64), (128, 64, 32)]

    param_grid = {
        'hidden_layer_sizes': hidden_candidates,
        'learning_rate_init': [0.0005, 0.001, 0.005],  # początkowy krok uczenia
        'alpha': [0.001, 0.01, 0.1]                     # siła regularyzacji L2
    }
    n_combos = 1
    for v in param_grid.values():
        n_combos *= len(v)
    if verbose:
        print(f"  Liczba kombinacji: {n_combos} x 5 foldow = {n_combos * 5} fitow")

    cv = _make_cv(groups_cv)
    grid = GridSearchCV(
        MLPRegressor(
            activation='relu', solver='adam', max_iter=5000,
            early_stopping=True, validation_fraction=0.15,  # zatrzymaj gdy walidacja przestaje rosnąć
            n_iter_no_change=50, random_state=42
        ),
        param_grid,
        cv=cv, scoring='r2', n_jobs=-1, verbose=1
    )
    grid.fit(X_gs, y_gs, groups=groups_cv)

    if verbose:
        print(f"  Najlepsze parametry: {grid.best_params_}")
        print(f"  Najlepszy CV R2: {grid.best_score_:.4f}")

    return grid.best_estimator_, model_name


def _build_rf(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje Random Forest z GridSearchCV (GroupKFold gdy podano grupy).

    Las losowy - zespół drzew decyzyjnych. Modele drzewiaste źle EKSTRAPOLUJĄ
    (przewidują tylko wartości widziane w treningu), stąd słabe w interpolacji
    na nieznane stężenia.
    """
    model_name = 'Random Forest'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({X_gs.shape[0]} probek)...")

    param_grid = {
        'n_estimators': [200, 500],          # liczba drzew
        'max_depth': [5, 10, 15],            # maks. głębokość (kontrola przeuczenia)
        'min_samples_split': [5, 10],        # min. próbek do podziału węzła
        'min_samples_leaf': [5, 10, 20]      # min. próbek w liściu
    }
    n_combos = 1
    for v in param_grid.values():
        n_combos *= len(v)
    if verbose:
        print(f"  Liczba kombinacji: {n_combos} x 5 foldow = {n_combos * 5} fitow")

    cv = _make_cv(groups_cv)
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid,
        cv=cv, scoring='r2', n_jobs=-1, verbose=1
    )
    grid.fit(X_gs, y_gs, groups=groups_cv)

    if verbose:
        print(f"  Najlepsze parametry: {grid.best_params_}")
        print(f"  Najlepszy CV R2: {grid.best_score_:.4f}")

    return grid.best_estimator_, model_name


def _build_gb(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje Gradient Boosting z GridSearchCV (GroupKFold gdy podano grupy).

    Gradient Boosting - sekwencyjny zespół drzew, każde poprawia błędy
    poprzednich. Jak RF, ma problem z ekstrapolacją na nieznane stężenia.
    """
    model_name = 'Gradient Boosting'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({X_gs.shape[0]} probek)...")

    param_grid = {
        'n_estimators': [200, 500],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05, 0.1],   # tempo "poprawiania" błędów
        'subsample': [0.7, 0.8],              # ułamek próbek na drzewo (stochastyczność)
        'min_samples_leaf': [5, 10, 20]
    }
    n_combos = 1
    for v in param_grid.values():
        n_combos *= len(v)
    if verbose:
        print(f"  Liczba kombinacji: {n_combos} x 5 foldow = {n_combos * 5} fitow")

    cv = _make_cv(groups_cv)
    grid = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid,
        cv=cv, scoring='r2', n_jobs=-1, verbose=1
    )
    grid.fit(X_gs, y_gs, groups=groups_cv)

    if verbose:
        print(f"  Najlepsze parametry: {grid.best_params_}")
        print(f"  Najlepszy CV R2: {grid.best_score_:.4f}")

    return grid.best_estimator_, model_name


def _build_ridge(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje Ridge Regression z GridSearchCV (GroupKFold gdy podano grupy).

    Ridge - regresja liniowa z regularyzacją L2. Najprostszy model bazowy;
    przy słabym, nieliniowym sygnale glukozy w VNIR daje słabe wyniki.
    """
    model_name = 'Ridge'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({X_gs.shape[0]} probek)...")

    # alpha - siła regularyzacji; przeszukujemy szeroki zakres logarytmiczny
    param_grid = {
        'alpha': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    }
    cv = _make_cv(groups_cv)
    grid = GridSearchCV(
        Ridge(), param_grid,
        cv=cv, scoring='r2', n_jobs=-1, verbose=1
    )
    grid.fit(X_gs, y_gs, groups=groups_cv)

    if verbose:
        print(f"  Najlepsze parametry: {grid.best_params_}")
        print(f"  Najlepszy CV R2: {grid.best_score_:.4f}")

    return grid.best_estimator_, model_name


def _build_cnn(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje 1D-CNN z wyborem hiperparametrow (bez GridSearchCV - za wolny).

    Sieć konwolucyjna 1D traktuje widmo jak sygnał 1D i uczy się lokalnych
    wzorców (kształtów pasm). GridSearchCV byłby zbyt kosztowny obliczeniowo,
    więc ręcznie testujemy kilka konfiguracji i wybieramy najlepszą wg CV.
    """
    from cnn_model import CNN1DRegressor
    model_name = '1D-CNN'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  Budowanie {model_name} ({X_gs.shape[0]} probek, {X_gs.shape[1]} cech)...")

    # Ręczna "siatka" - kilka sensownych konfiguracji architektury
    configs = [
        {'n_filters1': 32, 'n_filters2': 64, 'kernel_size': 5, 'lr': 0.001, 'dropout': 0.3},
        {'n_filters1': 64, 'n_filters2': 128, 'kernel_size': 7, 'lr': 0.0005, 'dropout': 0.4},
        {'n_filters1': 32, 'n_filters2': 64, 'kernel_size': 3, 'lr': 0.001, 'dropout': 0.2},
    ]

    best_score = -999       # najlepszy dotąd wynik CV
    best_config = configs[0]
    cv = _make_cv(groups_cv)

    # Ręczna walidacja krzyżowa dla każdej konfiguracji
    for i, cfg in enumerate(configs):
        if verbose:
            print(f"  Konfiguracja {i+1}/{len(configs)}: {cfg}")
        scores = []
        splits = cv.split(X_gs, y_gs, groups_cv) if groups_cv is not None else cv.split(X_gs)
        for fold_idx, (tr_idx, val_idx) in enumerate(splits):
            # Krótszy trening (epochs=150) na etapie selekcji - dla szybkości
            model = CNN1DRegressor(
                epochs=150, batch_size=64, patience=25, verbose=0, **cfg
            )
            model.fit(X_gs[tr_idx], y_gs[tr_idx])
            y_pred = model.predict(X_gs[val_idx])
            from sklearn.metrics import r2_score as r2
            score = r2(y_gs[val_idx], y_pred)
            scores.append(score)
        mean_score = np.mean(scores)
        if verbose:
            print(f"    CV R2: {mean_score:.4f} (+/- {np.std(scores):.4f})")
        # Zapamiętaj najlepszą konfigurację
        if mean_score > best_score:
            best_score = mean_score
            best_config = cfg

    if verbose:
        print(f"  Najlepsza konfiguracja: {best_config}")
        print(f"  Najlepszy CV R2: {best_score:.4f}")

    # Finalny model z najlepszą konfiguracją i dłuższym treningiem (epochs=200)
    best_model = CNN1DRegressor(
        epochs=200, batch_size=64, patience=30, verbose=1 if verbose else 0,
        **best_config
    )
    return best_model, model_name


def _build_pls(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje PLS Regression z GridSearchCV (GroupKFold gdy podano grupy).

    PLS (Partial Least Squares) - klasyka chemometrii NIR. Projektuje dane
    na składowe latentne maksymalizujące kowariancję z etykietą. W VNIR
    (słaby sygnał glukozy) i tak wypada słabo - potwierdzone w pracy.
    """
    model_name = 'PLS'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    n_features = X_gs.shape[1]
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({X_gs.shape[0]} probek, {n_features} cech)...")

    # Liczba składowych latentnych nie może przekroczyć min(cechy, próbki, 30)
    max_comp = min(n_features, X_gs.shape[0], 30)
    candidates = [c for c in [2, 5, 8, 10, 12, 15, 18, 20, 25, 30] if c <= max_comp]
    param_grid = {
        'n_components': candidates,
        'scale': [True, False]    # czy standaryzować zmienne wewnątrz PLS
    }
    n_combos = len(candidates) * 2
    if verbose:
        print(f"  Liczba kombinacji: {n_combos} x 5 foldow = {n_combos * 5} fitow")

    cv = _make_cv(groups_cv)
    grid = GridSearchCV(
        PLSRegression(max_iter=1000), param_grid,
        cv=cv, scoring='r2', n_jobs=-1, verbose=1
    )
    grid.fit(X_gs, y_gs, groups=groups_cv)

    if verbose:
        print(f"  Najlepsze parametry: {grid.best_params_}")
        print(f"  Najlepszy CV R2: {grid.best_score_:.4f}")

    return grid.best_estimator_, model_name


def _build_voting_svr_cnn(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje VotingRegressor laczacy SVR i 1D-CNN.

    Model hybrydowy: SVR i CNN trenowane osobno, a predykcja końcowa to
    ŚREDNIA ARYTMETYCZNA ich predykcji (równe wagi). Łączy mocne strony
    obu: gładkość SVR i zdolność CNN do wychwytywania lokalnych wzorców.
    """
    from cnn_model import CNN1DRegressor
    model_name = 'Voting (SVR+CNN)'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  Budowanie {model_name} ({X_gs.shape[0]} probek, {X_gs.shape[1]} cech)...")

    # Najpierw dostrój komponent SVR (pełny GridSearchCV)
    if verbose:
        print("  --- Komponent SVR ---")
    svr_model, _ = _build_svr(X_train, y_train, verbose, X_cv, y_cv, groups_cv)

    # Następnie wybierz najlepszą konfigurację CNN
    if verbose:
        print("  --- Komponent 1D-CNN ---")
    cnn_model, _ = _build_cnn(X_train, y_train, verbose, X_cv, y_cv, groups_cv)

    # VotingRegressor uśrednia predykcje obu modeli (domyślnie równe wagi)
    model = VotingRegressor(
        estimators=[
            ('svr', svr_model),
            ('cnn', cnn_model),
        ]
    )

    if verbose:
        print(f"\n  VotingRegressor zbudowany: SVR + 1D-CNN (usrednianie predykcji)")

    return model, model_name


def _build_stacking(X_train, y_train, verbose,
                    svr_model, mlp_model, rf_model, gb_model):
    """Buduje Stacking Regressor z 4 modeli bazowych + Ridge jako meta-model.

    Stacking: 4 modele bazowe (SVR, MLP, RF, GB) generują predykcje, które
    stają się wejściem dla META-MODELU (Ridge), uczącego się, jak najlepiej
    je połączyć. Bardziej elastyczny niż proste uśrednianie (Voting).
    """
    model_name = 'Stacking'
    if verbose:
        print(f"\n  Budowanie modelu {model_name}...")
        print(f"  Modele bazowe: SVR, MLP, RF, GB")
        print(f"  Meta-model: Ridge (CV=5)")

    # clone() - świeże kopie modeli bazowych (bez wcześniejszego dopasowania)
    from sklearn.base import clone
    estimators = [
        ('svr', clone(svr_model)),
        ('mlp', clone(mlp_model)),
        ('rf', clone(rf_model)),
        ('gb', clone(gb_model)),
    ]

    model = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=10.0),  # meta-model łączący predykcje bazowe
        cv=SHUFFLED_CV,                      # CV do generowania predykcji bazowych
        n_jobs=-1
    )

    return model, model_name


def train_and_evaluate(X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray,
                       model_type: str = 'svr', verbose: bool = True,
                       base_models: dict = None,
                       X_cv: np.ndarray = None, y_cv: np.ndarray = None,
                       groups_cv: np.ndarray = None) -> dict:
    """
    Trenuje model i ocenia na zbiorze testowym.

    Gdy podano X_cv/y_cv/groups_cv, GridSearchCV i cross-validation
    sa wykonywane na tych danych (bez augmentacji) z GroupKFold,
    a finalny model jest trenowany na pelnym X_train (z augmentacja).

    To centralna funkcja modułu - orkiestruje cały cykl:
    budowa modelu -> cross-validation -> finalny trening -> ewaluacja.
    """
    # Mapowanie nazwy modelu na odpowiednią funkcję budującą
    builders = {
        'ridge': _build_ridge,
        'svr': _build_svr,
        'mlp': _build_mlp,
        'rf': _build_rf,
        'gb': _build_gb,
        'pls': _build_pls,
        'cnn': _build_cnn,
        'voting_svr_cnn': _build_voting_svr_cnn,
    }

    # Stacking jest wyjątkiem - wymaga gotowych modeli bazowych
    if model_type == 'stacking':
        if base_models is None:
            raise ValueError("Stacking wymaga base_models (dict z svr, mlp, rf, gb)")
        model, model_name = _build_stacking(
            X_train, y_train, verbose,
            base_models['svr'], base_models['mlp'],
            base_models['rf'], base_models['gb']
        )
    elif model_type in builders:
        # Zbuduj i dostrój model (GridSearchCV wewnątrz buildera)
        model, model_name = builders[model_type](
            X_train, y_train, verbose,
            X_cv=X_cv, y_cv=y_cv, groups_cv=groups_cv
        )
    else:
        raise ValueError(f"Nieznany typ modelu: {model_type}")

    if verbose:
        print(f"\n  Trening modelu {model_name}...")

    # --- Cross-validation: UCZCIWA ocena na danych bez augmentacji ---
    # Używamy X_cv/y_cv (bez Mixup) z grupami po stężeniu, jeśli podano.
    X_for_cv = X_cv if X_cv is not None else X_train
    y_for_cv = y_cv if y_cv is not None else y_train
    groups_for_cv = groups_cv
    if verbose:
        cv_type = "GroupKFold" if groups_for_cv is not None else "KFold"
        print(f"  K-fold cross-validation ({cv_type}, 5 foldow):")
    cv_metrics = kfold_cross_validation(model, X_for_cv, y_for_cv,
                                        n_splits=5, verbose=verbose,
                                        groups=groups_for_cv)

    # --- Finalny trening na PEŁNYM zbiorze treningowym (z augmentacją Mixup) ---
    model.fit(X_train, y_train)

    # --- Ewaluacja na zbiorze TRENINGOWYM (kontrola dopasowania/przeuczenia) ---
    y_pred_train = model.predict(X_train)
    train_metrics = evaluate_model(y_train, y_pred_train)

    if verbose:
        print(f"\n  Wyniki na zbiorze TRENINGOWYM ({model_name}):")
        print(f"    RMSE = {train_metrics['RMSE']:.4f}")
        print(f"    R2   = {train_metrics['R2']:.4f}")
        print(f"    MAE  = {train_metrics['MAE']:.4f}")

    # --- Ewaluacja na zbiorze TESTOWYM (właściwa ocena generalizacji) ---
    y_pred = model.predict(X_test)
    test_metrics = evaluate_model(y_test, y_pred)

    if verbose:
        print(f"\n  Wyniki na zbiorze TESTOWYM ({model_name}):")
        print(f"    RMSE = {test_metrics['RMSE']:.4f}")
        print(f"    R2   = {test_metrics['R2']:.4f}")
        print(f"    MAE  = {test_metrics['MAE']:.4f}")

    # --- Predykcje pogrupowane per stężenie testowe ---
    # Dla każdego stężenia liczymy średnią predykcję i jej rozrzut (std),
    # co pokazuje czy model systematycznie zawyża/zaniża dane stężenie.
    unique_concs = np.unique(y_test)
    per_concentration = {}
    for conc in unique_concs:
        mask = y_test == conc
        pred_conc = y_pred[mask]
        per_concentration[conc] = {
            'mean': pred_conc.mean(),
            'std': pred_conc.std(),
            'true': conc
        }

    # --- To samo dla zbioru treningowego (diagnostyka) ---
    unique_train_concs = np.unique(y_train)
    per_concentration_train = {}
    for conc in unique_train_concs:
        mask = y_train == conc
        pred_conc = y_pred_train[mask]
        per_concentration_train[conc] = {
            'mean': pred_conc.mean(),
            'std': pred_conc.std(),
            'true': conc
        }

    # Komplet wyników zwracany do main.py (do zapisu logów i wykresów)
    return {
        'model': model,
        'model_name': model_name,
        'cv_metrics': cv_metrics,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'y_pred_train': y_pred_train,
        'y_train': y_train,
        'y_pred': y_pred,
        'y_test': y_test,
        'per_concentration_train': per_concentration_train,
        'per_concentration': per_concentration
    }
