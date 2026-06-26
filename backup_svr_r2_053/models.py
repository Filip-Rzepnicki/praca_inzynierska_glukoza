"""
Modul modeli predykcyjnych: SVR, MLP, Random Forest, Gradient Boosting, Stacking.
Bazowo zgodne z metodyka artykulu (Wawerski et al., Sensors 2024),
rozszerzone o modele ensemble i stacking.
"""

import numpy as np
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Wspolny obiekt CV z shuffle - uzywany gdy brak informacji o grupach
SHUFFLED_CV = KFold(n_splits=5, shuffle=True, random_state=42)


def _make_cv(groups=None, n_splits=5):
    """Tworzy odpowiedni splitter CV: GroupKFold gdy podano grupy, inaczej KFold."""
    if groups is not None:
        n_unique = len(np.unique(groups))
        return GroupKFold(n_splits=min(n_splits, n_unique))
    return SHUFFLED_CV


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Oblicza metryki jakosci modelu: RMSE, R2, MAE."""
    return {
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred)
    }


def kfold_cross_validation(model, X: np.ndarray, y: np.ndarray,
                           n_splits: int = 5, verbose: bool = True,
                           groups: np.ndarray = None) -> dict:
    """K-fold cross-validation (GroupKFold gdy podano grupy stezen)."""
    cv = _make_cv(groups, n_splits)
    fold_metrics = []

    splits = cv.split(X, y, groups) if groups is not None else cv.split(X)

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        from sklearn.base import clone
        fold_model = clone(model)
        fold_model.fit(X_train, y_train)

        y_pred = fold_model.predict(X_val)
        metrics = evaluate_model(y_val, y_pred)
        fold_metrics.append(metrics)

        if verbose:
            print(f"    Fold {fold_idx + 1}/{n_splits}: "
                  f"RMSE={metrics['RMSE']:.4f}, "
                  f"R2={metrics['R2']:.4f}, "
                  f"MAE={metrics['MAE']:.4f}")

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
    """Buduje SVR z GridSearchCV (GroupKFold gdy podano grupy)."""
    model_name = 'SVR (RBF)'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    n_samples = X_gs.shape[0]
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({n_samples} probek)...")

    param_grid = {
        'C': [10, 50, 100, 200],
        'epsilon': [0.05, 0.1, 0.2, 0.3, 0.5],
        'gamma': ['scale', 0.001, 0.005, 0.01, 0.02]
    }
    n_combos = 1
    for v in param_grid.values():
        n_combos *= len(v)
    if verbose:
        print(f"  Liczba kombinacji: {n_combos} x 5 foldow = {n_combos * 5} fitow")

    cv = _make_cv(groups_cv)
    grid = GridSearchCV(
        SVR(kernel='rbf'), param_grid,
        cv=cv, scoring='r2', n_jobs=-1, verbose=1
    )
    grid.fit(X_gs, y_gs, groups=groups_cv)

    if verbose:
        print(f"  Najlepsze parametry: {grid.best_params_}")
        print(f"  Najlepszy CV R2: {grid.best_score_:.4f}")

    return grid.best_estimator_, model_name


def _build_mlp(X_train, y_train, verbose, X_cv=None, y_cv=None, groups_cv=None):
    """Buduje MLP z GridSearchCV (GroupKFold gdy podano grupy)."""
    model_name = 'MLP'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    n_features = X_gs.shape[1]
    n_samples = X_gs.shape[0]

    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({n_samples} probek, {n_features} cech)...")

    hidden_candidates = [(64, 32), (128, 64), (128, 64, 32)]

    param_grid = {
        'hidden_layer_sizes': hidden_candidates,
        'learning_rate_init': [0.0005, 0.001, 0.005],
        'alpha': [0.001, 0.01, 0.1]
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
            early_stopping=True, validation_fraction=0.15,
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
    """Buduje Random Forest z GridSearchCV (GroupKFold gdy podano grupy)."""
    model_name = 'Random Forest'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({X_gs.shape[0]} probek)...")

    param_grid = {
        'n_estimators': [200, 500],
        'max_depth': [5, 10, 15],
        'min_samples_split': [5, 10],
        'min_samples_leaf': [5, 10, 20]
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
    """Buduje Gradient Boosting z GridSearchCV (GroupKFold gdy podano grupy)."""
    model_name = 'Gradient Boosting'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({X_gs.shape[0]} probek)...")

    param_grid = {
        'n_estimators': [200, 500],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8],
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
    """Buduje Ridge Regression z GridSearchCV (GroupKFold gdy podano grupy)."""
    model_name = 'Ridge'
    X_gs = X_cv if X_cv is not None else X_train
    y_gs = y_cv if y_cv is not None else y_train
    if verbose:
        print(f"\n  GridSearchCV dla {model_name} ({X_gs.shape[0]} probek)...")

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


def _build_stacking(X_train, y_train, verbose,
                    svr_model, mlp_model, rf_model, gb_model):
    """Buduje Stacking Regressor z 4 modeli bazowych + Ridge jako meta-model."""
    model_name = 'Stacking'
    if verbose:
        print(f"\n  Budowanie modelu {model_name}...")
        print(f"  Modele bazowe: SVR, MLP, RF, GB")
        print(f"  Meta-model: Ridge (CV=5)")

    from sklearn.base import clone
    estimators = [
        ('svr', clone(svr_model)),
        ('mlp', clone(mlp_model)),
        ('rf', clone(rf_model)),
        ('gb', clone(gb_model)),
    ]

    model = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=10.0),
        cv=SHUFFLED_CV,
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
    """
    builders = {
        'ridge': _build_ridge,
        'svr': _build_svr,
        'mlp': _build_mlp,
        'rf': _build_rf,
        'gb': _build_gb,
    }

    if model_type == 'stacking':
        if base_models is None:
            raise ValueError("Stacking wymaga base_models (dict z svr, mlp, rf, gb)")
        model, model_name = _build_stacking(
            X_train, y_train, verbose,
            base_models['svr'], base_models['mlp'],
            base_models['rf'], base_models['gb']
        )
    elif model_type in builders:
        model, model_name = builders[model_type](
            X_train, y_train, verbose,
            X_cv=X_cv, y_cv=y_cv, groups_cv=groups_cv
        )
    else:
        raise ValueError(f"Nieznany typ modelu: {model_type}")

    if verbose:
        print(f"\n  Trening modelu {model_name}...")

    # K-fold cross-validation (na danych bez augmentacji jesli dostepne)
    X_for_cv = X_cv if X_cv is not None else X_train
    y_for_cv = y_cv if y_cv is not None else y_train
    groups_for_cv = groups_cv
    if verbose:
        cv_type = "GroupKFold" if groups_for_cv is not None else "KFold"
        print(f"  K-fold cross-validation ({cv_type}, 5 foldow):")
    cv_metrics = kfold_cross_validation(model, X_for_cv, y_for_cv,
                                        n_splits=5, verbose=verbose,
                                        groups=groups_for_cv)

    # Trening na pelnym zbiorze treningowym (z augmentacja)
    model.fit(X_train, y_train)

    # Ewaluacja na zbiorze treningowym
    y_pred_train = model.predict(X_train)
    train_metrics = evaluate_model(y_train, y_pred_train)

    if verbose:
        print(f"\n  Wyniki na zbiorze TRENINGOWYM ({model_name}):")
        print(f"    RMSE = {train_metrics['RMSE']:.4f}")
        print(f"    R2   = {train_metrics['R2']:.4f}")
        print(f"    MAE  = {train_metrics['MAE']:.4f}")

    # Ewaluacja na zbiorze testowym
    y_pred = model.predict(X_test)
    test_metrics = evaluate_model(y_test, y_pred)

    if verbose:
        print(f"\n  Wyniki na zbiorze TESTOWYM ({model_name}):")
        print(f"    RMSE = {test_metrics['RMSE']:.4f}")
        print(f"    R2   = {test_metrics['R2']:.4f}")
        print(f"    MAE  = {test_metrics['MAE']:.4f}")

    # Predykcje per stezenie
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

    # Predykcje per stezenie (trening)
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
