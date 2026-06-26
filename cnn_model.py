"""
1D-CNN model do predykcji stezenia glukozy z danych hiperspektralnych.
Uzywa PyTorch. Architektura: Conv1D -> MaxPool -> Conv1D -> MaxPool -> Dense.

================================ OPIS MODUŁU ================================
Widmo spektralne to sygnał jednowymiarowy (intensywność w funkcji pasma).
Sieć konwolucyjna 1D uczy się LOKALNYCH wzorców (kształtów fragmentów widma)
za pomocą przesuwanych filtrów - analogicznie jak CNN 2D wykrywa krawędzie
w obrazach, tu wykrywa charakterystyczne zbocza/piki pasm absorpcji.

Klasa CNN1DRegressor opakowuje sieć PyTorch w interfejs zgodny ze scikit-learn
(fit/predict/get_params/set_params), dzięki czemu może być używana w tych
samych funkcjach co SVR (GridSearchCV, VotingRegressor, cross-validation).
============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score


class SpectralCNN(nn.Module):
    """1D-CNN dla danych spektralnych.

    Architektura (przepływ tensora):
        wejście (batch, 1, n_features)          - 1 kanał = surowe widmo
        -> Conv1d -> BatchNorm -> ReLU -> MaxPool(2)   (blok 1, redukcja 2x)
        -> Conv1d -> BatchNorm -> ReLU -> MaxPool(2)   (blok 2, redukcja 2x)
        -> spłaszczenie -> Linear(64) -> ReLU -> Dropout
        -> Linear(1)                            - jedna liczba = stężenie
    """

    def __init__(self, n_features, n_filters1=32, n_filters2=64, kernel_size=5, dropout=0.3):
        super().__init__()
        # --- Blok konwolucyjny 1 ---
        # Conv1d: 1 kanał wejściowy -> n_filters1 kanałów; padding='same'
        # zachowuje długość widma (filtry wykrywają lokalne wzorce).
        self.conv1 = nn.Conv1d(1, n_filters1, kernel_size=kernel_size, padding='same')
        self.bn1 = nn.BatchNorm1d(n_filters1)   # normalizacja batcha - stabilizuje trening
        self.pool1 = nn.MaxPool1d(2)            # redukcja długości o połowę (max z par)

        # --- Blok konwolucyjny 2 ---
        self.conv2 = nn.Conv1d(n_filters1, n_filters2, kernel_size=kernel_size, padding='same')
        self.bn2 = nn.BatchNorm1d(n_filters2)
        self.pool2 = nn.MaxPool1d(2)

        # Po dwóch MaxPool(2) długość sygnału maleje 4-krotnie
        pooled_size = n_features // 4
        # Rozmiar spłaszczonego wektora wejściowego do warstwy gęstej
        self.flatten_size = n_filters2 * pooled_size

        # --- Część gęsta (regresyjna) ---
        self.fc1 = nn.Linear(self.flatten_size, 64)
        self.dropout = nn.Dropout(dropout)      # losowe wygaszanie neuronów - przeciw przeuczeniu
        self.fc2 = nn.Linear(64, 1)             # wyjście: 1 liczba (stężenie glukozy)

    def forward(self, x):
        # x: (batch, 1, n_features)
        # Blok 1: konwolucja -> BN -> ReLU -> pooling
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        # Blok 2: konwolucja -> BN -> ReLU -> pooling
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        # Spłaszczenie map cech do wektora (batch, flatten_size)
        x = x.view(x.size(0), -1)
        # Warstwa gęsta + ReLU + dropout
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        # Warstwa wyjściowa -> (batch, 1)
        x = self.fc2(x)
        # squeeze: (batch, 1) -> (batch,) - jedna predykcja na próbkę
        return x.squeeze(-1)


class CNN1DRegressor(BaseEstimator, RegressorMixin):
    """
    Wrapper sklearn-compatible dla 1D-CNN (PyTorch).
    Kompatybilny z kfold_cross_validation i train_and_evaluate.

    Dziedziczy po BaseEstimator/RegressorMixin, by sklearn (GridSearchCV,
    clone, VotingRegressor) traktował go jak natywny regresor.
    """
    _estimator_type = "regressor"

    def __init__(self, n_filters1=32, n_filters2=64, kernel_size=5,
                 dropout=0.3, lr=0.001, weight_decay=1e-4,
                 epochs=200, batch_size=64, patience=30, verbose=0):
        # Hiperparametry zapisujemy jako atrybuty (wymóg sklearn - get_params)
        self.n_filters1 = n_filters1          # liczba filtrów w 1. konwolucji
        self.n_filters2 = n_filters2          # liczba filtrów w 2. konwolucji
        self.kernel_size = kernel_size        # rozmiar okna filtra
        self.dropout = dropout                # współczynnik dropout
        self.lr = lr                          # tempo uczenia (learning rate)
        self.weight_decay = weight_decay      # regularyzacja L2
        self.epochs = epochs                  # maks. liczba epok
        self.batch_size = batch_size          # rozmiar batcha
        self.patience = patience              # cierpliwość early stopping
        self.verbose = verbose
        self.model_ = None                    # właściwa sieć (tworzona w fit)
        self.device_ = torch.device('cpu')    # obliczenia na CPU

    def fit(self, X, y):
        # Utwórz sieć dopasowaną do liczby cech wejściowych
        n_features = X.shape[1]
        self.model_ = SpectralCNN(
            n_features, self.n_filters1, self.n_filters2,
            self.kernel_size, self.dropout
        ).to(self.device_)

        # Optymalizator Adam z regularyzacją L2 (weight_decay)
        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        # Scheduler: zmniejsza lr o połowę, gdy walidacja przestaje się poprawiać
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        criterion = nn.MSELoss()   # funkcja straty: błąd średniokwadratowy

        # --- Wewnętrzny podział train/val do early stopping ---
        # 15% danych odkładamy na walidację (monitorowanie przeuczenia).
        n = len(X)
        indices = np.random.RandomState(42).permutation(n)  # stałe ziarno = powtarzalność
        val_size = max(int(0.15 * n), 1)
        val_idx, train_idx = indices[:val_size], indices[val_size:]

        # Konwersja na tensory PyTorch; unsqueeze(1) dodaje wymiar kanału:
        # (n, features) -> (n, 1, features), bo Conv1d oczekuje (batch, kanały, długość)
        X_t = torch.FloatTensor(X[train_idx]).unsqueeze(1).to(self.device_)
        y_t = torch.FloatTensor(y[train_idx]).to(self.device_)
        X_v = torch.FloatTensor(X[val_idx]).unsqueeze(1).to(self.device_)
        y_v = torch.FloatTensor(y[val_idx]).to(self.device_)

        # DataLoader dzieli dane treningowe na batche i tasuje je co epokę
        train_ds = TensorDataset(X_t, y_t)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        # Zmienne do early stopping
        best_val_loss = float('inf')   # najlepsza dotąd strata walidacyjna
        best_state = None              # zapamiętane wagi najlepszego modelu
        patience_counter = 0           # ile epok bez poprawy

        for epoch in range(self.epochs):
            # --- Faza treningu (jedna epoka) ---
            self.model_.train()
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()             # wyzeruj gradienty
                pred = self.model_(X_batch)        # forward
                loss = criterion(pred, y_batch)    # strata
                loss.backward()                    # backprop (gradienty)
                optimizer.step()                   # aktualizacja wag

            # --- Faza walidacji (bez liczenia gradientów) ---
            self.model_.eval()
            with torch.no_grad():
                val_pred = self.model_(X_v)
                val_loss = criterion(val_pred, y_v).item()

            # Scheduler reaguje na stratę walidacyjną (ewentualnie zmniejsza lr)
            scheduler.step(val_loss)

            # --- Logika early stopping ---
            if val_loss < best_val_loss:
                # Poprawa: zapamiętaj wagi i wyzeruj licznik cierpliwości
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                patience_counter = 0
            else:
                # Brak poprawy: zwiększ licznik
                patience_counter += 1

            if self.verbose and (epoch + 1) % 50 == 0:
                print(f"    Epoch {epoch+1}/{self.epochs}: val_loss={val_loss:.4f}")

            # Przerwij trening, gdy zbyt długo brak poprawy (przeciw przeuczeniu)
            if patience_counter >= self.patience:
                if self.verbose:
                    print(f"    Early stopping at epoch {epoch+1}")
                break

        # Po treningu przywróć wagi z NAJLEPSZEJ epoki (nie z ostatniej)
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict(self, X):
        # Tryb ewaluacji (wyłącza dropout, ustala BatchNorm)
        self.model_.eval()
        # Dodaj wymiar kanału, jak w fit
        X_t = torch.FloatTensor(X).unsqueeze(1).to(self.device_)
        with torch.no_grad():
            pred = self.model_(X_t).cpu().numpy()
        return pred

    def get_params(self, deep=True):
        # Wymagane przez sklearn (clone, GridSearchCV) - zwraca hiperparametry
        return {
            'n_filters1': self.n_filters1, 'n_filters2': self.n_filters2,
            'kernel_size': self.kernel_size, 'dropout': self.dropout,
            'lr': self.lr, 'weight_decay': self.weight_decay,
            'epochs': self.epochs, 'batch_size': self.batch_size,
            'patience': self.patience, 'verbose': self.verbose
        }

    def set_params(self, **params):
        # Wymagane przez sklearn - ustawia hiperparametry (np. przy strojeniu)
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def __sklearn_tags__(self):
        # Nowszy mechanizm tagów sklearn - deklaruje, że to regresor
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        tags.regressor_tags = tags.regressor_tags  # ensure regressor tags present
        return tags
