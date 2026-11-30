"""Model definitions.

Sepsis hours are rare (about 2% of hours in the PhysioNet data), so every
model is told to weight the positive class more heavily instead of being
trained on synthetic rows. SMOTE-ENN resampling is still available as an
option (see train_models.py --resample smoteenn).

All models share the scikit-learn interface: fit(X, y) and predict_proba(X).
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # the pipeline still runs without PyTorch
    TORCH_AVAILABLE = False


def logistic_regression():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1),
    )


def random_forest():
    return RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=20,
        max_features="sqrt",
        max_samples=0.25,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def gradient_boosting():
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )


if TORCH_AVAILABLE:

    class SepsisMLP(nn.Module):
        """Two hidden layers with dropout; outputs a logit."""

        def __init__(self, input_dim: int):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Dropout(p=0.3),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.network(x)

    class TorchMLPClassifier:
        """Scikit-learn style wrapper around SepsisMLP."""

        def __init__(self, epochs: int = 15, batch_size: int = 512, lr: float = 1e-3):
            self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
            self.backend = "pytorch"

        def fit(self, X, y):
            torch.manual_seed(RANDOM_STATE)
            self.scaler_ = StandardScaler().fit(X)
            Xt = torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
            yt = torch.tensor(np.asarray(y), dtype=torch.float32).unsqueeze(1)
            self.model_ = SepsisMLP(Xt.shape[1])
            pos = max(float(yt.sum()), 1.0)
            pos_weight = torch.tensor([(len(yt) - pos) / pos])
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-5)
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(Xt, yt), batch_size=self.batch_size, shuffle=True
            )
            self.model_.train()
            for _ in range(self.epochs):
                for xb, yb in loader:
                    optimizer.zero_grad()
                    loss_fn(self.model_(xb), yb).backward()
                    optimizer.step()
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X):
            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(torch.tensor(self.scaler_.transform(X), dtype=torch.float32))
                p = torch.sigmoid(logits).numpy().ravel()
            return np.column_stack([1 - p, p])


class SklearnMLPClassifier:
    """Fallback MLP when PyTorch is not installed. MLPClassifier has no class
    weights, so the classes are balanced by sampling: negative hours are
    subsampled (to keep training fast) and positive hours are repeated."""

    MAX_NEGATIVES = 300_000

    def __init__(self):
        self.backend = "scikit-learn"

    def fit(self, X, y):
        y = np.asarray(y)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        rng = np.random.default_rng(RANDOM_STATE)
        if len(neg) > self.MAX_NEGATIVES:
            neg = rng.choice(neg, size=self.MAX_NEGATIVES, replace=False)
        if len(pos) and len(neg) > len(pos):
            extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
            idx = rng.permutation(np.concatenate([neg, pos, extra]))
        else:
            idx = rng.permutation(np.concatenate([neg, pos]))
        self.pipe_ = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=512,
                max_iter=60, early_stopping=True, n_iter_no_change=5, random_state=RANDOM_STATE,
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.pipe_.fit(np.asarray(X)[idx], y[idx])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.pipe_.predict_proba(np.asarray(X))


def neural_network():
    return TorchMLPClassifier() if TORCH_AVAILABLE else SklearnMLPClassifier()


MODEL_BUILDERS = {
    "Logistic Regression": logistic_regression,
    "Random Forest": random_forest,
    "Gradient Boosting": gradient_boosting,
    "Neural Network (MLP)": neural_network,
}
