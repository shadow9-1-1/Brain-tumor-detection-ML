"""Classifiers configured according to Table 3 of Alqaraleh et al. (2026)."""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
MODELS = {
    "svm": SVC(kernel="rbf", C=10, gamma=0.01, class_weight="balanced",
               probability=True, random_state=SEED),
    "knn": KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "logistic": LogisticRegression(solver="lbfgs", max_iter=1000, C=0.1,
                                   class_weight="balanced"),
}


def build_model(name):
    """Fit every learned transformation and sampler inside each training fold."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=35, svd_solver="full")),
        ("smote", SMOTE(k_neighbors=5, sampling_strategy="auto", random_state=SEED)),
        ("classifier", clone(MODELS[name])),
    ])
