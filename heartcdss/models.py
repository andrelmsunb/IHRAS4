"""Step 5 - the nine algorithms compared under identical conditions, and the
GridSearchCV search spaces of Table 6."""
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import make_preprocessor

LABELS = {
    "svm_rbf": "SVM (RBF)", "adaboost": "AdaBoost", "logreg": "Logistic Reg.", "knn": "KNN",
    "svm_linear": "Linear SVM", "gboost": "Gradient Boost.", "nbayes": "Naive Bayes",
    "rforest": "Random Forest", "dtree": "Decision Tree",
}
ORDER = list(LABELS)   # row order of Table 3

GRIDS = {   # Table 6 (keys prefixed with the Pipeline step name "clf")
    "svm_rbf": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", "auto", 0.001, 0.01]},
    "adaboost": {"clf__n_estimators": [50, 100, 200], "clf__learning_rate": [0.5, 1.0, 1.5]},
    "logreg": {"clf__C": [0.1, 1, 10], "clf__solver": ["liblinear", "lbfgs"]},
    "svm_linear": {"clf__C": [0.1, 1, 10, 100]},
}


def make_estimator(key, seed):
    return {
        "svm_rbf": lambda: SVC(kernel="rbf", probability=True, random_state=seed),
        "adaboost": lambda: AdaBoostClassifier(random_state=seed),
        "logreg": lambda: LogisticRegression(max_iter=5000, random_state=seed),
        "knn": lambda: KNeighborsClassifier(),
        "svm_linear": lambda: SVC(kernel="linear", probability=True, random_state=seed),
        "gboost": lambda: GradientBoostingClassifier(random_state=seed),
        "nbayes": lambda: GaussianNB(),
        "rforest": lambda: RandomForestClassifier(random_state=seed),
        "dtree": lambda: DecisionTreeClassifier(random_state=seed),
    }[key]()


def make_model(key, seed, prep="manuscript", **params):
    pipe = Pipeline([("prep", make_preprocessor(prep)), ("clf", make_estimator(key, seed))])
    return pipe.set_params(**params) if params else pipe
