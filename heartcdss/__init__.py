"""heartcdss - reproducibility package for the UCI heart-disease CDSS study."""
import warnings

# scikit-learn 1.9 deprecates SVC(probability=True) (removal planned for 1.11). The
# manuscript protocol uses Platt-scaled SVC probabilities, so the behaviour is kept and
# the version is pinned in requirements.txt.
warnings.filterwarnings("ignore", message=".*`probability` parameter was deprecated.*", category=FutureWarning)

__version__ = "1.0.0"
