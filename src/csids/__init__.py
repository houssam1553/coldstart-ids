"""coldstart-ids: cold-start, low-budget label selection for target-only IoT NIDS."""

__version__ = "0.1.0"

import os as _os
import warnings as _warnings

# scikit-learn >= 1.5 warns once per parallel task when joblib's delayed() is used through a
# library (here Isolation Forest / random forest internals). Harmless; it flooded the logs.
_PAT = ".*sklearn.utils.parallel.delayed.*"
_warnings.filterwarnings("ignore", message=_PAT)
_os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning:sklearn.utils.parallel")
