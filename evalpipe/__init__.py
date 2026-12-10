from .config import load_suite
from .regression import compare
from .runner import RunRecord, run_suite

__all__ = ["load_suite", "run_suite", "compare", "RunRecord"]
__version__ = "0.1.0"
