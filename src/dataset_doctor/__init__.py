"""Dataset Doctor: how much of a model's score is real?"""
from .checks import Thresholds
from .doctor import Examination, Finding, Options, examine
from .table import DoctorError, Table, from_frame, read_table

__version__ = "0.1.0"
__all__ = ["DoctorError", "Examination", "Finding", "Options", "Table", "Thresholds", "examine", "from_frame", "read_table"]
