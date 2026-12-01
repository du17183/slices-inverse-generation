"""The only terminal states returned by P96."""
from enum import Enum


class Status(str, Enum):
    UNIQUE_CIF = "UNIQUE_CIF"
    PARAMETERIZED_FAMILY = "PARAMETERIZED_FAMILY"
    UNDERDETERMINED = "UNDERDETERMINED"
    INVALID_STRUCTURE = "INVALID_STRUCTURE"
    NUMERIC_FAILURE = "NUMERIC_FAILURE"
    OPTIMIZATION_FAILURE = "OPTIMIZATION_FAILURE"
    CELL_COLLAPSE = "CELL_COLLAPSE"
    GEOMETRY_REJECTED = "GEOMETRY_REJECTED"
    TIMEOUT = "TIMEOUT"


class ConstraintConflict(ValueError):
    """Inconsistent observations or incompatible geometric targets."""


class MissingLatticeBasis(ArithmeticError):
    """The legacy initializer could not supply an integer lattice basis."""


class TargetFailure(ArithmeticError):
    """The force-field target is unsupported, incomplete or non-finite."""
