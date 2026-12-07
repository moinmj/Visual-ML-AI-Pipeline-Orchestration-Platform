"""
Shared check for train / test splitters: too few rows gives a plain message instead of
scikit-learn's "the resulting train set will be empty".
"""
import math

MIN_ROWS_FOR_A_MODEL = 20
NOT_ENOUGH_ROWS = "Not enough rows to split"


def check_split_rows(n_rows: int, test_size: float) -> None:
    """Raise ValueError when a split of n_rows would leave the training or test set empty."""
    n = int(n_rows)
    n_test = math.ceil(test_size * n) if 0 < test_size < 1 else int(test_size)
    if n >= 2 and 1 <= n_test < n:
        return
    which = "test" if n_test < 1 else "training"
    raise ValueError(
        f"{NOT_ENOUGH_ROWS}: the data has {n} row{'' if n == 1 else 's'}, so the {which} set would be empty "
        f"(test size {test_size}). A split needs at least 2 rows, and a useful model {MIN_ROWS_FOR_A_MODEL} or more."
    )
