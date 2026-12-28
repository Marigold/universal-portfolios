import numpy as np
import pandas as pd

from universal.algos import Anticor


def test_transfer_uses_earlier_window_of_the_sold_stock():
    """Borodin et al. (2004) move wealth from A to B if A grew more in the last window
    and A in the window before is positively correlated with B in the last window."""
    # A before and B last move together, B before and A last move in opposite directions
    up, down = 1.02, 0.99
    a_before, b_last = [up, up, down, down], [up, up, down, down]
    b_before, a_last = [up, down, up, down], [1.01, 1.04, 1.01, 1.04]
    X = pd.DataFrame(
        {"A": [1.0, *a_before, *a_last, 1.0], "B": [1.0, *b_before, *b_last, 1.0]}
    )

    B = Anticor(window=4, c_version=False).run(X.cumprod()).B

    assert np.allclose(B.iloc[-1], [0.0, 1.0])
