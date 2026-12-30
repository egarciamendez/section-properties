from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

def spsolve(
    A: npt.NDArray[np.float64] | csc_matrix | coo_matrix,
    b: npt.NDArray[np.float64] | csc_matrix | coo_matrix,
) -> npt.NDArray[np.float64]: ...

class PyPardisoSolver:
    def __init__(
        self, mtype: int = ..., phase: int = ..., size_limit_storage: float = ...
    ) -> None: ...
    def set_iparm(self, i: int, value: int) -> None: ...
    def factorize(self, A: csr_matrix | csc_matrix) -> None: ...
    def solve(
        self,
        A: csr_matrix | csc_matrix,
        b: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
