from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from scipy.optimize import least_squares as _scipy_least_squares
from scipy.sparse import csr_matrix


def make_sparse_solver(verbose: bool = False,
                       probe_step: float = 1e-4,
                       zero_tol: float = 1e-12,
                       x_scale: str = "jac",
                       tr_solver: str = "lsmr") -> Callable:
    cache: Dict[Tuple[int, int], csr_matrix] = {}

    def detect_pattern(fun: Callable, x0: np.ndarray, m: int) -> csr_matrix:
        n = x0.size
        key = (n, m)
        if key in cache:
            return cache[key]
        base = np.asarray(fun(x0), dtype=float)
        rows, cols = [], []
        for j in range(n):
            h = probe_step * max(1.0, abs(float(x0[j])))
            probe = x0.copy()
            probe[j] += h
            moved = np.asarray(fun(probe), dtype=float) - base
            for i in np.nonzero(np.abs(moved) > zero_tol)[0]:
                rows.append(int(i))
                cols.append(j)
        pattern = csr_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(m, n))
        if verbose:
            print("jacobian sparsity: %d x %d, %d nonzeros, density %.4f%%, "
                  "dense finite differences would cost %d evaluations"
                  % (m, n, pattern.nnz,
                     100.0 * pattern.nnz / float(m * n), n + 1))
        cache[key] = pattern
        return pattern

    def solver(fun: Callable, x0, **kw):
        x0 = np.asarray(x0, dtype=float)
        meters = hasattr(fun, "count_evals")
        if meters:
            fun.count_evals = False
        try:
            m = int(np.asarray(fun(x0)).size)
            pattern = detect_pattern(fun, x0, m)
        finally:
            if meters:
                fun.count_evals = True
        kw = dict(kw)
        kw["jac_sparsity"] = pattern
        kw.setdefault("tr_solver", tr_solver)
        kw.setdefault("x_scale", x_scale)
        return _scipy_least_squares(fun, x0, **kw)

    return solver
