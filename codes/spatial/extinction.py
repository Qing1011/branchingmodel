"""Selected current numerical functions extracted from the original notebook; see provenance."""
import numpy as np
import numpy as np

def _bisection_root(f, a=0.0, b=1.0, tol=1e-12, maxiter=200):
    (fa, fb) = (f(a), f(b))
    if np.isnan(fa) or np.isnan(fb):
        raise ValueError('Function returned NaN at the interval endpoints.')
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise RuntimeError('Bisection requires a sign change on [a,b].')
    for _ in range(maxiter):
        c = 0.5 * (a + b)
        fc = f(c)
        if abs(fc) < tol or b - a < tol:
            return c
        if fa * fc > 0:
            (a, fa) = (c, fc)
        else:
            (b, fb) = (c, fc)
    return 0.5 * (a + b)

def p_lambda(R0: float, lam: float) -> float:
    """
    p_λ = (λ - R0) / (λ - R0/2), valid only for λ > R0.
    """
    if lam <= R0:
        raise ValueError('Require lam > R0.')
    return (lam - R0) / (lam - R0 / 2)

def pgf_poisson_mixture(s: float, R0: float, lam: float) -> float:
    """
    G(s) = pλ * exp((R0/2)(s-1)) + (1 - pλ) * exp(lam*(s-1))
    """
    p = p_lambda(R0, lam)
    return p * np.exp(R0 / 2 * (s - 1.0)) + (1.0 - p) * np.exp(lam * (s - 1.0))

def zero_prob_poisson_mixture(R0: float, lam: float) -> float:
    """
    P(X=0) = pλ * e^{-R0/2} + (1 - pλ) * e^{-lam}
    """
    p = p_lambda(R0, lam)
    return p * np.exp(-(R0 / 2)) + (1.0 - p) * np.exp(-lam)

def extinction_prob_poisson_mixture(R0: float, lam: float, tol=1e-12) -> float:
    """
    Solve q = G(q). If mean <= 1 (here the mean is R0 by construction), return 1.
    Otherwise, find the root in [0,1). Uses bisection on f(q)=G(q)-q.
    """
    if lam <= R0:
        raise ValueError('Require lam > R0.')
    if R0 <= 1.0:
        return 1.0
    f = lambda q: pgf_poisson_mixture(q, R0, lam) - q
    eps = 1e-14
    return _bisection_root(f, a=0.0, b=1.0 - eps, tol=tol)

def pgf_negbin(s: float, R0: float, r: float) -> float:
    """
    G(s) = (1 + (R0/r)*(1 - s))^{-r}
    """
    return (1.0 + R0 / r * (1.0 - s)) ** (-r)

def zero_prob_negbin(R0: float, r: float) -> float:
    """
    P(X=0) = (r / (r + R0))^r
    """
    return (r / (r + R0)) ** r

def extinction_prob_negbin(R0: float, r: float, tol=1e-12) -> float:
    """
    Solve q = G(q) with G from NB. If R0 <= 1, return 1; else root in [0,1).
    """
    if R0 <= 1.0:
        return 1.0
    f = lambda q: pgf_negbin(q, R0, r) - q
    eps = 1e-14
    return _bisection_root(f, a=0.0, b=1.0 - eps, tol=tol)
