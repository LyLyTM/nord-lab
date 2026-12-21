"""Exact finite-population analogue of Neyman-orthogonal kernel tests
for equality of regression functions (NORD).

Reference: Ao Sun and Paromita Dubey, "Neyman-Orthogonal Kernel Tests
for Equality of Regression Functions with Implications for Causal
Inference", arXiv:2612.25940 (submitted 16 Dec 2026).

The covariate takes finitely many values x in {0, ..., K-1} with rational
pooled probabilities p_x.  D in {0,1} is population membership with
propensity e(x) = P(D=1|X=x); m_d(x) = E[Y|X=x,D=d]; the noise
eps = Y - m_D(X) has a finite rational distribution that may differ by
group.  Everything at population level is exact ``fractions.Fraction``
arithmetic:

* pseudo-residual U(W,mu,e) = (Y-mu(X))(D-e(X))            (paper eq. 2)
* E[U0|X=x] = e(x)(1-e(x)) tau(x), tau = m1-m0             (paper eq. 3)
* orthogonality: E[{U(mu0+h_mu,e0+h_e)-U0} f] = E[h_mu h_e f]
  exactly -- first-order terms vanish identically          (paper eq. 4)
* discrepancy Delta^2 = sum_{x,x'} p_x p_x' a(x) a(x') k(x,x'),
  a(x) = e(x)(1-e(x)) tau(x)                               (paper eq. 5)
* statistic T_n^2 = u' K u / n                             (paper Sec. 2.3)
* multiplier bootstrap second moment in closed form.

Finite-sample distributions of T_n^2 for small n are obtained by exact
enumeration of multinomial type counts.  Larger-n size/power uses
seeded Monte Carlo with a 3-point feature map (Cholesky of the kernel
matrix), clearly labelled as simulation.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from fractions import Fraction

F = Fraction


# ---------------------------------------------------------------- population


@dataclass(frozen=True)
class Population:
    """Finite covariate support with rational everything.

    px: pooled P(X=x); e: propensity; m0, m1: group regressions;
    eps[d]: tuple of (value, prob) noise laws for group d (mean zero).
    """

    px: tuple
    e: tuple
    m0: tuple
    m1: tuple
    eps: tuple  # (eps0, eps1)

    def __post_init__(self):
        k = len(self.px)
        assert all(len(v) == k for v in (self.e, self.m0, self.m1))
        assert sum(self.px) == 1 and all(p > 0 for p in self.px)
        assert all(0 < v < 1 for v in self.e)
        for d in (0, 1):
            assert sum(p for _, p in self.eps[d]) == 1
            assert sum(v * p for v, p in self.eps[d]) == 0

    @property
    def k(self):
        return len(self.px)

    def tau(self):
        return tuple(self.m1[x] - self.m0[x] for x in range(self.k))

    def mu0(self):
        return tuple(
            self.m0[x] + self.e[x] * (self.m1[x] - self.m0[x])
            for x in range(self.k)
        )

    def a(self):
        """a(x) = e(x)(1-e(x)) tau(x) = E[U0|X=x]."""
        return tuple(
            self.e[x] * (1 - self.e[x]) * (self.m1[x] - self.m0[x])
            for x in range(self.k)
        )

    def types(self):
        """All (x, d, eps_value) types with exact probabilities."""
        out = []
        for x in range(self.k):
            for d in (0, 1):
                pd = self.e[x] if d else 1 - self.e[x]
                for val, pr in self.eps[d]:
                    out.append((x, d, val, self.px[x] * pd * pr))
        return out

    def y_of(self, x, d, eps_val):
        return (self.m1[x] if d else self.m0[x]) + eps_val


def _eps(scale):
    """Two-point mean-zero noise +-scale."""
    return ((-scale, F(1, 2)), (scale, F(1, 2)))


def base_population(tau=(F(0), F(0), F(0)), overlap=F(1)):
    """X in {0,1,2}, px=(1/4,1/2,1/4), e tilted by `overlap` odds,
    m0=(0,1,2), noise sd 1 in group 0 and 2 in group 1 (different
    conditional variances, allowed under the paper's null)."""
    px = (F(1, 4), F(1, 2), F(1, 4))
    base_e = (F(1, 3), F(1, 2), F(2, 3))
    e = []
    for v in base_e:
        odds = v / (1 - v) * overlap
        e.append(odds / (1 + odds))
    m0 = (F(0), F(1), F(2))
    m1 = tuple(m0[x] + tau[x] for x in range(3))
    return Population(px, tuple(e), m0, m1, (_eps(F(1)), _eps(F(2))))


def sign_changing_population():
    """tau = (2,-1,2) with px=(1/4,1/2,1/4), e=1/2: a=(1/2,-1/4,1/2),
    p-weighted mean of a is exactly 1/8 - 1/8 + 1/8 = 1/8... see
    ``blind_population`` for an exactly mean-zero contrast."""
    px = (F(1, 4), F(1, 2), F(1, 4))
    e = (F(1, 2),) * 3
    m0 = (F(0), F(1), F(2))
    tau = (F(2), F(-1), F(2))
    m1 = tuple(m0[x] + tau[x] for x in range(3))
    return Population(px, e, m0, m1, (_eps(F(1)), _eps(F(1))))


def blind_population():
    """tau=(1,-1,1), px=(1/4,1/2,1/4), e=1/2 => a=(1/4,-1/4,1/4) and
    E[a(X)] = 1/16-1/8+1/16 = 0 exactly: the constant kernel (scalar
    GCM moment) is blind, the delta kernel is not."""
    px = (F(1, 4), F(1, 2), F(1, 4))
    e = (F(1, 2),) * 3
    m0 = (F(0), F(1), F(2))
    tau = (F(1), F(-1), F(1))
    m1 = tuple(m0[x] + tau[x] for x in range(3))
    return Population(px, e, m0, m1, (_eps(F(1)), _eps(F(1))))


# ------------------------------------------------------------------- kernels


def kernel_delta(k):
    return tuple(tuple(F(1) if i == j else F(0) for j in range(k)) for i in range(k))


def kernel_const(k):
    return tuple(tuple(F(1) for _ in range(k)) for _ in range(k))


def kernel_linear(k):
    return tuple(tuple(F(1 + i * j) for j in range(k)) for i in range(k))


def kernel_exp(k, r=F(1, 2)):
    """k(x,x') = r^|x-x'| (Laplace-type, strictly PD for 0<r<1)."""
    return tuple(tuple(r ** abs(i - j) for j in range(k)) for i in range(k))


KERNELS = {
    "delta": kernel_delta,
    "const": kernel_const,
    "linear": kernel_linear,
    "exp(1/2)": lambda k: kernel_exp(k, F(1, 2)),
    "exp(1/4)": lambda k: kernel_exp(k, F(1, 4)),
    "exp(3/4)": lambda k: kernel_exp(k, F(3, 4)),
}


def delta2(pop, K):
    """Delta(P)^2 = ||E[a(X) Phi(X)]||^2 exactly (paper eq. 5)."""
    a = pop.a()
    return sum(
        pop.px[x] * pop.px[y] * a[x] * a[y] * K[x][y]
        for x in range(pop.k)
        for y in range(pop.k)
    )


def tau_l2(pop):
    return sum(pop.px[x] * t * t for x, t in enumerate(pop.tau()))


# ------------------------------------------------------- moments / orthogonality


def moment(pop, mu, e, f):
    """E[U(W,mu,e) f(X)] by exact enumeration over types."""
    tot = F(0)
    for x, d, eps_val, pr in pop.types():
        y = pop.y_of(x, d, eps_val)
        tot += pr * (y - mu[x]) * (d - e[x]) * f[x]
    return tot


def cond_mean_u(pop, x):
    """E[U0|X=x] by enumeration (should equal a(x))."""
    mu, e = pop.mu0(), pop.e
    tot = F(0)
    for d in (0, 1):
        pd = e[x] if d else 1 - e[x]
        for val, pr in pop.eps[d]:
            y = pop.y_of(x, d, val)
            tot += pd * pr * (y - mu[x]) * (d - e[x])
    return tot


def orthogonality_bias(pop, h_mu, h_e, f):
    """E[{U(mu0+h_mu, e0+h_e)-U0} f] minus E[h_mu h_e f]; exactly 0."""
    mu0, e0 = pop.mu0(), pop.e
    mu = tuple(mu0[x] + h_mu[x] for x in range(pop.k))
    e = tuple(e0[x] + h_e[x] for x in range(pop.k))
    lhs = moment(pop, mu, e, f) - moment(pop, mu0, e0, f)
    rhs = sum(pop.px[x] * h_mu[x] * h_e[x] * f[x] for x in range(pop.k))
    return lhs, rhs


def naive_moment(pop, mu, f):
    """Non-orthogonal competitor: E[(Y-mu(X)) * D * f(X)]-style plug-in
    contrast moment E[(Y-mu(X))(D) f]; its bias is first order in h_mu."""
    tot = F(0)
    for x, d, eps_val, pr in pop.types():
        y = pop.y_of(x, d, eps_val)
        tot += pr * (y - mu[x]) * d * f[x]
    return tot


def var_u_given_x(pop, x):
    mu, e = pop.mu0(), pop.e
    mean = cond_mean_u(pop, x)
    tot = F(0)
    for d in (0, 1):
        pd = e[x] if d else 1 - e[x]
        for val, pr in pop.eps[d]:
            y = pop.y_of(x, d, val)
            u = (y - mu[x]) * (d - e[x])
            tot += pd * pr * u * u
    return tot - mean * mean


def score_second_moment(pop, K):
    """E[T_n^2] under oracle nuisances = E[u^2 k(X,X)] + (n-1) Delta^2
    -- returned as (diag_term, delta2) pair."""
    mu, e = pop.mu0(), pop.e
    diag = F(0)
    for x, d, eps_val, pr in pop.types():
        y = pop.y_of(x, d, eps_val)
        u = (y - mu[x]) * (d - e[x])
        diag += pr * u * u * K[x][x]
    return diag, delta2(pop, K)


# ------------------------------------------------- exact finite-sample law


def _compositions(n, m):
    """All count vectors of n into m bins."""
    if m == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _compositions(n - first, m - 1):
            yield (first,) + rest


def _multinomial_prob(counts, probs, n):
    p = F(math.factorial(n))
    for c, pr in zip(counts, probs):
        if c:
            p = p * pr ** c / math.factorial(c)
    return p


def statistic_from_counts(pop, counts, K, mode="oracle"):
    """T_n^2 = u' K u / n from type counts.

    mode: 'oracle' true nuisances; 'pooled-cell' mu_hat(x), e_hat(x)
    cell means (same-sample); 'saturated' mu_hat(x,d) cell means, which
    makes every pseudo-residual exactly 0 when both groups appear in a
    cell... in fact U_i = (Y_i - mean of its (x,d) cell)(D_i-e_hat):
    not identically zero unless cells are singletons.  'saturated-e'
    additionally fits e within (x) exactly -- still not zero.  The
    truly degenerate fit is interpolating mu_hat(X_i,D_i)=Y_i per
    observation ('interpolate'), included as the overfit limit.
    """
    types = pop.types()
    n = sum(counts)
    if mode == "interpolate":
        return F(0)
    # per-cell aggregates
    cell_n = [0] * pop.k
    cell_y = [F(0)] * pop.k
    cell_d = [0] * pop.k
    cell_yd = [[0, F(0)], [0, F(0)]]  # unused placeholder shape guard
    xd_n = {}
    xd_y = {}
    obs = []
    for (x, d, eps_val, _), c in zip(types, counts):
        if not c:
            continue
        y = pop.y_of(x, d, eps_val)
        obs.append((x, d, y, c))
        cell_n[x] += c
        cell_y[x] += c * y
        cell_d[x] += c * d
        xd_n[(x, d)] = xd_n.get((x, d), 0) + c
        xd_y[(x, d)] = xd_y.get((x, d), F(0)) + c * y
    mu0, e0 = pop.mu0(), pop.e
    s = [F(0)] * pop.k  # S_x = sum of u_i over cell x
    for x, d, y, c in obs:
        if mode == "oracle":
            mu, e = mu0[x], e0[x]
        elif mode == "pooled-cell":
            mu = cell_y[x] / cell_n[x]
            e = F(cell_d[x], cell_n[x])
        elif mode == "saturated":
            mu = xd_y[(x, d)] / xd_n[(x, d)]
            e = F(cell_d[x], cell_n[x])
        elif mode == "mu-only-cell":
            mu = cell_y[x] / cell_n[x]
            e = e0[x]
        elif mode == "e-only-cell":
            mu = mu0[x]
            e = F(cell_d[x], cell_n[x])
        else:
            raise ValueError(mode)
        s[x] += c * (y - mu) * (d - e)
    return sum(s[x] * s[y] * K[x][y] for x in range(pop.k) for y in range(pop.k)) / n


def exact_law(pop, n, K, mode="oracle"):
    """Exact distribution of T_n^2: dict value -> probability (Fraction)."""
    types = pop.types()
    probs = [t[3] for t in types]
    law = {}
    for counts in _compositions(n, len(types)):
        p = _multinomial_prob(counts, probs, n)
        if p == 0:
            continue
        v = statistic_from_counts(pop, counts, K, mode)
        law[v] = law.get(v, F(0)) + p
    return law


def law_moments(law):
    mean = sum(v * p for v, p in law.items())
    var = sum(p * (v - mean) ** 2 for v, p in law.items())
    return mean, var


def exact_critical(law, alpha):
    """Smallest c with P(T^2 > c) <= alpha; returns (c, exact size)."""
    items = sorted(law.items())
    tail = F(1)
    for v, p in items:
        tail -= p  # P(T^2 > v)
        if tail <= alpha:
            return v, tail
    return items[-1][0], F(0)


def law_power(law, crit):
    return sum(p for v, p in law.items() if v > crit)


# ------------------------------------------------------- multiplier bootstrap


def multiplier_moments(u_list, x_list, K):
    """Exact conditional moments of (T_n^*)^2 given fitted scores.

    E*[(T*)^2] = (1/n) sum_i ||Z_i - Ghat||^2 with Z_i = u_i Phi(x_i);
    Var* of a Gaussian quadratic form: 2 * sum of squared eigenvalues
    of the covariance operator / ... computed via the Gram matrix:
    (T*)^2 = xi' A xi with A = (1/n) M' M form; we return E and Var
    using A_ij = (1/n)(u_i - ubar_x?) -- here the centred scores are
    w_i = Z_i - Ghat, A_ij = <w_i,w_j>/n, E = tr A, Var = 2 tr A^2.
    Inputs are Fractions; returns Fractions.
    """
    n = len(u_list)
    # Ghat as coefficients on Phi(x): g_x = (1/n) sum_{i:x_i=x} u_i
    kmax = max(x_list) + 1
    g = [F(0)] * kmax
    for u, x in zip(u_list, x_list):
        g[x] += u / n
    # <w_i, w_j> = u_i u_j k(xi,xj) - u_i <Phi(xi),G> - u_j <Phi(xj),G> + ||G||^2
    phi_g = [sum(g[y] * K[x][y] for y in range(kmax)) for x in range(kmax)]
    g_norm2 = sum(g[x] * phi_g[x] for x in range(kmax))
    A = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            A[i][j] = (
                u_list[i] * u_list[j] * K[x_list[i]][x_list[j]]
                - u_list[i] * phi_g[x_list[i]]
                - u_list[j] * phi_g[x_list[j]]
                + g_norm2
            ) / n
    tr = sum(A[i][i] for i in range(n))
    tr2 = sum(A[i][j] * A[j][i] for i in range(n) for j in range(n))
    return tr, 2 * tr2


def finite_b_pvalue_floor(B):
    """Smallest attainable finite-B p-value (paper eq. 9): 1/(B+1)."""
    return F(1, B + 1)


# ------------------------------------------------------------------- causal


def late_attenuation(pop, compliance):
    """With instrument Z as population indicator, m1-m0 w.r.t. Z equals
    compliance(x) * LATE(x) under exclusion+monotonicity (always/never
    takers cancel), so a_LATE(x) = e(1-e) * compliance * LATE: Delta
    scales linearly in compliance.  Returns a-vector for LATE=tau."""
    return tuple(
        pop.e[x] * (1 - pop.e[x]) * compliance[x] * pop.tau()[x]
        for x in range(pop.k)
    )


def delta2_from_a(pop, a, K):
    return sum(
        pop.px[x] * pop.px[y] * a[x] * a[y] * K[x][y]
        for x in range(pop.k)
        for y in range(pop.k)
    )


# ------------------------------------------------------------- Monte Carlo


def _cholesky(Kf):
    n = len(Kf)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = Kf[i][j] - sum(L[i][t] * L[j][t] for t in range(j))
            L[i][j] = math.sqrt(s) if i == j else s / L[j][j]
    return L


def mc_test(pop, n, reps, seed, mode="oracle", B=199, alpha=0.05,
            misspec=False):
    """Seeded MC size/power of the multiplier-bootstrap test.

    Nuisance modes: 'oracle' true mu,e; 'cell' same-sample cell means;
    'crossfit' 2-fold cell means; 'split' fit on half, test on half;
    'linear' OLS of Y on (1,x) and D on (1,x) same-sample (misspecified
    when mu0/e0 are nonlinear in x -- here they are, mildly).
    Feature map: rows of Cholesky factor of K=exp(1/2) kernel.
    """
    rng = random.Random(seed)
    K = kernel_exp(pop.k, F(1, 2))
    L = _cholesky([[float(K[i][j]) for j in range(pop.k)] for i in range(pop.k)])
    phi = [tuple(L[x][j] for j in range(pop.k)) for x in range(pop.k)]
    px = [float(p) for p in pop.px]
    cum = list(itertools.accumulate(px))
    mu0 = [float(v) for v in pop.mu0()]
    e0 = [float(v) for v in pop.e]
    m = [[float(pop.m0[x]), float(pop.m1[x])] for x in range(pop.k)]
    eps_sd = [float(pop.eps[d][1][0]) for d in (0, 1)]  # +-sd two-point

    def draw(nn):
        obs = []
        for _ in range(nn):
            r = rng.random()
            x = next(i for i, c in enumerate(cum) if r < c)
            d = 1 if rng.random() < e0[x] else 0
            eps = eps_sd[d] if rng.random() < 0.5 else -eps_sd[d]
            obs.append((x, d, m[x][d] + eps))
        return obs

    def fit_cell(obs):
        mu = list(mu0)
        e = list(e0)
        for x in range(pop.k):
            cell = [o for o in obs if o[0] == x]
            if cell:
                mu[x] = sum(o[2] for o in cell) / len(cell)
                e[x] = min(0.99, max(0.01, sum(o[1] for o in cell) / len(cell)))
        return mu, e

    def fit_linear(obs):
        # OLS on (1, x)
        nn = len(obs)
        sx = sum(o[0] for o in obs)
        sxx = sum(o[0] ** 2 for o in obs)
        det = nn * sxx - sx * sx
        out = []
        for idx in (2, 1):
            sy = sum(o[idx] for o in obs)
            sxy = sum(o[0] * o[idx] for o in obs)
            b = (nn * sxy - sx * sy) / det
            a0 = (sy - b * sx) / nn
            out.append([a0 + b * x for x in range(pop.k)])
        mu, e = out
        e = [min(0.99, max(0.01, v)) for v in e]
        return mu, e

    def statistic(obs, mu, e):
        nn = len(obs)
        z = []
        g = [0.0] * pop.k
        for x, d, y in obs:
            u = (y - mu[x]) * (d - e[x])
            zi = tuple(u * phi[x][j] for j in range(pop.k))
            z.append(zi)
            for j in range(pop.k):
                g[j] += zi[j] / nn
        t2 = nn * sum(v * v for v in g)
        return math.sqrt(t2), z, g

    rejects = 0
    for _ in range(reps):
        if mode == "oracle":
            obs = draw(n)
            mu, e = mu0, e0
            t, z, g = statistic(obs, mu, e)
        elif mode == "cell":
            obs = draw(n)
            mu, e = fit_cell(obs)
            t, z, g = statistic(obs, mu, e)
        elif mode == "linear":
            obs = draw(n)
            mu, e = fit_linear(obs)
            t, z, g = statistic(obs, mu, e)
        elif mode == "crossfit":
            obs = draw(n)
            half = n // 2
            mu_a, e_a = fit_cell(obs[:half])
            mu_b, e_b = fit_cell(obs[half:])
            # scores: first half scored with fold-B fit and vice versa
            z = []
            g = [0.0] * pop.k
            for i, (x, d, y) in enumerate(obs):
                mu, e = (mu_b, e_b) if i < half else (mu_a, e_a)
                u = (y - mu[x]) * (d - e[x])
                zi = tuple(u * phi[x][j] for j in range(pop.k))
                z.append(zi)
                for j in range(pop.k):
                    g[j] += zi[j] / n
            t = math.sqrt(n * sum(v * v for v in g))
        elif mode == "split":
            train = draw(n // 2)
            obs = draw(n - n // 2)
            mu, e = fit_cell(train)
            t, z, g = statistic(obs, mu, e)
            n_eff = len(obs)
        else:
            raise ValueError(mode)
        nn = len(z)
        exceed = 0
        for _b in range(B):
            acc = [0.0] * pop.k
            for zi in z:
                xi = rng.gauss(0.0, 1.0)
                for j in range(pop.k):
                    acc[j] += xi * (zi[j] - g[j])
            t_star = math.sqrt(sum(v * v for v in acc) / nn)
            if t_star >= t:
                exceed += 1
        p_hat = (1 + exceed) / (B + 1)
        if p_hat <= alpha:
            rejects += 1
    return rejects / reps
