"""15 tables for nord-lab. Exact Fraction unless labelled MC (seeded)."""

import math
import random
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nord_lab.core import (  # noqa: E402
    KERNELS, base_population, blind_population, cond_mean_u, delta2,
    delta2_from_a, exact_critical, exact_law, finite_b_pvalue_floor,
    kernel_const, kernel_delta, kernel_exp, kernel_linear,
    late_attenuation, law_moments, law_power, mc_test, moment,
    multiplier_moments, naive_moment, orthogonality_bias,
    score_second_moment, tau_l2, var_u_given_x,
)

KEXP = kernel_exp(3)
NULL = base_population()
ALT = base_population(tau=(F(1),) * 3)
BLIND = blind_population()


def show(title):
    print(f"\n== {title} ==")


def main():
    t0 = time.time()

    show("1. Identification: E[U0|X]=e(1-e)tau, Delta^2 by kernel")
    for name, pop in [("null", NULL), ("tau=1", ALT),
                      ("tau=(0,2,0)", base_population(tau=(F(0), F(2), F(0)))),
                      ("blind (1,-1,1)", BLIND)]:
        print(name, "a=", [str(v) for v in pop.a()],
              {kn: round(float(delta2(pop, kf(3))), 5) for kn, kf in KERNELS.items()})

    show("2. Orthogonality eq.(4): bias = E[h_mu h_e f] exactly, O(s^2)")
    f = (F(1), F(2), F(-1))
    for s in (F(1), F(1, 2), F(1, 4), F(1, 8)):
        h_mu = tuple(s * v for v in (F(1), F(-2), F(1)))
        h_e = tuple(s * v for v in (F(1, 2), F(1), F(-1, 2)))
        lhs, rhs = orthogonality_bias(ALT, h_mu, h_e, f)
        mu = tuple(ALT.mu0()[x] + h_mu[x] for x in range(3))
        naive = naive_moment(ALT, mu, f) - naive_moment(ALT, ALT.mu0(), f)
        print(f"s={s} orth_bias={lhs} ({float(lhs):.5f}) naive_bias={naive} "
              f"({float(naive):.5f}) ratio={float(abs(naive/lhs)):.2f}")

    show("3. One-sided nuisance error is exactly free")
    h = (F(3), F(-1), F(2))
    zero = (F(0),) * 3
    print("mu-only bias", orthogonality_bias(ALT, h, zero, f)[0],
          "| e-only bias", orthogonality_bias(ALT, zero, h, f)[0])

    show("4. Kernel blindness: sign-changing tau, bandwidth sweep")
    for r in (F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(7, 8)):
        print(f"r={r} Delta2={delta2(BLIND, kernel_exp(3, r))} "
              f"({float(delta2(BLIND, kernel_exp(3, r))):.5f})")
    print("const", delta2(BLIND, kernel_const(3)), "linear",
          delta2(BLIND, kernel_linear(3)), "delta", delta2(BLIND, kernel_delta(3)))

    show("5. Overlap attenuation: tau=1 fixed, propensity odds scaled")
    for ov in (F(1, 99), F(1, 9), F(1, 3), F(1), F(3), F(9), F(99)):
        pop = base_population(tau=(F(1),) * 3, overlap=ov)
        diag, d2 = score_second_moment(pop, KEXP)
        print(f"odds x{ov} e={[str(v) for v in pop.e]} Delta2={float(d2):.5f} "
              f"diag E[u^2k]={float(diag):.4f} signal/noise(n=100)="
              f"{float(99 * d2 / diag):.2f}")

    show("6. Null with unequal group variances (sd 1 vs 2)")
    print("Delta2 all kernels:", [delta2(NULL, kf(3)) for kf in KERNELS.values()],
          "Var(U0|X)=", [str(var_u_given_x(NULL, x)) for x in range(3)])

    show("7. Exact law of T_6^2 (oracle): mean = diag + 5*Delta2")
    law_null = exact_law(NULL, 6, KEXP)
    for name, pop, law in [("null", NULL, law_null),
                           ("tau=1", ALT, exact_law(ALT, 6, KEXP))]:
        diag, d2 = score_second_moment(pop, KEXP)
        mean, var = law_moments(law)
        print(name, "E[T2]=", mean, round(float(mean), 4),
              "formula=", diag + 5 * d2, "sd=", round(math.sqrt(float(var)), 4),
              "support=", len(law))

    show("8. Exact size/power at n=6, alpha=0.10 (oracle crit from null law)")
    crit, size = exact_critical(law_null, F(1, 10))
    print("crit T2=", crit, round(float(crit), 4), "exact size=", round(float(size), 4))
    for tau in [(F(1),) * 3, (F(2),) * 3, (F(0), F(2), F(0)), (F(1), F(-1), F(1))]:
        law = exact_law(base_population(tau=tau), 6, KEXP)
        print("tau", [str(v) for v in tau], "power=", round(float(law_power(law, crit)), 4))

    show("9. Same-sample nuisance fits at n=6 under null (exact E[T2])")
    for mode in ("oracle", "pooled-cell", "mu-only-cell", "e-only-cell", "saturated"):
        law = exact_law(NULL, 6, KEXP, mode=mode)
        print(mode, "E[T2]=", law_moments(law)[0],
              round(float(law_moments(law)[0]), 4), "P(T2=0)=",
              round(float(law.get(F(0), F(0))), 4))

    show("10. Multiplier bootstrap moments (exact) + finite-B floor")
    rng = random.Random(3)
    u = [F(rng.randint(-4, 4), 2) for _ in range(8)]
    xs = [rng.randrange(3) for _ in range(8)]
    mean, var = multiplier_moments(u, xs, KEXP)
    print("E*[(T*)^2]=", mean, round(float(mean), 4),
          "Var*=", var, round(float(var), 4))
    for B in (19, 99, 199, 999):
        print(f"B={B} min attainable p={finite_b_pvalue_floor(B)}")

    show("11. MC size/power n=100, 300 reps, B=99 (seed 7)")
    for name, pop in [("null", NULL), ("tau=1", ALT), ("blind", BLIND)]:
        row = {mode: round(mc_test(pop, 100, 300, seed=7, mode=mode, B=99), 3)
               for mode in ("oracle", "cell", "linear", "crossfit", "split")}
        print(name, row)

    show("12. MC separation rate: tau = c/sqrt(n), n=100 vs 400 (cell fit)")
    for n in (100, 400):
        for c in (2, 4, 6, 8):
            pop = base_population(tau=(F(c, 1) / F(int(math.isqrt(n))),) * 3)
            print(f"n={n} c={c} tau={c/math.sqrt(n):.2f} power=",
                  round(mc_test(pop, n, 200, seed=5, mode="cell", B=99), 3))

    show("13. Kernel choice vs alternative shape (Delta2 / diag, n=100 SNR)")
    for name, pop in [("const tau=1", ALT), ("blind", BLIND),
                      ("mid tau=(0,2,0)", base_population(tau=(F(0), F(2), F(0))))]:
        out = {}
        for kn, kf in KERNELS.items():
            diag, d2 = score_second_moment(pop, kf(3))
            out[kn] = round(float(99 * d2 / diag), 2) if diag else 0
        print(name, out)

    show("14. LATE analogue: Delta scales with compliance")
    for comp in (F(1), F(1, 2), F(1, 4), F(1, 10)):
        a = late_attenuation(ALT, (comp,) * 3)
        print(f"compliance={comp} Delta2={delta2_from_a(ALT, a, KEXP)} "
              f"({float(delta2_from_a(ALT, a, KEXP)):.5f})")

    show("15. RD-window analogue: assignment prob -> overlap attenuation")
    for e_rd in (F(1, 2), F(1, 4), F(1, 10), F(1, 20)):
        # symmetric window: e=(e_rd,1/2,1-e_rd) style tilt via overlap odds
        pop = base_population(tau=(F(1),) * 3, overlap=e_rd / (1 - e_rd))
        print(f"tilt odds={e_rd/(1-e_rd)} e={[str(v) for v in pop.e]} "
              f"Delta2={float(delta2(pop, KEXP)):.5f} tau_L2={tau_l2(pop)}")

    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
