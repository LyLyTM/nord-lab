import unittest
from fractions import Fraction as F

from nord_lab.core import (
    KERNELS, base_population, blind_population, cond_mean_u, delta2,
    delta2_from_a, exact_critical, exact_law, finite_b_pvalue_floor,
    kernel_const, kernel_delta, kernel_exp, kernel_linear, late_attenuation,
    law_moments, law_power, mc_test, moment, multiplier_moments,
    naive_moment, orthogonality_bias, score_second_moment,
    statistic_from_counts, tau_l2, var_u_given_x,
)

NULL = base_population()
ALT = base_population(tau=(F(1), F(1), F(1)))
BLIND = blind_population()
KEXP = kernel_exp(3)


class TestIdentification(unittest.TestCase):
    def test_cond_mean_equals_a(self):
        for pop in (NULL, ALT, BLIND, base_population(tau=(F(0), F(2), F(-1)))):
            for x in range(3):
                self.assertEqual(cond_mean_u(pop, x), pop.a()[x])

    def test_null_delta_zero_all_kernels(self):
        for kf in KERNELS.values():
            self.assertEqual(delta2(NULL, kf(3)), 0)

    def test_delta_kernel_positive_iff_tau_nonzero(self):
        for tau in [(F(1), F(0), F(0)), (F(0), F(0), F(-3)), (F(1), F(-1), F(1))]:
            pop = base_population(tau=tau)
            self.assertGreater(delta2(pop, kernel_delta(3)), 0)

    def test_const_kernel_blind(self):
        self.assertEqual(delta2(BLIND, kernel_const(3)), 0)
        self.assertEqual(delta2(BLIND, kernel_linear(3)), 0)
        self.assertEqual(delta2(BLIND, kernel_delta(3)), F(3, 128))
        self.assertEqual(delta2(BLIND, KEXP), F(5, 512))

    def test_bandwidth_blindness_monotone(self):
        # wider kernel (r -> 1) approaches the blind constant kernel
        vals = [delta2(BLIND, kernel_exp(3, r)) for r in (F(1, 4), F(1, 2), F(3, 4))]
        self.assertTrue(vals[0] > vals[1] > vals[2] > 0)

    def test_overlap_attenuation(self):
        strong = base_population(tau=(F(1),) * 3, overlap=F(99))
        weak = base_population(tau=(F(1),) * 3, overlap=F(1, 99))
        self.assertLess(delta2(strong, KEXP), delta2(ALT, KEXP) / 100)
        self.assertLess(delta2(weak, KEXP), delta2(ALT, KEXP) / 100)
        # tau itself is unchanged: attenuation is purely e(1-e)
        self.assertEqual(tau_l2(strong), tau_l2(ALT))

    def test_variance_heterogeneity_null(self):
        # group noise sd 1 vs 2, still Delta = 0 exactly
        self.assertEqual(delta2(NULL, KEXP), 0)
        self.assertEqual([var_u_given_x(NULL, x) for x in range(3)],
                         [F(2, 3), F(5, 8), F(4, 9)])


class TestOrthogonality(unittest.TestCase):
    F3 = (F(1), F(2), F(-1))

    def test_eq4_exact(self):
        for s in (F(1), F(1, 2), F(1, 8)):
            h_mu = tuple(s * v for v in (F(1), F(-2), F(1)))
            h_e = tuple(s * v for v in (F(1, 2), F(1), F(-1, 2)))
            lhs, rhs = orthogonality_bias(ALT, h_mu, h_e, self.F3)
            self.assertEqual(lhs, rhs)
            self.assertEqual(lhs, -7 * s * s / 4)

    def test_one_sided_error_free(self):
        # perturbing only mu or only e changes the moment by exactly 0
        h = (F(3), F(-1), F(2))
        zero = (F(0),) * 3
        self.assertEqual(orthogonality_bias(ALT, h, zero, self.F3)[0], 0)
        self.assertEqual(orthogonality_bias(ALT, zero, h, self.F3)[0], 0)

    def test_naive_first_order(self):
        biases = []
        for s in (F(1), F(1, 2), F(1, 4)):
            h_mu = tuple(s * v for v in (F(1), F(-2), F(1)))
            mu = tuple(ALT.mu0()[x] + h_mu[x] for x in range(3))
            biases.append(naive_moment(ALT, mu, self.F3)
                          - naive_moment(ALT, ALT.mu0(), self.F3))
        self.assertEqual(biases, [F(13, 12), F(13, 24), F(13, 48)])

    def test_moment_oracle_matches_a(self):
        for f in [(F(1),) * 3, self.F3, (F(0), F(1), F(0))]:
            expect = sum(ALT.px[x] * ALT.a()[x] * f[x] for x in range(3))
            self.assertEqual(moment(ALT, ALT.mu0(), ALT.e, f), expect)


class TestExactLaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.law_null = exact_law(NULL, 6, KEXP)

    def test_law_is_distribution(self):
        self.assertEqual(sum(self.law_null.values()), 1)

    def test_mean_matches_formula(self):
        diag, d2 = score_second_moment(NULL, KEXP)
        n = 6
        expect = diag + (n - 1) * d2
        self.assertEqual(law_moments(self.law_null)[0], expect)
        self.assertEqual(expect, F(85, 144))

    def test_mean_alt_formula(self):
        law = exact_law(ALT, 6, KEXP)
        diag, d2 = score_second_moment(ALT, KEXP)
        self.assertEqual(law_moments(law)[0], diag + 5 * d2)

    def test_saturated_fit_kills_statistic(self):
        law = exact_law(ALT, 6, KEXP, mode="saturated")
        self.assertEqual(law, {F(0): F(1)})

    def test_cell_fit_identities(self):
        # pooled-cell, mu-only-cell, e-only-cell give identical laws
        laws = [exact_law(NULL, 6, KEXP, mode=m)
                for m in ("pooled-cell", "mu-only-cell", "e-only-cell")]
        self.assertEqual(laws[0], laws[1])
        self.assertEqual(laws[0], laws[2])
        self.assertLess(law_moments(laws[0])[0], law_moments(self.law_null)[0])

    def test_exact_size_and_power(self):
        crit, size = exact_critical(self.law_null, F(1, 10))
        self.assertLessEqual(size, F(1, 10))
        self.assertGreater(size, F(9, 100))
        law_alt = exact_law(base_population(tau=(F(2),) * 3), 6, KEXP)
        self.assertGreater(law_power(law_alt, crit), F(2, 5))

    def test_interpolate_zero(self):
        counts = tuple([1] * 6 + [0] * 6)
        self.assertEqual(statistic_from_counts(ALT, counts, KEXP, "interpolate"), 0)


class TestBootstrap(unittest.TestCase):
    def test_multiplier_moments(self):
        u = [F(1), F(-1, 2), F(2), F(0)]
        xs = [0, 1, 2, 1]
        mean, var = multiplier_moments(u, xs, KEXP)
        self.assertGreater(mean, 0)
        self.assertGreater(var, 0)
        # constant scores => centred scores vanish => both moments 0
        mean0, var0 = multiplier_moments([F(0)] * 4, xs, KEXP)
        self.assertEqual((mean0, var0), (0, 0))

    def test_finite_b_floor(self):
        self.assertEqual(finite_b_pvalue_floor(99), F(1, 100))
        self.assertEqual(finite_b_pvalue_floor(19), F(1, 20))


class TestCausal(unittest.TestCase):
    def test_late_scaling(self):
        comp = (F(1, 2), F(1, 2), F(1, 2))
        a = late_attenuation(ALT, comp)
        self.assertEqual(delta2_from_a(ALT, a, KEXP), delta2(ALT, KEXP) / 4)

    def test_late_zero_compliance(self):
        a = late_attenuation(ALT, (F(0),) * 3)
        self.assertEqual(delta2_from_a(ALT, a, KEXP), 0)


class TestMC(unittest.TestCase):
    def test_size_oracle(self):
        rate = mc_test(NULL, 100, 200, seed=11, mode="oracle", B=99)
        self.assertTrue(0.01 <= rate <= 0.11)

    def test_power_and_split_loss(self):
        full = mc_test(ALT, 100, 200, seed=12, mode="cell", B=99)
        split = mc_test(ALT, 100, 200, seed=12, mode="split", B=99)
        self.assertGreater(full, 0.7)
        self.assertLess(split, full)


if __name__ == "__main__":
    unittest.main()
