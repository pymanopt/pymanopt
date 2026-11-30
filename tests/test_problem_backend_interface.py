import autograd.numpy as anp
import pytest

import pymanopt
from pymanopt.backends.autograd_backend import AutogradBackend
from pymanopt.manifolds import Euclidean, FixedRankEmbedded, Product


class TestProblemBackendInterface:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.m = m = 20
        self.n = n = 10
        self.rank = rank = 3
        self.backend = AutogradBackend()

        A = anp.random.normal(size=(m, n))
        self.manifold = Product([FixedRankEmbedded(m, n, rank), Euclidean(n)])

        @pymanopt.function.autograd(self.manifold)
        def cost(u, s, vt, x):
            return anp.linalg.norm(((u * s) @ vt - A) @ x) ** 2

        self.cost = cost
        self.gradient = self.cost.get_gradient_operator()
        self.hessian = self.cost.get_hessian_operator()

        self.problem = pymanopt.Problem(self.manifold, self.cost)

    def test_cost_function(self):
        (u, s, vt), x = self.manifold.random_point()
        self.cost(u, s, vt, x)

    def test_gradient_operator_shapes(self):
        (u, s, vt), x = self.manifold.random_point()
        gu, gs, gvt, gx = self.gradient(u, s, vt, x)
        assert gu.shape == (self.m, self.rank)
        assert gs.shape == (self.rank,)
        assert gvt.shape == (self.rank, self.n)
        assert gx.shape == (self.n,)

    def test_hessian_operator_shapes(self):
        (u, s, vt), x = self.manifold.random_point()
        (a, b, c), d = self.manifold.random_point()
        hu, hs, hvt, hx = self.hessian(u, s, vt, x, a, b, c, d)
        assert hu.shape == (self.m, self.rank)
        assert hs.shape == (self.rank,)
        assert hvt.shape == (self.rank, self.n)
        assert hx.shape == (self.n,)

    def test_problem_cost(self):
        cost = self.problem.cost
        X = self.manifold.random_point()
        (u, s, vt), x = X
        self.backend.assert_allclose(cost(X), self.cost(u, s, vt, x))

    def test_problem_gradient_operator(self):
        X = self.manifold.random_point()
        (u, s, vt), x = X
        G = self.problem.euclidean_gradient(X)
        (gu, gs, gvt), gx = G
        for ga, gb in zip((gu, gs, gvt, gx), self.gradient(u, s, vt, x)):
            self.backend.assert_allclose(ga, gb)

    def test_problem_hessian_operator(self):
        ehess = self.problem.euclidean_hessian
        X = self.manifold.random_point()
        U = self.manifold.random_point()
        H = ehess(X, U)

        (u, s, vt), x = X
        (a, b, c), d = U

        (hu, hs, hvt), hx = H
        for ha, hb in zip(
            (hu, hs, hvt, hx), self.hessian(u, s, vt, x, a, b, c, d)
        ):
            self.backend.assert_allclose(ha, hb)

    @pytest.mark.parametrize("operator", ["gradient", "hessian"])
    def test_explicit_riemannian_derivative(self, operator):
        # Half the squared Frobenius norm has gradient (X, x) and identity
        # Hessian. The fixed-rank factor represents X by (0, diag(s), 0).
        def cost(u, s, vt, x):
            return (s @ s + x @ x) / 2

        def gradient(u, s, vt, x):
            return anp.zeros_like(u), anp.diag(s), anp.zeros_like(vt.T), x

        def hessian(u, s, vt, x, up, middle, vp, dx):
            return up, middle, vp, dx

        problem = pymanopt.Problem(
            self.manifold,
            cost,
            riemannian_gradient=gradient,
            riemannian_hessian=hessian,
        )
        point = self.manifold.random_point()
        if operator == "gradient":
            (u, s, vt), x = point
            expected = gradient(u, s, vt, x)
            value = problem.riemannian_gradient(point)
        else:
            direction = self.manifold.random_tangent_vector(point)
            (up, middle, vp), dx = direction
            expected = (up, middle, vp, dx)
            value = problem.riemannian_hessian(point, direction)

        (up, middle, vp), dx = -value
        for actual, wanted in zip((up, middle, vp, dx), expected):
            self.backend.assert_allclose(actual, -wanted)
