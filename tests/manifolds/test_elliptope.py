import numpy as np
import pytest

from pymanopt.backends.numpy_backend import NumpyBackend
from pymanopt.manifolds import Elliptope


class TestElliptopeManifold:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.n = 50
        self.k = 10
        self.backend = NumpyBackend()
        self.manifold = Elliptope(self.n, self.k, backend=self.backend)

    # def test_dim(self):

    # def test_typical_dist(self):

    # def test_dist(self):

    # def test_inner_product(self):

    def test_projection(self):
        np.random.seed(0)
        Y = self.manifold.random_point()
        Z = np.random.randn(self.n, self.k)
        H = self.manifold.projection(Y, Z)

        # H lies in T_Y Oblique (rows orthogonal to rows of Y)
        self.backend.assert_allclose(np.sum(Y * H, axis=1), 0, atol=1e-12)
        # H is horizontal: Y.T @ H is symmetric
        self.backend.assert_allclose(Y.T @ H, H.T @ Y, atol=1e-12)
        # H is orthogonal to the vertical space {Y @ W : W = -W.T}
        W = np.random.randn(self.k, self.k)
        W = W - W.T
        self.backend.assert_allclose(
            self.manifold.inner_product(Y, H, Y @ W), 0, atol=1e-12
        )
        # Projection is idempotent and residual Z - H is orthogonal to H_Y
        self.backend.assert_allclose(
            self.manifold.projection(Y, H), H, atol=1e-12
        )
        U = self.manifold.random_tangent_vector(Y)
        self.backend.assert_allclose(
            self.manifold.inner_product(Y, Z - H, U), 0, atol=1e-12
        )

    def test_euclidean_to_riemannian_hessian(self):
        np.random.seed(1)
        Y = self.manifold.random_point()
        A = np.random.randn(self.n, self.n)
        A = 0.5 * (A + A.T)

        # f(Y) = 0.5 * tr(A @ Y @ Y.T) => egrad(Y) = A @ Y, ehess(Y)[U] = A @ U
        egrad = A @ Y
        u = self.manifold.random_tangent_vector(Y)
        v = self.manifold.random_tangent_vector(Y)
        hu = self.manifold.euclidean_to_riemannian_hessian(Y, egrad, A @ u, u)
        hv = self.manifold.euclidean_to_riemannian_hessian(Y, egrad, A @ v, v)

        # Riemannian Hessian maps into the horizontal space and is symmetric
        self.backend.assert_allclose(np.sum(Y * hu, axis=1), 0, atol=1e-12)
        self.backend.assert_allclose(Y.T @ hu, hu.T @ Y, atol=1e-12)
        self.backend.assert_allclose(
            self.manifold.inner_product(Y, u, hv),
            self.manifold.inner_product(Y, hu, v),
            atol=1e-12,
        )

    # def test_retraction(self):

    # def test_norm(self):

    # def test_random_point(self):

    # def test_random_tangent_vector(self):

    # def test_transport(self):

    # def test_exp_log_inverse(self):
    # s = self.manifold
    # X = s.random_point()
    # U = s.random_tangent_vector(X)
    # Uexplog = s.exp(X, s.log(X, U))
    # np_testing.assert_array_almost_equal(U, Uexplog)

    # def test_log_exp_inverse(self):
    # s = self.manifold
    # X = s.random_point()
    # U = s.random_tangent_vector(X)
    # Ulogexp = s.log(X, s.exp(X, U))
    # np_testing.assert_array_almost_equal(U, Ulogexp)

    # def test_pair_mean(self):
    # s = self.manifold
    # X = s.random_point()
    # Y = s.random_point()
    # Z = s.pair_mean(X, Y)
    # np_testing.assert_array_almost_equal(s.dist(X, Z), s.dist(Y, Z))
