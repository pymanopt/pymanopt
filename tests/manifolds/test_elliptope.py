import numpy as np
import numpy.testing as np_testing
import pytest

from pymanopt.backends.numpy_backend import NumpyBackend
from pymanopt.manifolds import Elliptope


class TestElliptopeManifold:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.n = n = 50
        self.k = k = 10
        self.manifold = Elliptope(n, k, backend=NumpyBackend())

    # def test_dim(self):

    # def test_typical_dist(self):

    # def test_dist(self):

    # def test_inner_product(self):

    def _assert_horizontal_tangent(self, point, vector):
        np_testing.assert_allclose(
            np.sum(point * vector, axis=1), 0, atol=1e-10
        )
        # Orthogonal to the vertical space {point @ Omega : Omega skew}.
        point_t_vector = point.T @ vector
        np_testing.assert_allclose(
            point_t_vector, point_t_vector.T, atol=1e-10
        )

    def test_projection(self):
        manifold = self.manifold
        x = manifold.random_point()
        u = manifold.projection(x, np.random.normal(size=x.shape))
        self._assert_horizontal_tangent(x, u)
        np_testing.assert_allclose(manifold.projection(x, u), u, atol=1e-10)
        # Vertical directions are projected to zero.
        omega = np.random.normal(size=(self.k, self.k))
        np_testing.assert_allclose(
            manifold.projection(x, x @ (omega - omega.T)), 0, atol=1e-10
        )

    def test_random_tangent_vector(self):
        manifold = self.manifold
        x = manifold.random_point()
        u = manifold.random_tangent_vector(x)
        self._assert_horizontal_tangent(x, u)
        np_testing.assert_allclose(manifold.norm(x, u), 1)

    def test_euclidean_to_riemannian_hessian_is_symmetric(self):
        manifold = self.manifold
        x = manifold.random_point()
        u = manifold.random_tangent_vector(x)
        v = manifold.random_tangent_vector(x)
        # Cost tr(Y^T C Y) is invariant under Y -> Y Q with Q orthogonal.
        c = np.random.normal(size=(self.n, self.n))
        c = c + c.T
        egrad = 2 * c @ x
        hess_u = manifold.euclidean_to_riemannian_hessian(
            x, egrad, 2 * c @ u, u
        )
        hess_v = manifold.euclidean_to_riemannian_hessian(
            x, egrad, 2 * c @ v, v
        )
        self._assert_horizontal_tangent(x, hess_u)
        np_testing.assert_allclose(
            manifold.inner_product(x, hess_u, v),
            manifold.inner_product(x, u, hess_v),
        )

    # def test_euclidean_to_riemannian_hessian(self):

    # def test_retraction(self):

    # def test_norm(self):

    # def test_random_point(self):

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
