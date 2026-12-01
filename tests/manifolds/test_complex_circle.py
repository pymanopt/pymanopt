import numpy as np
import numpy.testing as np_testing
import pytest

from pymanopt.backends.numpy_backend import NumpyBackend
from pymanopt.manifolds import ComplexCircle


class TestComplexCircleManifold:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.dimension = 50
        self.manifold = ComplexCircle(self.dimension, backend=NumpyBackend())

    def test_dim(self):
        assert self.manifold.dim == self.dimension

    def test_random_tangent_vector(self):
        manifold = self.manifold
        x = manifold.random_point()
        u = manifold.random_tangent_vector(x)
        # Tangent vectors at z satisfy Re(conj(z_i) u_i) = 0.
        np_testing.assert_allclose(np.real(np.conj(x) * u), 0, atol=1e-12)
        np_testing.assert_allclose(manifold.projection(x, u), u, atol=1e-12)
        np_testing.assert_allclose(manifold.norm(x, u), 1)
