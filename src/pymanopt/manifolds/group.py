from typing import Literal, Union

import scipy.special

from pymanopt.backends import Backend
from pymanopt.manifolds.manifold import RiemannianSubmanifold
from pymanopt.tools import extend_docstring


class _UnitaryBase(RiemannianSubmanifold):
    def __init__(
        self,
        name: str,
        n: int,
        k: int,
        dimension: int,
        retraction: Literal["qr", "polar"],
        backend: Union[Backend, None] = None,
    ):
        self.n = n
        self.k = k
        super().__init__(name, dimension, backend=backend)

        try:
            self._retraction = getattr(self, f"_retraction_{retraction}")
        except AttributeError as exc:
            raise ValueError(
                f"Invalid retraction type '{retraction}'"
            ) from exc

    def inner_product(self, point, tangent_vector_a, tangent_vector_b):
        return self.backend.tensordot(
            self.backend.conjugate(tangent_vector_a),
            tangent_vector_b,
            self.backend.ndim(tangent_vector_a),
        )

    def norm(self, point, tangent_vector):
        return self.backend.linalg_norm(tangent_vector)

    @property
    def typical_dist(self):
        return self.backend.pi * (self.n * self.k) ** 0.5

    def dist(self, point_a, point_b):
        return self.norm(point_a, self.log(point_a, point_b))

    def projection(self, point, vector):
        return self.backend.skewh(
            self.backend.conjugate_transpose(point) @ vector
        )

    def to_tangent_space(self, point, vector):
        return self.backend.skewh(vector)

    def embedding(self, point, tangent_vector):
        return point @ tangent_vector

    def euclidean_to_riemannian_hessian(
        self, point, euclidean_gradient, euclidean_hessian, tangent_vector
    ):
        Xt = self.backend.conjugate_transpose(point)
        Xtegrad = Xt @ euclidean_gradient
        symXtegrad = self.backend.herm(Xtegrad)
        Xtehess = Xt @ euclidean_hessian
        return self.backend.skewh(Xtehess - tangent_vector @ symXtegrad)

    def retraction(self, point, tangent_vector):
        return self._retraction(point, tangent_vector)

    def _retraction_qr(self, point, tangent_vector):
        return self.backend.linalg_qr(point + point @ tangent_vector)[0]

    def _retraction_polar(self, point, tangent_vector):
        u, _, vt = self.backend.linalg_svd(point + point @ tangent_vector)
        return u @ vt

    def exp(self, point, tangent_vector):
        return point @ self.backend.linalg_expm(tangent_vector)

    def log(self, point_a, point_b):
        return self.backend.skewh(
            self.backend.linalg_logm(
                self.backend.conjugate_transpose(point_a) @ point_b
            )
        )

    def zero_vector(self, point):
        bk = self.backend
        return (
            bk.zeros((self.n, self.n))
            if self.k == 1
            else bk.zeros((self.k, self.n, self.n))
        )

    def transport(self, point_a, point_b, tangent_vector_a):
        return tangent_vector_a

    def pair_mean(self, point_a, point_b):
        return self.exp(point_a, self.log(point_a, point_b) / 2.0)


DOCSTRING_NOTE = """
    Args:
        n: The dimension of the space that elements of the group act on.
        k: The number of elements in the product of groups.
        retraction: The type of retraction to use.
            Possible choices are ``qr`` and ``polar``.

    Note:
        The default QR-based retraction is only a first-order approximation of
        the exponential map.
        Use of an SVD-based second-order retraction can be enabled by setting
        the ``retraction`` argument to "polar".

        The procedure to generate random points on the manifold sampled
        uniformly from the Haar measure is detailed in [Mez2006]_.
"""


@extend_docstring(DOCSTRING_NOTE)
class SpecialOrthogonalGroup(_UnitaryBase):
    r"""The (product) manifold of rotation matrices.

    The special orthgonal group :math:`\SO(n)`.
    Points on the manifold are matrices :math:`\vmQ \in \R^{n
    \times n}` such that each matrix is orthogonal with determinant 1, i.e.,
    :math:`\transp{\vmQ}\vmQ = \vmQ\transp{\vmQ} = \Id_n` and :math:`\det(\vmQ)
    = 1`.
    For ``k > 1``, the class can be used to optimize over the product manifold
    of rotation matrices :math:`\SO(n)^k`.
    In that case points on the manifold are represented as arrays of shape
    ``(k, n, n)``.

    The metric is the usual Euclidean one inherited from the embedding space
    :math:`(\R^{n \times n})^k`.
    As such :math:`\SO(n)^k` forms a Riemannian submanifold.

    The tangent space :math:`\tangent{\vmQ}\SO(n)` at a point :math:`\vmQ` is
    given by :math:`\tangent{\vmQ}\SO(n) = \set{\vmQ \vmOmega \in \R^{n \times
    n} \mid \vmOmega = -\transp{\vmOmega}} = \vmQ \Skew(n)`, where
    :math:`\Skew(n)` denotes the set of skew-symmetric matrices.
    This corresponds to the Lie algebra of :math:`\SO(n)`, a fact which is used
    here to conveniently represent tangent vectors numerically by their
    skew-symmetric factor.
    The method :meth:`embedding` can be used to transform a tangent vector from
    its Lie algebra representation to the embedding space representation.

    The methods :meth:`log`, :meth:`dist` and :meth:`pair_mean` take the
    matrix logarithm of :math:`\transp{\vmQ_a}\vmQ_b`, which has no real
    principal logarithm when that rotation has an eigenvalue :math:`-1`, for
    example a rotation by :math:`\pi` in some plane.
    For such points, the NumPy and Autograd backends return a complex
    logarithm, while the JAX, PyTorch and TensorFlow backends return its real
    part, which is generally wrong: the distance between :math:`\Id_2` and
    :math:`-\Id_2` comes out as 0 instead of :math:`\pi\sqrt{2}`.
    See :meth:`pymanopt.backends.backend.Backend.linalg_logm`.
    """

    def __init__(
        self,
        n: int,
        *,
        k: int = 1,
        retraction: Literal["qr", "polar"] = "qr",
        backend: Union[Backend, None] = None,
    ):
        if k == 1:
            name = f"Special orthogonal group SO({n})"
        elif k > 1:
            name = f"Sphecial orthogonal group SO({n})^{k}"
        else:
            raise ValueError("k must be an integer no less than 1.")
        dimension = int(k * scipy.special.comb(n, 2))
        super().__init__(name, n, k, dimension, retraction, backend=backend)

    def random_point(self):
        bk = self.backend
        n, k = self.n, self.k
        if n == 1:
            point = bk.ones((k, 1, 1))
        else:
            point, _ = bk.linalg_qr(bk.random_normal(size=(k, n, n)))
            dets = bk.linalg_det(point)
            if bk.any(dets < 0.0):
                # Swap the first two columns of matrices where det(point) < 0 to
                # flip the sign of their determinants.
                point = bk.where(
                    bk.reshape(dets, (-1, 1, 1)) < 0.0,
                    bk.concatenate((point[:, :, [1, 0]], point[:, :, 2:]), 2),
                    point,
                )
        return point[0] if k == 1 else point

    def random_tangent_vector(self, point):
        vector = self.backend.skew(
            self.backend.random_normal(
                size=(
                    (self.n, self.n)
                    if self.k == 1
                    else (self.k, self.n, self.n)
                )
            )
        )
        return vector / self.norm(point, vector)


@extend_docstring(DOCSTRING_NOTE)
class UnitaryGroup(_UnitaryBase):
    r"""The (product) manifold of unitary matrices (i.e., the unitary group).

    The unitary group :math:`\U(n)`.
    Points on the manifold are matrices :math:`\vmX \in \C^{n
    \times n}` such that each matrix is unitary, i.e.,
    :math:`\transp{\conj{\vmX}}\vmX = \adj{\vmX}\vmX = \Id_n`.
    For ``k > 1``, the class represents the product manifold
    of unitary matrices :math:`\U(n)^k`.
    In that case points on the manifold are represented as arrays of shape
    ``(k, n, n)``.

    The metric is the usual Euclidean one inherited from the embedding space
    :math:`(\C^{n \times n})^k`, i.e., :math:`\inner{\vmA}{\vmB} =
    \Re\tr(\adj{\vmA}\vmB)`.
    As such :math:`\U(n)^k` forms a Riemannian submanifold.

    The tangent space :math:`\tangent{\vmX}\U(n)` at a point :math:`\vmX` is
    given by :math:`\tangent{\vmX}\U(n) = \set{\vmX \vmOmega \in \C^{n \times
    n} \mid \vmOmega = -\adj{\vmOmega}} = \vmX \adj{\Skew}(n)`, where
    :math:`\adj{\Skew}(n)` denotes the set of skew-Hermitian matrices.
    This corresponds to the Lie algebra of :math:`\U(n)`, a fact which is used
    here to conveniently represent tangent vectors numerically by their
    skew-Hermitian factor.
    The method :meth:`embedding` can be used to convert a tangent vector from
    its Lie algebra representation to the embedding space representation.
    """

    IS_COMPLEX = True

    def __init__(
        self,
        n: int,
        *,
        k: int = 1,
        retraction: Literal["qr", "polar"] = "qr",
        backend: Union[Backend, None] = None,
    ):
        if k == 1:
            name = f"Unitary group U({n})"
        elif k > 1:
            name = f"Unitary group U({n})^{k}"
        else:
            raise ValueError("k must be an integer no less than 1.")
        dimension = int(k * n**2)
        super().__init__(name, n, k, dimension, retraction, backend=backend)

    def random_point(self):
        bk = self.backend
        n, k = self.n, self.k
        if n == 1:
            point = bk.ones((k, 1, 1))
        else:
            point, _ = bk.linalg_qr(bk.random_normal(size=(k, n, n)))
        return point[0] if k == 1 else point

    def random_tangent_vector(self, point):
        bk = self.backend
        n, k = self.n, self.k
        vector = bk.skewh(
            bk.random_normal(size=(n, n) if k == 1 else (k, n, n))
        )
        return vector / self.norm(point, vector)
