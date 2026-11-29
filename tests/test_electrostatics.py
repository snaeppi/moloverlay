import numpy as np
import pytest

from metalrocs import electrostatic_score


def _esp_oracle(query, query_charges, fit, fit_charges):
    amplitude = np.array([
        [15.90600036, 3.9534831, 17.61453176],
        [3.9534831, 5.21580206, 1.91045387],
        [17.61453176, 1.91045387, 238.75820253],
    ])
    decay = np.array([
        [0.02495, 0.04539319, 0.00247124],
        [0.04539319, 0.2513, 0.00258662],
        [0.00247124, 0.00258662, 0.0013],
    ])

    def integral(xyz_a, q_a, xyz_b, q_b):
        distances_sq = np.square(xyz_a[:, None] - xyz_b).sum(axis=-1)
        kernel = (amplitude * np.exp(-distances_sq[..., None, None] * decay)).sum(axis=(-2, -1))
        return q_a @ kernel @ q_b

    aa = integral(query, query_charges, query, query_charges)
    bb = integral(fit, fit_charges, fit, fit_charges)
    ab = integral(query, query_charges, fit, fit_charges)
    return ab / (aa + bb - ab)


def test_fixed_pose_electrostatics_matches_gaussian_integrals():
    query = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 1]], dtype=float)
    query_charges = np.array([0.5, -0.3, -0.2])
    fit = np.array([[0.1, 0, 0], [1, 1.4, 0]], dtype=float)
    fit_charges = np.array([-0.7, 0.7])
    translation = np.array([0.4, -0.25, 0.1])
    transforms = np.stack([np.eye(4), np.eye(4)])
    transforms[1, :3, 3] = translation
    result = electrostatic_score(
        query, query_charges, np.concatenate([query, fit]), np.concatenate([query_charges, fit_charges]),
        fit_offsets=[0, 3, 5], transform=transforms,
    )
    expected = [1, _esp_oracle(query, query_charges, fit + translation, fit_charges)]
    np.testing.assert_allclose(result, expected, atol=2e-6)


def test_signed_and_zero_charge_scores():
    xyz = [[0, 0, 0], [1, 0, 0]]
    q = [0.4, -0.4]
    np.testing.assert_allclose(electrostatic_score(xyz, q, xyz, [-0.4, 0.4]), -1 / 3, atol=1e-6)
    np.testing.assert_array_equal(electrostatic_score(xyz, q, xyz, [0, 0]), [0.0])
    np.testing.assert_array_equal(electrostatic_score(xyz, [0, 0], xyz, [0, 0]), [0.0])
    with pytest.raises(ValueError):
        electrostatic_score(xyz, q, xyz, [0])


def test_nearly_canceling_fields_keep_their_similarity():
    query = np.array([[0, 0, 0], [0.001, 0, 0]])
    fit = query + [0.002, 0, 0]
    charges = np.array([1.0, -1.0])
    expected = _esp_oracle(query, charges, fit, charges)
    np.testing.assert_allclose(electrostatic_score(query, charges, fit, charges), expected, atol=2e-6)
