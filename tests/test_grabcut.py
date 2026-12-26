from unittest.mock import Mock

import numpy as np
from sklearn.cluster import KMeans

import grabcut
from utils import Gaussian, GMM


def test_fitted_gaussian_matches_scalar_density_per_pixel():
    pixels = np.array([[0, 2, 4], [1, 5, 2], [7, 3, 1], [2, 2, 6], [3, 7, 8]])
    gaussian = Gaussian()
    gaussian.update_parameters(pixels)

    # The original single-pixel quadratic form, using the fitted covariance.
    covariance = np.cov(pixels, rowvar=False) + np.eye(3) * 1e-7
    inverse = np.linalg.inv(covariance)
    factor = (2 * np.pi) ** 1.5 * np.sqrt(abs(np.linalg.det(covariance)))
    expected = [
        np.exp(-0.5 * np.dot(np.dot(dx, inverse), dx)) / factor
        for dx in pixels - pixels.mean(axis=0)
    ]
    np.testing.assert_allclose(gaussian.compute_probability(pixels), expected)
    np.testing.assert_allclose(gaussian.compute_probability(pixels[0]), expected[0])

    gaussian.set_parameter(np.zeros(3), np.eye(3))
    np.testing.assert_allclose(
        gaussian.compute_probability(pixels), Gaussian().compute_probability(pixels)
    )


def test_unused_clusters_do_not_poison_pixel_probabilities(monkeypatch):
    colors = np.array([[5, 10, 15], [50, 60, 70]], dtype=np.uint8)
    pixels = np.repeat(colors, 8, axis=0)
    labels = np.repeat([1, 0], 8)
    monkeypatch.setattr(KMeans, "fit_predict", lambda self, data: labels)

    model = GMM(5)
    np.testing.assert_array_equal(model.initialize_gmm(pixels), labels)
    np.testing.assert_array_equal(model.weights, [0.5, 0.5, 0, 0, 0])
    np.testing.assert_array_equal(model.get_component(colors), [1, 0])
    assert np.isfinite(model.compute_probability(colors)).all()


def test_rectangle_and_reused_masks_select_whole_pixels(monkeypatch):
    img = np.random.default_rng(7).integers(0, 256, (12, 15, 3), dtype=np.uint8)
    rectangle = np.zeros(img.shape[:2], dtype=bool)
    rectangle[2:10, :11] = True
    partition = rectangle.copy()
    partition[::3, ::2] = False

    samples = []

    def fixed_clusters(self, pixels):
        samples.append(pixels)
        return np.arange(len(pixels)) % self.n_clusters

    monkeypatch.setattr(KMeans, "fit_predict", fixed_clusters)
    graph = Mock()
    graph.get_grid_segments.return_value = partition.ravel()
    nodes = np.arange(partition.size)
    monkeypatch.setattr(grabcut, "create_graph", lambda image: (graph, nodes))

    def run(selected, *args):
        graph.reset_mock()
        samples.clear()
        result, mask = grabcut.grabcut(img, *args)
        np.testing.assert_array_equal(samples[0], img[selected])
        np.testing.assert_array_equal(samples[1], img[~selected])
        terminals = np.array([call.args for call in graph.add_tedge.call_args_list])
        np.testing.assert_array_equal(terminals[:, 0], nodes)
        np.testing.assert_array_equal(terminals[:, 1] == 1e9, ~selected.ravel())
        np.testing.assert_array_equal(terminals[~selected.ravel(), 2], 0)
        assert np.isfinite(terminals).all()
        graph.maxflow.assert_called_once_with()
        assert mask.dtype == np.uint8
        np.testing.assert_array_equal(mask, np.stack([partition] * 3, axis=2))
        np.testing.assert_array_equal(result, img * partition[:, :, None])
        return mask

    # Both endpoints are inclusive, even for a reversed, partially clipped box.
    mask = run(rectangle, (10, 9), (-2, 2))
    run(rectangle, (-2, 2), (10, 9), np.zeros_like(img))
    run(partition, None, None, mask)
    run(partition, None, None, mask[:, :, 0])


def test_smoothness_matches_direct_unique_neighbor_count_and_signed_distances():
    from utils import NEIGHBORHOOD, compute_beta, smoothness_term

    img = np.array([[[255, 0, 0], [1, 50, 0], [8, 10, 30]],
                    [[0, 0, 0], [4, 90, 10], [8, 10, 30]]], dtype=np.uint8)
    distances = {}
    for row, col in np.ndindex(img.shape[:2]):
        for i, (dy, dx) in enumerate(NEIGHBORHOOD):
            if 0 <= row + dy < img.shape[0] and 0 <= col + dx < img.shape[1]:
                d = img[row, col].astype(float) - img[row + dy, col + dx]
                distances[i, row, col] = np.dot(d, d)
    assert len(distances) == 2 * 11
    beta = 0.5 / np.mean(list(distances.values()))
    np.testing.assert_allclose(compute_beta(img), beta)
    energies = smoothness_term(img)
    for (index, row, col), distance in distances.items():
        np.testing.assert_allclose(energies[index][row, col], np.exp(-beta * distance))
    assert sum(np.count_nonzero(e) for e in energies) == 22


def test_single_pixel_and_uniform_color_form_finite_terms(monkeypatch):
    from utils import compute_beta

    img = np.full((2, 3, 3), [2, 50, 240], dtype=np.uint8)
    graph = Mock()
    graph.get_grid_segments.return_value = np.array([True, False, False, False, False, False])
    monkeypatch.setattr(grabcut, "create_graph", lambda image: (graph, np.arange(6)))
    result, mask = grabcut.grabcut(img)
    assert compute_beta(img) == 0.0
    assert np.isfinite([c.args for c in graph.add_tedge.call_args_list]).all()
    edges = [c.args for c in graph.add_edge.call_args_list]
    assert len({tuple(sorted(edge[:2])) for edge in edges}) == len(edges) == 11
    assert all(a == b == grabcut.gamma for _, _, a, b in edges)
    assert mask.shape == result.shape == img.shape
    np.testing.assert_array_equal(result, img * mask)


def test_invalid_mask_never_starts_graph(monkeypatch):
    import pytest
    graph = Mock()
    monkeypatch.setattr(grabcut, "create_graph", graph)
    for mask in [np.ones((2, 3)), np.ones((2, 5)), np.zeros((2, 3))]:
        with pytest.raises(ValueError):
            grabcut.grabcut(np.zeros((2, 3, 3)), None, None, mask)
    graph.assert_not_called()


def test_component_energies_match_scalar_reference():
    from utils import data_term
    from scipy.spatial.distance import mahalanobis

    colors = np.random.default_rng(18).integers(0, 256, (24, 3), dtype=np.uint8)
    gmm = GMM(3)
    labels = np.arange(len(colors)) % 3
    gmm.update_components(colors, labels)
    expected = []
    for index, color in zip(labels, colors):
        g = gmm.gaussians[index]
        dist = mahalanobis(color, g.mean, np.linalg.inv(g.sigma))
        expected.append(-np.log(gmm.weights[index] + 1e-7)
                        + 0.5 * np.log(np.linalg.det(g.sigma) + 1e-7) + 0.5 * dist)
    np.testing.assert_allclose(data_term(labels, gmm, colors), expected)
