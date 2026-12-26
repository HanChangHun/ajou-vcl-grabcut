import numpy as np
from sklearn.cluster import KMeans

# Keep the original order of the public smoothness_term result.
NEIGHBORHOOD = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, 1), (1, -1)]
_FORWARD = (0, 2, 4, 5)


class Gaussian:
    def __init__(self, mean=np.zeros((3, 1)), sigma=np.eye(3)):
        self.set_parameter(mean, sigma)

    def compute_probability(self, x):
        # Evaluate the quadratic form separately for each RGB pixel.
        dx = x - np.ravel(self.mean)
        squared_distance = np.sum(np.dot(dx, self.inv_sig) * dx, axis=-1)
        return np.exp(-0.5 * squared_distance) / self.factor

    def update_parameters(self, data):
        # A singleton has no sample covariance. Use the same diagonal
        # regularization as a constant-color cluster, not variance across RGB.
        covariance = np.cov(data, rowvar=False) if len(data) > 1 else np.zeros((3, 3))
        self.set_parameter(np.mean(data, axis=0), covariance)

    def set_parameter(self, mean, sigma):
        self.mean = np.array(mean)
        self.sigma = np.array(sigma) + np.eye(3) * 1e-7
        self.inv_sig = np.linalg.inv(self.sigma)
        self.factor = (2.0 * np.pi)**(3 / 2.0) * (np.fabs(np.linalg.det(self.sigma)))**(0.5)


class GMM:
    def __init__(self, K):
        self.K = K
        self.gaussians = [Gaussian() for _ in range(self.K)]
        self.weights = np.array([1.0 / K] * K)

    def initialize_gmm(self, X):
        if not len(X):
            raise ValueError("A color model requires at least one pixel")
        # Usually a small prefix already contains five different colors.
        count = len(np.unique(X[:64], axis=0))
        if count < self.K and len(X) > 64:
            count = len(np.unique(X, axis=0))
        if count == 1:
            clusters = np.zeros(len(X), dtype=int)
        else:
            clusterer = KMeans(n_clusters=min(self.K, count), max_iter=10, random_state=None)
            clusters = clusterer.fit_predict(X)
        self.update_components(X, clusters)
        return clusters

    def get_component(self, x):
        # Rank log densities so distant colors cannot all underflow to zero.
        components = np.full((x.shape[0], self.K), -np.inf)
        for i, g in enumerate(self.gaussians):
            if self.weights[i] > 0:
                diff = x - np.ravel(g.mean)
                squared = np.sum(np.dot(diff, g.inv_sig) * diff, axis=-1)
                components[:, i] = np.log(self.weights[i]) - np.log(g.factor) - 0.5 * squared
        return np.argmax(components, axis=1)

    def compute_probability(self, x):
        return np.dot(self.weights, [g.compute_probability(x) for g in self.gaussians])

    def update_components(self, X, assignments):
        num_pixels = float(np.sum(assignments != -1))

        for i, distribution in enumerate(self.gaussians):
            members = X[assignments == i]
            if len(members):
                distribution.update_parameters(members)
                self.weights[i] = len(members) / num_pixels
            else:
                distribution.mean = [-1e9, -1e9, -1e9]
                self.weights[i] = 0

    def update_gmm(self, X, means, sigmas, weight):
        for i, gaussian in enumerate(self.gaussians):
            gaussian.set_parameter(means[i], sigmas[i])

        self.weights = weight


def data_term(k, gmm, pixels):
    """Evaluate the historical energy for each component in one batch."""
    energies = np.empty(len(pixels), dtype=float)
    for index, gaussian in enumerate(gmm.gaussians):
        chosen = k == index
        if not np.any(chosen):
            continue
        delta = pixels[chosen] - np.ravel(gaussian.mean)
        squared = np.sum((delta @ gaussian.inv_sig) * delta, axis=-1)
        energies[chosen] = (
            -np.log(gmm.weights[index] + 1e-7)
            + 0.5 * np.log(np.linalg.det(gaussian.sigma) + 1e-7)
            + 0.5 * np.sqrt(np.maximum(squared, 0.0))
        )
    return energies


def _offset_slices(offset):
    # Do not connect a border pixel to the opposite side of the array.
    if offset == 0:
        return slice(None), slice(None)
    if offset < 0:
        return slice(-offset, None), slice(None, offset)
    return slice(None, -offset), slice(offset, None)


def neighbor_pairs():
    """Yield each undirected grid edge once as a pair of array slices."""
    for index in _FORWARD:
        dy, dx = NEIGHBORHOOD[index]
        y, other_y = _offset_slices(dy)
        x, other_x = _offset_slices(dx)
        yield index, (y, x), (other_y, other_x)


def _distance_squares(image):
    # Signed components avoid uint8 wrap-around on decreasing color values.
    colors = np.asarray(image, dtype=np.float64)
    for index, source, target in neighbor_pairs():
        delta = colors[source] - colors[target]
        yield index, source, target, np.sum(delta * delta, axis=-1)


def _beta(distances):
    total = 0.0
    count = 0
    for _, _, _, squared in distances:
        total += squared.sum()
        count += squared.size
    return count / (2.0 * total) if total else 0.0


def compute_beta(img):
    return _beta(_distance_squares(img))


def smoothness_term(img):
    distances = list(_distance_squares(img))
    beta = _beta(distances)
    energies = [np.zeros(img.shape[:2], dtype=float) for _ in NEIGHBORHOOD]
    for index, source, target, squared in distances:
        weight = np.exp(-beta * squared)
        dy, dx = NEIGHBORHOOD[index]
        opposite = NEIGHBORHOOD.index((-dy, -dx))
        energies[index][source] = weight
        energies[opposite][target] = weight
    return energies


def create_graph(img):
    import maxflow

    num_neighbors = 8

    num_nodes = img.shape[0] * img.shape[1] + 2
    num_edges = img.shape[0] * img.shape[1] * num_neighbors

    g = maxflow.Graph[float](num_nodes, num_edges)

    nodes = g.add_nodes(num_nodes - 2)

    return g, nodes


def show(img):
    import cv2

    cv2.imshow("title", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def show_mask(img):
    show(img.astype(np.float32))
