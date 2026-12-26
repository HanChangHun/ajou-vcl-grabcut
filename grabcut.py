import numpy as np
from utils import GMM, NEIGHBORHOOD, create_graph, data_term, neighbor_pairs, smoothness_term

gamma = 50


def _initial_alpha(shape, p1, p2, mask):
    """Keep one label per pixel, including when reusing the three-channel result."""
    if mask is not None:
        if (mask.ndim not in (2, 3) or mask.shape[:2] != shape
                or (mask.ndim == 3 and mask.shape[2] not in (1, 3))):
            raise ValueError("Mask dimensions must match the image")
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if mask.any():
            return mask.astype(bool, copy=False)

    if p1 is None or p2 is None:
        raise ValueError("Select a rectangle or supply a nonempty mask")
    x_min, x_max = sorted((p1[0], p2[0]))
    y_min, y_max = sorted((p1[1], p2[1]))
    rows, cols = np.ogrid[:shape[0], :shape[1]]
    return (cols >= x_min) & (cols <= x_max) & (rows >= y_min) & (rows <= y_max)


def _class_data_term(img, pixels, selected):
    gmm = GMM(5)
    gmm.initialize_gmm(img[selected])
    components = gmm.get_component(pixels).reshape(selected.shape)
    gmm.update_components(img, np.where(selected, components, -1.0))
    return data_term(gmm.get_component(pixels), gmm, pixels)


def grabcut(img, p1=(0, 0), p2=(0, 0), mask=None):
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError("GrabCut expects a three-channel image")
    height, width, channels = img.shape
    pixels = img.reshape(height * width, channels).astype(np.uint8)
    alpha = _initial_alpha((height, width), p1, p2, mask)
    if not alpha.any() or alpha.all():
        raise ValueError("The selection must leave both foreground and background samples")
    fg_data = _class_data_term(img, pixels, alpha)
    bg_data = _class_data_term(img, pixels, ~alpha)

    graph, nodes = create_graph(img)
    for index, selected in enumerate(alpha.flat):
        if selected:
            graph.add_tedge(index, fg_data[index], bg_data[index])
        else:
            graph.add_tedge(index, 1e9, 0)

    smoothness_energies = smoothness_term(img)

    grid = np.asarray(nodes).reshape(height, width)
    for index, source, target in neighbor_pairs():
        weights = gamma * smoothness_energies[index][source]
        for start, end, weight in zip(grid[source].flat, grid[target].flat, weights.flat):
            graph.add_edge(start, end, weight, weight)

    graph.maxflow()
    partition = graph.get_grid_segments(nodes)
    alpha = partition.reshape(height, width)
    mask_alpha = np.repeat(alpha[:, :, None].astype(np.uint8), 3, axis=2)

    return (img * mask_alpha), mask_alpha
