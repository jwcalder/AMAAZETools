import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def load_mesh_segmentation_module(monkeypatch, graphlearning):
    package = types.ModuleType("amaazetools")
    package.__path__ = [str(REPOSITORY_ROOT / "amaazetools")]
    monkeypatch.setitem(sys.modules, "amaazetools", package)
    monkeypatch.setitem(
        sys.modules,
        "amaazetools.edge_detection",
        types.ModuleType("amaazetools.edge_detection"),
    )

    monkeypatch.setitem(sys.modules, "graphlearning", graphlearning)

    module_name = "amaazetools._mesh_segmentation_test_module"
    module_path = REPOSITORY_ROOT / "amaazetools" / "mesh_segmentation.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def load_mesh_segmentation(monkeypatch):
    graphlearning = types.ModuleType("graphlearning")
    graphlearning.ssl = types.SimpleNamespace()
    module = load_mesh_segmentation_module(monkeypatch, graphlearning)
    return module, graphlearning


def test_poisson2_falls_back_to_current_graphlearning_api(load_mesh_segmentation):
    module, graphlearning = load_mesh_segmentation
    graph = object()
    train_indices = np.array([0, 2])
    train_labels = np.array([0, 1])
    scores = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    calls = {}

    class PoissonModel:
        def fit(self, indices, labels):
            calls["fit"] = (indices, labels)
            return scores

    def create_poisson_model(weight_matrix, solver, min_iter):
        calls["model"] = (weight_matrix, solver, min_iter)
        return PoissonModel()

    graphlearning.ssl.poisson = create_poisson_model

    result = module._poisson_scores(
        graph, train_indices, train_labels, algorithm="poisson2"
    )

    assert calls["model"] == (graph, "gradient_descent", 1000)
    assert calls["fit"] == (train_indices, train_labels)
    np.testing.assert_array_equal(result, scores.T)


def test_poisson2_keeps_legacy_api_when_available(load_mesh_segmentation):
    module, graphlearning = load_mesh_segmentation
    graph = object()
    indices = np.array([1])
    labels = np.array([0])
    expected_scores = np.array([[1.0, 2.0]])
    calls = []

    def legacy_poisson2(weight_matrix, train_indices, train_labels, min_iter, solver):
        calls.append((weight_matrix, train_indices, train_labels, min_iter, solver))
        return expected_scores, None

    graphlearning.poisson2 = legacy_poisson2

    result = module._poisson_scores(graph, indices, labels, algorithm="poisson2")

    assert calls == [(graph, indices, labels, 1000, "")]
    np.testing.assert_array_equal(result, expected_scores)


def test_poisson_kmeans_uses_modern_scores_without_shape_changes(
    load_mesh_segmentation,
):
    module, graphlearning = load_mesh_segmentation
    scores = np.array(
        [[3.0, 0.0], [2.0, 1.0], [0.0, 2.0], [0.0, 3.0]]
    )
    calls = []

    class PoissonModel:
        def fit(self, indices, labels):
            calls.append((indices, labels))
            return scores

    graphlearning.ssl.poisson = lambda *args, **kwargs: PoissonModel()
    module.poisson_median = lambda *args, **kwargs: np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    )

    result = module.poisson_kmeans(
        np.eye(4), 2, ind=np.array([0, 2]), algorithm="poisson2"
    )

    assert result[0].shape == (4, 2)
    assert len(calls) == 1


def test_poisson_median_uses_modern_graphlearning_utilities(
    load_mesh_segmentation,
):
    module, graphlearning = load_mesh_segmentation
    graphlearning.utils = types.SimpleNamespace(
        labels_to_onehot=lambda labels: np.eye(2)[labels]
    )

    class Graph:
        def __init__(self, weights):
            self.weights = weights

        def degree_matrix(self, p):
            degrees = np.asarray(self.weights.sum(axis=1)).reshape(-1)
            return csr_matrix(np.diag(degrees**p))

        def degree_vector(self):
            return np.asarray(self.weights.sum(axis=1)).reshape(-1)

    graphlearning.graph = Graph
    weights = csr_matrix(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    )

    result = module.poisson_median(weights, np.array([0, 0, 1]), min_iter=1)

    assert result.shape == (3, 2)
    assert np.isfinite(result).all()


@pytest.mark.parametrize("algorithm", ["poisson2", "poisson"])
def test_poisson_kmeans_with_graphlearning(monkeypatch, algorithm):
    graphlearning = pytest.importorskip("graphlearning")
    module = load_mesh_segmentation_module(monkeypatch, graphlearning)
    weights = np.full((6, 6), 0.02)
    weights[:3, :3] = 1
    weights[3:, 3:] = 1
    np.fill_diagonal(weights, 0)

    scores, _, _, _, _ = module.poisson_kmeans(
        csr_matrix(weights), 2, ind=np.array([0, 3]), algorithm=algorithm
    )

    assert scores.shape == (6, 2)
    assert np.isfinite(scores).all()
    labels = np.argmax(scores, axis=1)
    assert len(set(labels[:3])) == len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
