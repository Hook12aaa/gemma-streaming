import mlx.core as mx
import mlx.nn as nn
import pytest

from gemma_streaming.core.residency import _get_layers, _validate_indices


class Leaf(nn.Module):
    pass


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [Leaf(), Leaf(), Leaf()]


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = Stack()


def test_get_layers_walks_dotted_path():
    w = Wrapper()
    assert _get_layers(w, "language_model.layers") is w.language_model.layers


def test_validate_indices_rejects_out_of_range_and_dupes():
    assert _validate_indices([2, 0], 3) == [0, 2]
    with pytest.raises(SystemExit):
        _validate_indices([3], 3)
    with pytest.raises(SystemExit):
        _validate_indices([1, 1], 3)
