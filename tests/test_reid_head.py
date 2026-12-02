import pytest

torch = pytest.importorskip("torch")

from vlzsreid.embedding.reid_head import ReIDHead  # noqa: E402


def test_reid_head_forward_shapes():
    model = ReIDHead(in_dim=8, hidden_dim=16, out_dim=4, num_classes=3)
    x = torch.randn(6, 8)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    features = model.forward_features(x)
    assert features.shape == (6, 4)
    logits = model(x, labels)
    assert logits.shape == (6, 3)
    normalized = torch.nn.functional.normalize(features, dim=-1)
    assert torch.allclose(normalized.norm(dim=1), torch.ones(6), atol=1e-5)
