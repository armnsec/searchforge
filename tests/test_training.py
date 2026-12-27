"""The fine-tuning code on a toy model, so nothing has to be downloaded."""
import math

import torch
from torch import nn

from searchforge.neural import LoRA, add_lora, merge_lora, save_lora
from train_retriever import TEMPERATURE, info_nce


def toy():
    torch.manual_seed(0)
    model = nn.Module()
    model.encoder = nn.Module()
    model.encoder.layer = nn.ModuleList([nn.Linear(12, 12), nn.Linear(12, 5)])
    model.embedding = nn.Linear(12, 12)
    model.forward = lambda x: model.encoder.layer[1](torch.tanh(model.encoder.layer[0](model.embedding(x))))
    return model


def test_lora_starts_neutral_trains_only_itself_and_merges_exactly(tmp_path):
    x, plain = torch.randn(7, 12), toy()
    before = plain.forward(x)
    tuned = toy()
    params = add_lora(tuned, rank=4, alpha=8)
    assert torch.equal(tuned.forward(x), before) and len(params) == 4
    assert not any(p.requires_grad for n, p in tuned.named_parameters() if not n.endswith((".a", ".b")))

    optimizer = torch.optim.SGD(params, lr=0.5)
    for _ in range(5):
        loss = (tuned.forward(x) - 1).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    after = tuned.forward(x)
    assert (after - before).abs().max() > 0.05
    save_lora(tuned, tmp_path / "a.npz")
    merge_lora(plain, tmp_path / "a.npz")  # weights are stored with 16 bits, hence the small tolerance
    assert not any(isinstance(m, LoRA) for m in plain.modules()) and (plain.forward(x) - after).abs().max() < 2e-3


def test_contrastive_loss_by_hand():
    q, d = torch.eye(2, 3), torch.eye(3)
    nothing = torch.zeros(2, 3, dtype=torch.bool)
    # each query has similarity 1 with its own document and 0 with the two others
    assert math.isclose(info_nce(q, d, nothing).item(), math.log(1 + 2 * math.exp(-1 / TEMPERATURE)), abs_tol=1e-6)
    # a second correct document is masked, otherwise the model would be punished for finding it
    twins = torch.stack([d[0], d[1], d[0]])
    same = torch.tensor([[False, False, True], [False, False, False]])
    assert info_nce(q, twins, nothing).item() > 0.3 and info_nce(q, twins, same).item() < 1e-6
