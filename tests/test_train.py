"""tests/test_train.py

Checkpoint/resume must work, or a Colab disconnect loses the run.
Uses a tiny CPU model so it runs in seconds.
"""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cameragenie.train import fit, load_checkpoint


def _setup():
    torch.manual_seed(0)
    x = torch.randn(32, 8)
    y = (x[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    model = nn.Linear(8, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return model, opt, loader


def test_fit_writes_checkpoint_and_resumes(tmp_path):
    model, opt, loader = _setup()
    hist = fit(model, loader, loader, nn.CrossEntropyLoss(), opt, torch.device("cpu"),
               epochs=2, ckpt_dir=tmp_path, use_amp=False)
    assert len(hist) == 2 and (tmp_path / "last.pt").exists()

    # "Reconnect": fresh model/optimizer, ask for 3 epochs -> only 1 more runs.
    model2, opt2, _ = _setup()
    hist2 = fit(model2, loader, loader, nn.CrossEntropyLoss(), opt2, torch.device("cpu"),
                epochs=3, ckpt_dir=tmp_path, use_amp=False)
    assert [h["epoch"] for h in hist2] == [0, 1, 2]

    model3 = nn.Linear(8, 2)
    ckpt = load_checkpoint(tmp_path / "last.pt", model3)
    assert ckpt["epoch"] == 2
    assert torch.allclose(model3.weight, model2.weight)


def test_resume_skips_empty_scaler_state(tmp_path):
    """A CPU-saved checkpoint (empty scaler state) must resume on a GPU without error."""
    from cameragenie.train import save_checkpoint

    class StrictScaler:  # behaves like an enabled CUDA GradScaler
        def load_state_dict(self, sd):
            if not sd:
                raise RuntimeError("The source state dict is empty")

    model = nn.Linear(8, 2)
    save_checkpoint(tmp_path / "last.pt", {"epoch": 0, "model": model.state_dict(), "scaler": {}})
    ckpt = load_checkpoint(tmp_path / "last.pt", nn.Linear(8, 2), scaler=StrictScaler())
    assert ckpt["epoch"] == 0
