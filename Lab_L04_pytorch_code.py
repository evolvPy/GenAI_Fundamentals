# Lab L4 - PyTorch (tested: PyTorch 2.16, CPU)
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("1) device:", device)

t = torch.tensor([[1., 2.], [3., 4.]])                       # 2. tensors
print("2)", t.shape, t.dtype, "| t @ t =", (t @ t).tolist())

w = torch.tensor(3.0, requires_grad=True)                    # 3. autograd
loss = (w * 2 - 4) ** 2; loss.backward()
print("3) d/dw (2w-4)^2 at w=3 =", w.grad.item(), "(math: 4(2w-4) = 8)")

X = torch.randn(512, 2); y = ((X[:, 0] * X[:, 1]) > 0).long()   # 4. XOR-like data
loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

class MLP(nn.Module):                                        # 5. nn.Module
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
    def forward(self, x): return self.net(x)
model = MLP().to(device)
print("5) parameters:", sum(p.numel() for p in model.parameters()))

opt = torch.optim.AdamW(model.parameters(), lr=0.03)         # 6. the training loop
for epoch in range(30):
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch in (0, 29): print(f"6) epoch {epoch:2d} loss {loss.item():.3f}")

model.eval()                                                 # 7. evaluation mode
with torch.no_grad():
    acc = (model(X.to(device)).argmax(1).cpu() == y).float().mean().item()
print(f"7) accuracy {acc:.2%}")

torch.save(model.state_dict(), "lab_l04_mlp.pt")             # 8. save / load
m2 = MLP(); m2.load_state_dict(torch.load("lab_l04_mlp.pt")); print("8) reloaded ok")

# 9. scaled dot-product attention by hand = PyTorch's built-in
q = k = v = torch.randn(1, 4, 8)
mask = torch.triu(torch.ones(4, 4, dtype=torch.bool), 1)
manual = torch.softmax((q @ k.transpose(-2, -1) / 8**0.5).masked_fill(mask, float("-inf")), -1) @ v
builtin = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("9) attention matches built-in:", torch.allclose(manual, builtin, atol=1e-6))

# 10. Spot the Bug: forgetting opt.zero_grad() makes gradients add up
w = torch.tensor(1.0, requires_grad=True)
for _ in range(3): (w * 2).backward()
print("10) grad after 3 steps without zero_grad:", w.grad.item(), "(should be 2.0)")
