
import os, time, random, numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv, CorrectAndSmooth
from sklearn.metrics import classification_report

# ===== Repro & Device =====
SEED = 42
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = os.path.join(os.getcwd(), "data_cora")
OUT_DIR   = os.path.join(os.getcwd(), "results")
os.makedirs(OUT_DIR, exist_ok=True)

# ===== Data =====
dataset = Planetoid(root=DATA_ROOT, name="Cora")
data = dataset[0].to(DEVICE)
num_feats, num_classes = dataset.num_node_features, dataset.num_classes

# ===== Model (Strong GAT for Cora) =====
class GATStrong(nn.Module):
    def __init__(self, in_feats, num_classes, hidden=8, heads1=8, heads2=1, dropout=0.6):
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATConv(in_feats, hidden, heads=heads1, dropout=dropout, concat=True)
        self.gat2 = GATConv(hidden*heads1, num_classes, heads=heads2, concat=False, dropout=dropout)
    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)
        return x

model = GATStrong(num_feats, num_classes, hidden=8, heads1=8, heads2=1, dropout=0.6).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

def evaluate(mask):
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        loss = criterion(logits[mask], data.y[mask]).item()
        preds = logits.argmax(dim=1)
        acc = (preds[mask] == data.y[mask]).float().mean().item()
    return loss, acc, logits, preds

# ===== Train (early stop on Val Acc) =====
max_epochs, patience, print_every = 1000, 100, 25
best_val_acc, best_state, best_epoch = 0.0, None, -1
no_improve = 0
t0 = time.time()

for epoch in range(1, max_epochs + 1):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    tr_loss, tr_acc, _, _ = evaluate(data.train_mask)
    va_loss, va_acc, _, _ = evaluate(data.val_mask)

    if va_acc > best_val_acc + 1e-6:
        best_val_acc = va_acc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epoch
        no_improve = 0
    else:
        no_improve += 1

    if epoch % print_every == 0 or epoch == 1:
        print(f"[Epoch {epoch:03d}] Train acc={tr_acc*100:.2f}% | Val acc={va_acc*100:.2f}% | "
              f"Train loss={tr_loss:.4f} | Val loss={va_loss:.4f}")

    if no_improve >= patience:
        print(f"Early stop at epoch {epoch} (best val at {best_epoch})")
        break

train_time = time.time() - t0
model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

# ===== Raw GAT results =====
tr_loss, tr_acc, _, _ = evaluate(data.train_mask)
va_loss, va_acc, _, _ = evaluate(data.val_mask)
te_loss, te_acc, te_logits, te_preds = evaluate(data.test_mask)
print("\\n===== GAT Raw Results (Best on Val Acc) =====")
print(f"Train Acc: {tr_acc*100:.2f}%  | Val Acc: {va_acc*100:.2f}%  | Test Acc: {te_acc*100:.2f}%")
print(f"Best Val Epoch: {best_epoch}  | Training Time: {train_time:.2f}s")

# ===== Correct & Smooth (robust) =====
use_cs = True
use_train_plus_val = True  # True: train|val as labeled; False: train only

cs_test_acc = te_acc
if use_cs:
    model_cpu = GATStrong(num_feats, num_classes, hidden=8, heads1=8, heads2=1, dropout=0.6).cpu()
    model_cpu.load_state_dict(best_state)  # CPU tensors
    data_cpu = data.to("cpu")

    with torch.no_grad():
        all_logits = model_cpu(data_cpu.x, data_cpu.edge_index)   # [N, C]
        y_soft = F.softmax(all_logits, dim=1)

    labeled_mask = (data_cpu.train_mask | data_cpu.val_mask) if use_train_plus_val else data_cpu.train_mask
    labeled_mask = labeled_mask.to(torch.bool).view(-1)
    y_true_labeled = data_cpu.y[labeled_mask].view(-1).to(torch.long)
    assert int(labeled_mask.sum()) == y_true_labeled.size(0)

    correct = CorrectAndSmooth(
        num_correction_layers=50, correction_alpha=0.8,
        num_smoothing_layers=50,  smoothing_alpha=0.8,
        autoscale=True
    )

    cs_logits = correct.correct(y_soft, y_true_labeled, labeled_mask, data_cpu.edge_index)
    try:
        cs_logits = correct.smooth(cs_logits, y_true_labeled, data_cpu.edge_index, labeled_mask)
    except AssertionError as e:
        print(f"[C&S] Smooth step skipped: {e}")

    cs_preds = cs_logits.argmax(dim=1)
    cs_test_acc = (cs_preds[data_cpu.test_mask] == data_cpu.y[data_cpu.test_mask]).float().mean().item()
    print(f"\\n>>> After Correct&Smooth: Test Acc = {cs_test_acc*100:.2f}%")

# ===== Report =====
y_true = data.y[data.test_mask].cpu().numpy()
y_pred = (te_preds if not use_cs else torch.tensor(cs_preds, device="cpu"))[data.test_mask.cpu()].numpy()
report = classification_report(y_true, y_pred, digits=4)
print("\\nClassification Report (Test):\\n" + report)

# Save artifacts
with open(os.path.join(OUT_DIR, "classification_report_test.txt"), "w") as f:
    f.write(report)
torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_gat_cora.pt"))
print(f"\\nSaved artifacts to: {OUT_DIR}")
