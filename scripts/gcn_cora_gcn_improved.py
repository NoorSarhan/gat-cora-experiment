
import os, time, random, numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, BatchNorm
from torch_geometric.utils import dropout_edge
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

SEED = 42
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = os.path.join(os.getcwd(), "data_cora")
OUT_DIR   = os.path.join(os.getcwd(), "results")
os.makedirs(OUT_DIR, exist_ok=True)

dataset = Planetoid(root=DATA_ROOT, name="Cora")
data = dataset[0].to(DEVICE)
num_features, num_classes = dataset.num_node_features, dataset.num_classes

class GCN(nn.Module):
    def __init__(self, in_feats, hidden, out_feats,
                 dropout=0.6, in_feat_drop=0.2, edge_drop=0.1):
        super().__init__()
        self.in_feat_drop = in_feat_drop
        self.edge_drop = edge_drop
        self.dropout = dropout
        self.conv1 = GCNConv(in_feats, hidden, cached=True)
        self.bn1   = BatchNorm(hidden)
        self.conv2 = GCNConv(hidden, out_feats, cached=True)

    def forward(self, x, edge_index):
        if self.training and self.edge_drop > 0.0:
            edge_index, _ = dropout_edge(edge_index, p=self.edge_drop)
        x = F.dropout(x, p=self.in_feat_drop, training=self.training)
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

hidden        = 16
dropout       = 0.6
in_feat_drop  = 0.2
edge_drop     = 0.1
max_epochs    = 600
patience      = 100
print_every   = 25
lr            = 0.01
weight_decay1 = 5e-4
weight_decay2 = 0.0
label_smooth  = 0.1

model = GCN(num_features, hidden, num_classes,
            dropout=dropout, in_feat_drop=in_feat_drop, edge_drop=edge_drop).to(DEVICE)
criterion = nn.CrossEntropyLoss(label_smoothing=label_smooth)
optimizer = torch.optim.Adam([
    {'params': model.conv1.parameters(), 'weight_decay': weight_decay1},
    {'params': model.bn1.parameters(),   'weight_decay': 0.0},
    {'params': model.conv2.parameters(), 'weight_decay': weight_decay2},
], lr=lr)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=30, min_lr=1e-4
)

def evaluate(mask):
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        loss = criterion(logits[mask], data.y[mask]).item()
        preds = logits.argmax(dim=1)
        correct = (preds[mask] == data.y[mask]).sum().item()
        acc = correct / int(mask.sum())
    return loss, acc, preds

train_losses, val_losses = [], []
train_accs,  val_accs    = [], []
best_state = None
best_epoch = -1
best_val_loss = float('inf')
no_improve = 0
t0 = time.time()

for epoch in range(1, max_epochs + 1):
    model.train()
    optimizer.zero_grad()
    logits = model(data.x, data.edge_index)
    loss = criterion(logits[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    tr_loss, tr_acc, _ = evaluate(data.train_mask)
    va_loss, va_acc, _ = evaluate(data.val_mask)

    train_losses.append(tr_loss);  val_losses.append(va_loss)
    train_accs.append(tr_acc);     val_accs.append(va_acc)

    scheduler.step(va_loss)
    if va_loss < best_val_loss - 1e-5:
        best_val_loss = va_loss
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epoch
        no_improve = 0
    else:
        no_improve += 1

    if epoch % print_every == 0 or epoch == 1:
        print(f"[Epoch {epoch:03d}] Train: loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | "
              f"Val: loss={va_loss:.4f} acc={va_acc*100:.2f}%")

    if no_improve >= patience:
        print(f"Early stopping at epoch {epoch} (best val loss at {best_epoch})")
        break

train_time = time.time() - t0
if best_state is not None:
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

tr_loss, tr_acc, _   = evaluate(data.train_mask)
va_loss, va_acc, _   = evaluate(data.val_mask)
te_loss, te_acc, te_preds = evaluate(data.test_mask)

print("\\n===== Final Results (Best on Val Loss) =====")
print(f"Device           : {DEVICE}")
print(f"Best Val Epoch   : {best_epoch}")
print(f"Train Acc        : {tr_acc*100:.2f}%")
print(f"Val Acc          : {va_acc*100:.2f}%")
print(f"Test Acc         : {te_acc*100:.2f}%")
print(f"Training Time    : {train_time:.2f} s")

y_true = data.y[data.test_mask].cpu().numpy()
y_pred = te_preds[data.test_mask].cpu().numpy()
report = classification_report(y_true, y_pred, digits=4)
print("\\nClassification Report (Test):")
print(report)

with open(os.path.join(OUT_DIR, "classification_report_test.txt"), "w") as f:
    f.write(report)

plt.figure()
plt.plot(range(1, len(train_losses)+1), train_losses, label="Train Loss")
plt.plot(range(1, len(val_losses)+1),   val_losses,   label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Improved GCN on Cora - Loss Curve")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_curve.png"), dpi=200); plt.close()

plt.figure()
plt.plot(range(1, len(train_accs)+1), [a*100 for a in train_accs], label="Train Acc (%)")
plt.plot(range(1, len(val_accs)+1),   [a*100 for a in val_accs],   label="Val Acc (%)")
plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.title("Improved GCN on Cora - Accuracy Curve")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "accuracy_curve.png"), dpi=200); plt.close()

torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_gcn_cora_improved.pt"))
print(f"\\nSaved artifacts to: {OUT_DIR}")
