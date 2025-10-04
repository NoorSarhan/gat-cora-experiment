
import os, time, random, numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, BatchNorm
from torch_geometric.utils import dropout_edge
from sklearn.metrics import classification_report

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def accuracy_from_mask(logits, y, mask):
    preds = logits.argmax(dim=1)
    correct = (preds[mask] == y[mask]).sum().item()
    return correct / int(mask.sum())

class ImprovedGCN(nn.Module):
    def __init__(self, in_feats, hidden, out_feats,
                 dropout=0.7, in_feat_drop=0.3, edge_drop=0.15):
        super().__init__()
        self.in_feat_drop = in_feat_drop
        self.edge_drop    = edge_drop
        self.dropout      = dropout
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

def run_once(seed=42,
             hidden=16, dropout=0.7, in_feat_drop=0.3, edge_drop=0.15,
             lr=0.01, weight_decay1=5e-4, weight_decay2=0.0,
             label_smooth=0.2, max_epochs=600, patience=120, print_every=50,
             data_root="data_cora"):
    set_seed(seed)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = Planetoid(root=data_root, name="Cora")
    data = dataset[0].to(DEVICE)
    num_features, num_classes = dataset.num_node_features, dataset.num_classes

    model = ImprovedGCN(num_features, hidden, num_classes,
                        dropout=dropout, in_feat_drop=in_feat_drop, edge_drop=edge_drop).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smooth)
    optimizer = torch.optim.Adam([
        {'params': model.conv1.parameters(), 'weight_decay': weight_decay1},
        {'params': model.bn1.parameters(),   'weight_decay': 0.0},
        {'params': model.conv2.parameters(), 'weight_decay': weight_decay2},
    ], lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=40, min_lr=1e-4
    )

    best_state, best_val_loss, best_epoch, no_improve = None, float("inf"), -1, 0
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = criterion(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            tr_acc = accuracy_from_mask(logits, data.y, data.train_mask)
            va_loss = criterion(logits[data.val_mask], data.y[data.val_mask]).item()
            va_acc = accuracy_from_mask(logits, data.y, data.val_mask)

        scheduler.step(va_loss)
        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if epoch % print_every == 0 or epoch == 1:
            print(f"[Seed {seed} | Epoch {epoch:03d}] "
                  f"Train Acc={tr_acc*100:.2f}% | Val Acc={va_acc*100:.2f}% | Val Loss={va_loss:.4f}")

        if no_improve >= patience:
            break

    train_time = time.time() - t0
    model.load_state_dict({k: v for k, v in best_state.items()})
    model.to(DEVICE); model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        tr_acc = accuracy_from_mask(logits, data.y, data.train_mask)
        va_acc = accuracy_from_mask(logits, data.y, data.val_mask)
        te_acc = accuracy_from_mask(logits, data.y, data.test_mask)
        y_true = data.y[data.test_mask].cpu().numpy()
        y_pred = logits.argmax(dim=1)[data.test_mask].cpu().numpy()
        report = classification_report(y_true, y_pred, digits=4)

    return {"seed": seed, "best_epoch": best_epoch,
            "train_acc": tr_acc, "val_acc": va_acc, "test_acc": te_acc,
            "train_time": train_time, "report": report,
            "device": DEVICE}

if __name__ == "__main__":
    seeds = [0, 42, 2025]
    results = []
    for s in seeds:
        print("\\n" + "="*70)
        print(f"Running seed {s}")
        out = run_once(seed=s)
        print(f"\\n[Seed {s}] Final Accuracies | "
              f"Train={out['train_acc']*100:.2f}%  Val={out['val_acc']*100:.2f}%  Test={out['test_acc']*100:.2f}%")
        results.append(out)

    import numpy as np
    test_accs = np.array([r["test_acc"] for r in results])
    mean_acc  = test_accs.mean() * 100.0
    std_acc   = (test_accs.std(ddof=1) * 100.0) if len(test_accs) > 1 else 0.0

    print("\\n" + "="*70)
    print("Summary over seeds:", seeds)
    for r in results:
        print(f" - Seed {r['seed']:>4}: Test Acc = {r['test_acc']*100:.2f}% (best epoch {r['best_epoch']})")
    print(f"\\n>> Test Accuracy (mean ± std): {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"Device used: {results[0]['device'] if results else 'cpu'}")
