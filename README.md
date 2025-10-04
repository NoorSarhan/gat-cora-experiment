
# GAT on Cora — Node Classification (PyTorch Geometric)

This repo contains a clean, reproducible experiment of **Graph Attention Networks (GAT)** on the **Cora** citation dataset using **PyTorch Geometric**. It includes:
- Production-ready scripts
- A professional README
- Requirements and MIT license
- Notes on common pitfalls (masks, devices) when using **Correct & Smooth (C&S)**

---

## 📦 Project Structure

```
gat-cora-experiment/
├── scripts/
│   ├── gat_cora_with_cs_robust.py   # GAT (strong Cora config) + robust C&S
│   ├── gcn_cora_gcn_improved.py     # Improved GCN baseline (reduced overfitting)
│   └── gcn_cora_multi_seed.py       # Multi-seed runner for improved GCN
├── results/                         # (created at runtime)
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 🧰 Environment

> **Recommended**: create a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate         # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note on PyG**: If CUDA is installed, follow PyTorch Geometric's official install matrix for your CUDA version. CPU-only works fine for Cora.

---

## ▶️ Quick Start

### 1) Run GAT (with optional Correct & Smooth)
```bash
python scripts/gat_cora_with_cs_robust.py
```
- Strong defaults for Cora: 2-layer GAT, 8 heads → 64 features, `dropout=0.6`, `lr=0.005`, `weight_decay=5e-4`.
- Prints raw GAT results (Train/Val/Test).  
- Applies **Correct & Smooth (C&S)** in a robust way by default. Toggle via `use_cs` or `use_train_plus_val` inside the script.

### 2) Run Improved GCN Baseline
```bash
python scripts/gcn_cora_gcn_improved.py
```

### 3) Multi-Seed (GCN)
```bash
python scripts/gcn_cora_multi_seed.py
```
Prints `mean ± std` across seeds.

---

## 🧪 Expected Results (ballpark)

- **GAT (raw)**: ~**81%** test accuracy on Cora (varies by seed).
- **GCN (improved)**: ~**78–81%** depending on regularization and seed.
- **GAT + C&S**: optionally +1–3% (if your PyG version aligns well).

> Your exact numbers may vary across machines, PyTorch/PyG versions, and random seeds.

---

## 🛠️ Troubleshooting & Pitfalls

- **C&S mask/label mismatch**: Ensure the labeled mask (e.g., `train` or `train|val`) matches the length of `y_true_labeled`. In our script we enforce:
  - `labeled_mask = data.train_mask | data.val_mask  # or data.train_mask`
  - `y_true_labeled = data.y[labeled_mask]`
- **Device issues (CPU/GPU)**: For robust C&S, we move tensors to **CPU** to avoid dtype/device quirks across PyG versions.
- **Overfitting**: If training accuracy hits ~100% while test is lower, increase `dropout`, `weight_decay`, or use label smoothing (used in the GCN script).

---

## 📚 Dataset
We use the built-in **Planetoid/Cora** dataset from PyTorch Geometric. It downloads automatically to `data_cora/` on first run:
- 2,708 nodes (papers), 5,429 edges (citations), 7 classes.
- Task: **node classification**.

---

## 🔮 Future Steps
- Compare **GAT** with other GNNs: **GraphSAGE**, **APPNP**, **GCNII**.
- Re-run **C&S** with newer PyG versions for extra gains.
- Try larger datasets (e.g., **PubMed**, **Reddit**) and inductive settings.

---

## 📝 License
This project is licensed under the **MIT License**. See `LICENSE` for details.
