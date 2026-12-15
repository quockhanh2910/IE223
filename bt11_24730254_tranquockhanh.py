# -*- coding: utf-8 -*-
"""BT11_24730254_TranQuocKhanh.ipynb

# Bài tập 11: Dự đoán Chức năng Protein & Các Residue Quan trọng bằng GNN

**Môn học:** Phân tích và Mô hình Mạng xã hội · **GVHD:** ThS. Hà Lê Hoài Trung
**Sinh viên thực hiện:** Trần Quốc Khánh (`24730254`)
"""

import os
import json
import urllib.request
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Thiết lập hiển thị biểu đồ sắc nét
plt.rcParams["figure.dpi"] = 140
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
np.random.seed(SEED)

# Thư mục lưu hình ảnh phục vụ báo cáo / slide (nếu chạy qua biến môi trường)
FIG_DIR = os.environ.get("BT11_FIG_DIR", "")
CACHE_DIR = os.environ.get("BT11_CACHE_DIR", "./pdb_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
if FIG_DIR:
    os.makedirs(FIG_DIR, exist_ok=True)


def save_or_show(fig, filename):
    """Lưu ảnh sắc nét khi xuất slide, hoặc hiển thị trực tiếp trên Colab."""
    if FIG_DIR:
        fig.savefig(os.path.join(FIG_DIR, filename), dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    else:
        plt.show()


# =============================================================================
# PHẦN 1: VÍ DỤ MINH HỌA TỪNG BƯỚC — TIỂU ĐỒ THỊ PROTEIN 5 RESIDUES
# =============================================================================
print("=" * 72)
print("PHẦN 1: VÍ DỤ MINH HỌA MESSAGE PASSING (GCN) TRÊN TIỂU ĐỒ THỊ 5 RESIDUES")
print("=" * 72)

# 5 amino acid mẫu (3 residue trong hốc gắn kết + 2 residue ngoài rìa)
demo_names = ["HIS-45", "ASP-48", "SER-92", "ALA-12", "LEU-15"]
demo_coords = np.array([
    [0.0, 0.0, 0.0],   # HIS-45 (lõi hốc gắn kết)
    [4.2, 2.0, 0.5],   # ASP-48 (gần HIS-45)
    [4.5, -2.5, 0.8],  # SER-92 (xa về chuỗi 1D nhưng rất gần 3D!)
    [10.2, 3.5, 1.0],  # ALA-12 (ngoài rìa)
    [11.5, -2.0, 1.2], # LEU-15 (ngoài rìa)
])
# Đặc trưng 3 chiều đơn giản: [Độ ưa nước, Lộ diện bề mặt, Điện tích]
X_demo = np.array([
    [0.71, 0.80,  0.10],  # HIS-45
    [0.78, 0.75, -1.00],  # ASP-48
    [0.18, 0.70,  0.00],  # SER-92
    [-0.40, 0.30, 0.00],  # ALA-12
    [-0.84, 0.25, 0.00],  # LEU-15
])

# 1. Tính ma trận khoảng cách Euclid và ma trận kề A (ngưỡng r = 8.0 Å)
D_demo = np.linalg.norm(demo_coords[:, None, :] - demo_coords[None, :, :], axis=-1)
A_demo = ((D_demo <= 8.0) & (D_demo > 0)).astype(float)

# 2. Ma trận kề chuẩn hóa đối xứng: A_hat = D_tilde^(-1/2) * (A + I) * D_tilde^(-1/2)
A_tilde = A_demo + np.eye(len(demo_names))
deg_inv_sqrt = np.diag(1.0 / np.sqrt(A_tilde.sum(axis=1)))
A_hat_demo = deg_inv_sqrt @ A_tilde @ deg_inv_sqrt

# 3. Một bước truyền tin nhắn GCN: H^(1) = ReLU(A_hat @ X @ W)
W_demo = np.array([[0.8, -0.3], [0.6, 0.5], [-0.4, 0.9]])
H1_demo = np.maximum(0.0, A_hat_demo @ X_demo @ W_demo)

print("Ma trận kề A (ngưỡng 8.0 Å):")
print(A_demo.astype(int))
print("\nMa trận chuẩn hóa A_hat = D~^(-1/2) (A + I) D~^(-1/2):")
print(np.round(A_hat_demo, 3))
print("\nBiểu diễn sau 1 lớp GCN — H^(1) = ReLU(A_hat * X * W):")
for name, vec in zip(demo_names, H1_demo):
    print(f"  {name:<8}: [{vec[0]:.3f}, {vec[1]:.3f}]")

# Vẽ đồ thị minh họa 5 residues
G_demo = nx.from_numpy_array(A_demo)
pos_demo = {i: (demo_coords[i, 0], demo_coords[i, 1]) for i in range(len(demo_names))}
labels_demo = {i: demo_names[i] for i in range(len(demo_names))}
colors_demo = ["#D96B27", "#D96B27", "#D96B27", "#69B3A2", "#69B3A2"]

fig, ax = plt.subplots(figsize=(6.8, 3.6))
nx.draw(
    G_demo, pos_demo, ax=ax, labels=labels_demo, with_labels=True,
    node_size=1500, node_color=colors_demo, edgecolors="#1E293B", linewidths=1.6,
    edge_color="#64748B", width=2.0, font_size=8.5, font_weight="bold", font_color="white",
)
ax.set_title("Ví dụ 1: Tiểu đồ thị Protein 5 Residues (Ngưỡng 8.0 Å)\nCam: Hốc gắn kết (Functional) · Xanh: Vùng thường", fontsize=10.5, fontweight="bold", color="#0F4C5C")
ax.margins(0.22)
save_or_show(fig, "fig_00_demo_5nodes.png")


# =============================================================================
# PHẦN 2: TẢI DỮ LIỆU THỰC TẾ TỪ RCSB PDB & TRÍCH XUẤT ĐẶC TRƯNG ĐỒ THỊ 3D
# =============================================================================
print("\n" + "=" * 72)
print("PHẦN 2: TẢI 28 CẤU TRÚC PROTEIN THẬT TỪ RCSB PDB (4 NHÓM GENE ONTOLOGY)")
print("=" * 72)

GO_CLASSES = {
    0: ("GO:0016787", "Hydrolase"),
    1: ("GO:0016491", "Oxidoreductase"),
    2: ("GO:0016740", "Transferase"),
    3: ("GO:0003677", "DNA binding"),
}

# 28 cấu trúc tinh thể X-ray thật (7 cấu trúc / lớp GO), đều có ligand gắn kết
PDB_BY_CLASS = {
    0: ["1B1C", "1BSJ", "1BSK", "1IMJ", "1KPF", "1MK1", "1MQE"],
    1: ["1B71", "1D4O", "1D7P", "1DM1", "1DVB", "1EEM", "1G76"],
    2: ["1COZ", "1GRQ", "1GRR", "1QHN", "1QHS", "1QHX", "1ZAT"],
    3: ["1A1F", "1A1G", "1A1H", "1A1I", "1A1J", "1A1K", "1A41"],
}

STANDARD_AA = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
AA_TO_IDX = {aa: i for i, aa in enumerate(STANDARD_AA)}

# Thang đo sinh hóa chuẩn cho 20 Amino Acid
KYTE_DOOLITTLE = {
    "ALA": 1.8, "ARG": -4.5, "ASN": -3.5, "ASP": -3.5, "CYS": 2.5,
    "GLN": -3.5, "GLU": -3.5, "GLY": -0.4, "HIS": -3.2, "ILE": 4.5,
    "LEU": 3.8, "LYS": -3.9, "MET": 1.9, "PHE": 2.8, "PRO": -1.6,
    "SER": -0.8, "THR": -0.7, "TRP": -0.9, "TYR": -1.3, "VAL": 4.2,
}
AA_CHARGE = {"ARG": 1.0, "LYS": 1.0, "HIS": 0.1, "ASP": -1.0, "GLU": -1.0}
AA_MW = {
    "ALA": 89.1, "ARG": 174.2, "ASN": 132.1, "ASP": 133.1, "CYS": 121.2,
    "GLN": 146.2, "GLU": 147.1, "GLY": 75.1, "HIS": 155.2, "ILE": 131.2,
    "LEU": 131.2, "LYS": 146.2, "MET": 149.2, "PHE": 165.2, "PRO": 115.1,
    "SER": 105.1, "THR": 119.1, "TRP": 204.2, "TYR": 181.2, "VAL": 117.1,
}
AA_POLAR = {aa: 1.0 for aa in ["ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "HIS", "LYS", "SER", "THR", "TYR"]}


def fetch_and_parse_pdb(pdb_id, go_label, ligand_cutoff=6.5):
    """Tải file .pdb từ RCSB PDB và trích xuất tọa độ C-alpha, đặc trưng & nhãn."""
    local_path = os.path.join(CACHE_DIR, f"{pdb_id}.pdb")
    if not os.path.exists(local_path):
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        urllib.request.urlretrieve(url, local_path)

    with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    ca_coords, res_names, res_nums, het_coords = [], [], [], []
    seen_res = set()
    first_chain = None

    for line in lines:
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            res = line[17:20].strip()
            if res not in AA_TO_IDX:
                continue
            chain = line[21]
            if first_chain is None:
                first_chain = chain
            if chain != first_chain:
                continue
            rid = line[22:27].strip()
            if rid in seen_res:
                continue
            seen_res.add(rid)
            ca_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            res_names.append(res)
            res_nums.append(int(line[22:26].strip()))
        elif line.startswith("HETATM"):
            res = line[17:20].strip()
            if res not in ("HOH", "WAT", "DOD"):
                het_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])

    coords = np.array(ca_coords, dtype=np.float64)
    het = np.array(het_coords, dtype=np.float64)
    N = len(coords)

    # Ma trận khoảng cách 3D giữa các nguyên tử C-alpha
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    # Tính khoảng cách tới Ligand để gán nhãn Node-level (functional = 1 nếu <= 6.5 Å)
    dist_to_lig = np.linalg.norm(coords[:, None, :] - het[None, :, :], axis=-1).min(axis=1)
    y_node = (dist_to_lig <= ligand_cutoff).astype(np.float64)

    # Trích xuất 28 đặc trưng lý hóa & hình học cho mỗi residue
    center = coords.mean(axis=0)
    dist_center = np.linalg.norm(coords - center, axis=1)
    dist_center_norm = dist_center / (dist_center.max() + 1e-8)

    # Mật độ láng giềng 3D (xấp xỉ diện tích bề mặt tiếp xúc / Solvent Accessibility)
    nbr_8 = ((dist_mat <= 8.0) & (dist_mat > 0)).sum(axis=1)
    nbr_12 = ((dist_mat <= 12.0) & (dist_mat > 0)).sum(axis=1)
    rel_exposure = 1.0 - np.clip(nbr_12 / 30.0, 0.0, 1.0)
    seq_pos_norm = np.linspace(0.0, 1.0, N)

    X = np.zeros((N, 28), dtype=np.float64)
    for i, aa in enumerate(res_names):
        X[i, AA_TO_IDX[aa]] = 1.0                      # One-hot 20 Amino Acid
        X[i, 20] = KYTE_DOOLITTLE[aa] / 4.5            # Độ kỵ nước chuẩn hóa [-1, 1]
        X[i, 21] = rel_exposure[i]                     # Độ lộ diện bề mặt (SASA proxy)
        X[i, 22] = AA_CHARGE.get(aa, 0.0)              # Điện tích pH 7.0
        X[i, 23] = AA_MW[aa] / 204.2                   # Khối lượng phân tử chuẩn hóa
        X[i, 24] = AA_POLAR.get(aa, 0.0)               # Tính phân cực
        X[i, 25] = dist_center_norm[i]                 # Vị trí tương đối so với tâm
        X[i, 26] = nbr_8[i] / 15.0                     # Mật độ tiếp xúc cục bộ (8 Å)
        X[i, 27] = seq_pos_norm[i]                     # Vị trí tương đối trên chuỗi

    return {
        "pdb_id": pdb_id,
        "go_label": go_label,
        "coords": coords,
        "het_coords": het,
        "res_names": res_names,
        "res_nums": res_nums,
        "dist_mat": dist_mat,
        "dist_to_lig": dist_to_lig,
        "X": X,
        "y_node": y_node,
    }


def build_adjacency(dist_mat, mode="radius", radius=8.0, k=10):
    """Dựng ma trận kề A theo 2 chiến lược: Fixed-Radius (8 Å) hoặc k-NN (k=10)."""
    N = dist_mat.shape[0]
    if mode == "radius":
        A = ((dist_mat <= radius) & (dist_mat > 0)).astype(np.float64)
    elif mode == "knn":
        A = np.zeros((N, N), dtype=np.float64)
        k_eff = min(k, N - 1)
        for i in range(N):
            nbrs = np.argsort(dist_mat[i])[1 : k_eff + 1]
            A[i, nbrs] = 1.0
        A = np.maximum(A, A.T)  # Đối xứng hóa đồ thị k-NN
    else:
        raise ValueError("mode phải là 'radius' hoặc 'knn'")
    return A


def normalize_adj(A):
    """Chuẩn hóa đối xứng A_hat = D~^(-1/2) (A + I) D~^(-1/2)."""
    A_t = A + np.eye(A.shape[0])
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(A_t.sum(axis=1), 1e-8))
    return (A_t * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]


proteins = []
for cls_id, pids in PDB_BY_CLASS.items():
    for pid in pids:
        p = fetch_and_parse_pdb(pid, cls_id)
        p["A_rad"] = build_adjacency(p["dist_mat"], mode="radius", radius=8.0)
        p["A_knn"] = build_adjacency(p["dist_mat"], mode="knn", k=10)
        p["Ahat_rad"] = normalize_adj(p["A_rad"])
        p["Ahat_knn"] = normalize_adj(p["A_knn"])
        proteins.append(p)

total_nodes = sum(len(p["y_node"]) for p in proteins)
total_pos = int(sum(p["y_node"].sum() for p in proteins))
deg_rad = np.concatenate([p["A_rad"].sum(axis=1) for p in proteins])
deg_knn = np.concatenate([p["A_knn"].sum(axis=1) for p in proteins])

print(f"Đã tải thành công {len(proteins)} cấu trúc Protein thật!")
print(f"Tổng số residues (nodes): {total_nodes:,} | Functional: {total_pos:,} ({total_pos/total_nodes*100:.1f}%)")
print(f"Bậc nút trung bình — Fixed-Radius (8Å): {deg_rad.mean():.2f} ± {deg_rad.std():.2f} | k-NN (k=10): {deg_knn.mean():.2f} ± {deg_knn.std():.2f}")

# Vẽ Hình 1: Trực quan hóa dữ liệu (EDA)
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

cls_counts = [sum(1 for p in proteins if p["go_label"] == c) for c in range(4)]
cls_labels = [GO_CLASSES[c][1] for c in range(4)]
axes[0].bar(cls_labels, cls_counts, color=["#0F4C5C", "#1B8A8F", "#D96B27", "#3D7EA6"], width=0.58)
axes[0].set_title("Phân bổ 4 lớp Gene Ontology", fontsize=10, fontweight="bold", color="#0F4C5C")
axes[0].set_ylabel("Số Protein")
axes[0].tick_params(axis="x", labelsize=8.5, rotation=15)
axes[0].set_ylim(0, 9)
for i, v in enumerate(cls_counts):
    axes[0].text(i, v + 0.25, str(v), ha="center", fontweight="bold", fontsize=9)

axes[1].bar(["Non-Functional\n(Nhãn 0)", "Functional\n(Nhãn 1)"], [total_nodes - total_pos, total_pos],
            color=["#94A3B8", "#D96B27"], width=0.52)
axes[1].set_title("Mất cân bằng nhãn Residue", fontsize=10, fontweight="bold", color="#0F4C5C")
axes[1].set_ylabel("Số Residue")
axes[1].text(0, total_nodes - total_pos + 120, f"{total_nodes - total_pos:,}\n({100 - total_pos/total_nodes*100:.1f}%)", ha="center", fontsize=8.5, fontweight="bold")
axes[1].text(1, total_pos + 120, f"{total_pos:,}\n({total_pos/total_nodes*100:.1f}%)", ha="center", fontsize=8.5, fontweight="bold", color="#B45309")
axes[1].set_ylim(0, (total_nodes - total_pos) * 1.22)

bp = axes[2].boxplot([deg_rad, deg_knn], tick_labels=["Fixed-Radius\n(8.0 Å)", "k-NN\n(k = 10)"], patch_artist=True, widths=0.45)
for patch, col in zip(bp["boxes"], ["#1B8A8F", "#0F4C5C"]):
    patch.set_facecolor(col)
    patch.set_alpha(0.75)
for median in bp["medians"]:
    median.set_color("#F59E0B")
    median.set_linewidth(2.0)
axes[2].set_title("Phân bố bậc nút theo loại đồ thị", fontsize=10, fontweight="bold", color="#0F4C5C")
axes[2].set_ylabel("Bậc nút (số láng giềng 3D)")
axes[2].grid(axis="y", alpha=0.3)

plt.tight_layout()
save_or_show(fig, "fig_01_eda.png")


# =============================================================================
# PHẦN 3: CÀI ĐẶT & SO SÁNH 4 CẤU HÌNH MULTI-TASK GNN (GCN vs GAT × RADIUS vs KNN)
# =============================================================================
print("\n" + "=" * 72)
print("PHẦN 3: HUẤN LUYỆN & SO SÁNH GCN vs GAT TRÊN FIXED-RADIUS (8Å) VÀ k-NN (k=10)")
print("=" * 72)

# Chia tập phân tầng theo cấp Protein: mỗi lớp 5 Train + 2 Test (20 Train / 8 Test)
train_prots, test_prots = [], []
for cls_id in range(4):
    cls_list = [p for p in proteins if p["go_label"] == cls_id]
    train_prots.extend(cls_list[:5])
    test_prots.extend(cls_list[5:])

print(f"Chia tập phân tầng theo cấp Protein: {len(train_prots)} Train | {len(test_prots)} Test")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def compute_binary_metrics(y_true, y_prob, thr=0.5):
    """Tính F1-score, MCC (Matthews Correlation Coefficient) và ROC-AUC."""
    y_pred = (y_prob >= thr).astype(int)
    y_t = y_true.astype(int)
    tp = int(((y_pred == 1) & (y_t == 1)).sum())
    tn = int(((y_pred == 0) & (y_t == 0)).sum())
    fp = int(((y_pred == 1) & (y_t == 0)).sum())
    fn = int(((y_pred == 0) & (y_t == 1)).sum())

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0

    # ROC-AUC chính xác bằng quy tắc hình thang
    order = np.argsort(-y_prob)
    y_sorted = y_t[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return {"f1": f1, "mcc": mcc, "auc": auc, "precision": prec, "recall": rec}


def compute_macro_f1(y_true, y_pred, n_classes=4):
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1s.append(2 * p * r / max(p + r, 1e-8))
    return float(np.mean(f1s))


class MultiTaskProteinGNN:
    """
    Mô hình GNN Đa nhiệm (2 tầng GCN hoặc GAT + Residual):
      - Nhánh Node-level: Dự đoán xác suất functional residue P(y_i = 1)
      - Nhánh Graph-level: MeanPool || MaxPool -> Phân loại 4 lớp Gene Ontology
    """
    def __init__(self, in_dim=28, hidden_dim=32, num_classes=4, arch="gcn", seed=42):
        rng = np.random.default_rng(seed)
        self.arch = arch
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        # Khởi tạo trọng số Xavier
        self.params = {
            "W1": rng.normal(0, np.sqrt(2.0 / (in_dim + hidden_dim)), (in_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            "W2": rng.normal(0, np.sqrt(2.0 / (2 * hidden_dim)), (hidden_dim, hidden_dim)),
            "b2": np.zeros(hidden_dim),
            "W_node": rng.normal(0, np.sqrt(2.0 / (hidden_dim + 1)), (hidden_dim, 1)),
            "b_node": np.zeros(1),
            "W_graph": rng.normal(0, np.sqrt(2.0 / (2 * hidden_dim + num_classes)), (2 * hidden_dim, num_classes)),
            "b_graph": np.zeros(num_classes),
        }
        if arch == "gat":
            # Vector attention (a_src, a_dst) học tầm quan trọng của từng láng giềng
            self.params["a_src"] = rng.normal(0, 0.25, (hidden_dim,))
            self.params["a_dst"] = rng.normal(0, 0.25, (hidden_dim,))

        # Trạng thái Adam
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def _gat_attention(self, H, A_bin):
        """Tính ma trận trọng số chú ý alpha_ij = softmax_j(LeakyReLU(a_src^T h_i + a_dst^T h_j))."""
        A_self = A_bin + np.eye(A_bin.shape[0])
        s_src = H @ self.params["a_src"]
        s_dst = H @ self.params["a_dst"]
        E = s_src[:, None] + s_dst[None, :]
        E_act = np.where(E > 0, E, 0.2 * E)
        E_masked = np.where(A_self > 0, E_act, -1e9)
        E_masked = E_masked - E_masked.max(axis=1, keepdims=True)
        exp_e = np.where(A_self > 0, np.exp(E_masked), 0.0)
        alpha = exp_e / np.maximum(exp_e.sum(axis=1, keepdims=True), 1e-8)
        return alpha

    def forward(self, X, A_hat, A_bin):
        # Tầng 1: Lan truyền đặc trưng 3D
        Z1 = A_hat @ (X @ self.params["W1"]) + self.params["b1"]
        H1 = np.maximum(0.0, Z1)

        # Tầng 2: GCN hoặc GAT kèm Residual Connection chống Over-smoothing
        if self.arch == "gat":
            M2 = self._gat_attention(H1, A_bin)
        else:
            M2 = A_hat
        Z2 = M2 @ (H1 @ self.params["W2"]) + self.params["b2"]
        H2 = np.maximum(0.0, Z2) + 0.5 * H1

        # Nhánh 1 (Node-level): dự đoán functional residue
        node_logits = (H2 @ self.params["W_node"]).squeeze(-1) + self.params["b_node"][0]
        node_probs = sigmoid(node_logits)

        # Nhánh 2 (Graph-level): ghép MeanPool và MaxPool
        h_mean = H2.mean(axis=0)
        h_max = H2.max(axis=0)
        h_max_idx = H2.argmax(axis=0)
        g_feat = np.concatenate([h_mean, h_max])
        graph_logits = g_feat @ self.params["W_graph"] + self.params["b_graph"]
        graph_probs = softmax(graph_logits)

        cache = (X, A_hat, A_bin, M2, Z1, H1, Z2, H2, h_max_idx, g_feat, node_probs, graph_probs)
        return node_probs, graph_probs, cache

    def backward_and_step(self, batch_caches, batch_targets, pos_weight, lr=0.015, wd=1e-4):
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        B = len(batch_caches)

        for cache, (y_node, y_graph) in zip(batch_caches, batch_targets):
            X, A_hat, A_bin, M2, Z1, H1, Z2, H2, h_max_idx, g_feat, node_probs, graph_probs = cache
            N = X.shape[0]

            # Gradient nhánh Node-level (Weighted BCE Loss)
            w_n = np.where(y_node == 1, pos_weight, 1.0)
            d_nlogit = w_n * (node_probs - y_node) / N
            grads["W_node"] += (H2.T @ d_nlogit[:, None]) / B
            grads["b_node"] += np.array([d_nlogit.sum()]) / B
            dH2 = np.outer(d_nlogit, self.params["W_node"].squeeze(-1))

            # Gradient nhánh Graph-level (Cross-Entropy Loss)
            d_glogit = graph_probs.copy()
            d_glogit[y_graph] -= 1.0
            grads["W_graph"] += np.outer(g_feat, d_glogit) / B
            grads["b_graph"] += d_glogit / B

            dg_feat = self.params["W_graph"] @ d_glogit
            d_mean = dg_feat[: self.hidden_dim] / N
            d_max = dg_feat[self.hidden_dim :]
            dH2 += d_mean[None, :]
            for j in range(self.hidden_dim):
                dH2[h_max_idx[j], j] += d_max[j]

            # Lan truyền ngược qua Tầng 2 + Residual
            dZ2 = dH2 * (Z2 > 0)
            grads["b2"] += dZ2.sum(axis=0) / B
            H1_M2 = M2.T @ dZ2
            grads["W2"] += (H1.T @ H1_M2) / B
            dH1 = (H1_M2 @ self.params["W2"].T) + 0.5 * dH2

            # Cập nhật vector Attention cho GAT
            if self.arch == "gat":
                dM2 = dZ2 @ (H1 @ self.params["W2"]).T
                dE_soft = M2 * (dM2 - (dM2 * M2).sum(axis=1, keepdims=True))
                grads["a_src"] += (dE_soft.sum(axis=1) @ H1) / (B * N)
                grads["a_dst"] += (dE_soft.sum(axis=0) @ H1) / (B * N)

            # Lan truyền ngược qua Tầng 1
            dZ1 = dH1 * (Z1 > 0)
            grads["b1"] += dZ1.sum(axis=0) / B
            grads["W1"] += (X.T @ (A_hat.T @ dZ1)) / B

        # Bước cập nhật Adam kèm L2 regularization
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            g = np.clip(grads[k] + wd * self.params[k], -2.0, 2.0)
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g ** 2)
            m_hat = self.m[k] / (1 - beta1 ** self.t)
            v_hat = self.v[k] / (1 - beta2 ** self.t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def run_experiment(arch, graph_mode, epochs=120):
    """Huấn luyện và đánh giá 1 cấu hình (arch in {'gcn','gat'}, graph_mode in {'radius','knn'})."""
    a_key = "A_rad" if graph_mode == "radius" else "A_knn"
    ahat_key = "Ahat_rad" if graph_mode == "radius" else "Ahat_knn"

    # Trọng số lớp tự động cho bài toán mất cân bằng node
    y_all_train = np.concatenate([p["y_node"] for p in train_prots])
    pos_weight = float((y_all_train == 0).sum() / max((y_all_train == 1).sum(), 1))

    model = MultiTaskProteinGNN(in_dim=28, hidden_dim=32, num_classes=4, arch=arch, seed=SEED)
    for ep in range(epochs):
        caches, targets = [], []
        for p in train_prots:
            _, _, c = model.forward(p["X"], p[ahat_key], p[a_key])
            caches.append(c)
            targets.append((p["y_node"], p["go_label"]))
        model.backward_and_step(caches, targets, pos_weight=pos_weight, lr=0.015)

    # Tìm ngưỡng tối ưu theo MCC trên tập Train (tránh rò rỉ dữ liệu Test)
    tr_probs, tr_true = [], []
    for p in train_prots:
        np_p, _, _ = model.forward(p["X"], p[ahat_key], p[a_key])
        tr_probs.append(np_p)
        tr_true.append(p["y_node"])
    tr_probs = np.concatenate(tr_probs)
    tr_true = np.concatenate(tr_true)

    best_thr, best_tr_mcc = 0.5, -1.0
    for thr in np.linspace(0.35, 0.70, 36):
        m = compute_binary_metrics(tr_true, tr_probs, thr=thr)["mcc"]
        if m > best_tr_mcc:
            best_tr_mcc, best_thr = m, float(thr)

    # Đánh giá trên tập Test
    te_node_probs, te_node_true, te_g_pred, te_g_true = [], [], [], []
    per_protein_preds = {}
    for p in test_prots:
        np_p, gp_p, cache = model.forward(p["X"], p[ahat_key], p[a_key])
        te_node_probs.append(np_p)
        te_node_true.append(p["y_node"])
        te_g_pred.append(int(np.argmax(gp_p)))
        te_g_true.append(p["go_label"])
        per_protein_preds[p["pdb_id"]] = {"node_probs": np_p, "graph_probs": gp_p, "attn": cache[3]}

    te_node_probs = np.concatenate(te_node_probs)
    te_node_true = np.concatenate(te_node_true)
    te_g_pred = np.array(te_g_pred)
    te_g_true = np.array(te_g_true)

    node_m = compute_binary_metrics(te_node_true, te_node_probs, thr=best_thr)
    g_acc = float((te_g_pred == te_g_true).mean())
    g_f1 = compute_macro_f1(te_g_true, te_g_pred, n_classes=4)

    return {
        "name": f"{arch.upper()} + {'Fixed-Radius (8Å)' if graph_mode == 'radius' else 'k-NN (k=10)'}",
        "arch": arch,
        "graph_mode": graph_mode,
        "thr": best_thr,
        "graph_acc": g_acc,
        "graph_f1": g_f1,
        "node_f1": node_m["f1"],
        "node_mcc": node_m["mcc"],
        "node_auc": node_m["auc"],
        "per_protein": per_protein_preds,
    }


configs = [("gcn", "radius"), ("gcn", "knn"), ("gat", "radius"), ("gat", "knn")]
results = [run_experiment(a, g, epochs=120) for a, g in configs]

print(f"\n{'Cấu hình mô hình':<28} {'Graph Acc':>10} {'Graph F1':>10} {'Node F1':>10} {'Node MCC':>10} {'Node AUC':>10}")
print("-" * 82)
for r in results:
    print(f"{r['name']:<28} {r['graph_acc']:>10.3f} {r['graph_f1']:>10.3f} {r['node_f1']:>10.3f} {r['node_mcc']:>10.3f} {r['node_auc']:>10.3f}")

# Vẽ Hình 2: So sánh 4 cấu hình theo các chỉ số đánh giá
fig, ax = plt.subplots(figsize=(9.2, 4.0))
labels_m = [r["name"].replace(" + ", "\n+ ") for r in results]
x = np.arange(len(results))
w = 0.20

b1 = ax.bar(x - 1.5 * w, [r["graph_acc"] for r in results], w, label="Graph Accuracy", color="#0F4C5C")
b2 = ax.bar(x - 0.5 * w, [r["node_f1"] for r in results], w, label="Residue F1-score", color="#1B8A8F")
b3 = ax.bar(x + 0.5 * w, [r["node_mcc"] for r in results], w, label="Residue MCC", color="#D96B27")
b4 = ax.bar(x + 1.5 * w, [r["node_auc"] for r in results], w, label="Residue ROC-AUC", color="#64748B")

for bars in [b1, b2, b3, b4]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels_m, fontsize=9, fontweight="bold")
ax.set_ylim(0, 1.12)
ax.set_ylabel("Giá trị chỉ số")
ax.set_title("So sánh hiệu năng 4 cấu hình GNN (GCN vs GAT × Fixed-Radius vs k-NN)", fontsize=11, fontweight="bold", color="#0F4C5C")
ax.legend(ncol=4, loc="upper center", frameon=True, fontsize=8.5)
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
save_or_show(fig, "fig_02_comparison.png")


# =============================================================================
# PHẦN 4: TRỰC QUAN HÓA HEATMAP 3D & DIỄN GIẢI CASE STUDY
# =============================================================================
print("\n" + "=" * 72)
print("PHẦN 4: TRỰC QUAN HÓA HEATMAP 3D & DIỄN GIẢI CASE STUDY HỐC GẮN KẾT")
print("=" * 72)

# Chọn cấu hình có Residue MCC cao nhất
best_res = max(results, key=lambda r: r["node_mcc"])
print(f"Mô hình tốt nhất (theo MCC): {best_res['name']} (MCC = {best_res['node_mcc']:.3f}, F1 = {best_res['node_f1']:.3f})")

# Chọn Protein trong tập Test có cả F1 cá nhân cao và có tương tác xa trên chuỗi 1D
best_case = None
for p in test_prots:
    probs = best_res["per_protein"][p["pdb_id"]]["node_probs"]
    m_p = compute_binary_metrics(p["y_node"], probs, thr=best_res["thr"])
    pos_idx = np.where((p["y_node"] == 1) & (probs >= best_res["thr"]))[0]
    if len(pos_idx) == 0:
        continue
    # Tìm residue có xác suất cao nhất đồng thời có láng giềng 3D (<= 8Å) cách xa >= 15 vị trí chuỗi 1D
    for idx in pos_idx[np.argsort(-probs[pos_idx])]:
        far_1d_near_3d = [
            j for j in range(len(p["y_node"]))
            if p["dist_mat"][idx, j] <= 8.0 and abs(p["res_nums"][idx] - p["res_nums"][j]) >= 15
        ]
        if len(far_1d_near_3d) >= 2:
            score = m_p["mcc"] + 0.3 * float(probs[idx])
            if best_case is None or score > best_case[0]:
                best_case = (score, p, int(idx), far_1d_near_3d, m_p)
            break

_, case_p, target_i, long_range_nbrs, case_m = best_case
case_probs = best_res["per_protein"][case_p["pdb_id"]]["node_probs"]
pred_go = int(np.argmax(best_res["per_protein"][case_p["pdb_id"]]["graph_probs"]))

print(f"\n=== CASE STUDY: PROTEIN {case_p['pdb_id']} ===")
print(f"  Chức năng thật (GO):    {GO_CLASSES[case_p['go_label']][0]} — {GO_CLASSES[case_p['go_label']][1]}")
print(f"  Chức năng dự đoán (GO): {GO_CLASSES[pred_go][0]} — {GO_CLASSES[pred_go][1]}")
print(f"  Kết quả trên {case_p['pdb_id']}: Residue F1 = {case_m['f1']:.3f} | MCC = {case_m['mcc']:.3f} | AUC = {case_m['auc']:.3f}")
print(f"  Residue tiêu biểu: {case_p['res_names'][target_i]}-{case_p['res_nums'][target_i]} (Node #{target_i})")
print(f"    - Xác suất dự đoán P(functional) = {case_probs[target_i]:.3f} (Nhãn thật: Functional)")
print(f"    - Khoảng cách 3D tới Ligand      = {case_p['dist_to_lig'][target_i]:.2f} Å (nằm trong hốc gắn kết)")
print("    - Các láng giềng 3D (<= 8 Å) nhưng XA nhau trên chuỗi 1D (>= 15 vị trí):")
for j in long_range_nbrs[:5]:
    seq_gap = abs(case_p["res_nums"][target_i] - case_p["res_nums"][j])
    d3d = case_p["dist_mat"][target_i, j]
    lbl = "Functional" if case_p["y_node"][j] == 1 else "Normal"
    print(f"        * {case_p['res_names'][j]}-{case_p['res_nums'][j]}: cách {seq_gap} vị trí chuỗi 1D, chỉ cách {d3d:.2f} Å trong 3D ({lbl})")

# Vẽ Hình 3: Cấu trúc 3D thực tế vs Heatmap dự đoán của Protein Case Study
fig = plt.figure(figsize=(11.8, 4.8))
coords = case_p["coords"]
het = case_p["het_coords"]

ax1 = fig.add_subplot(121, projection="3d")
ax1.plot(coords[:, 0], coords[:, 1], coords[:, 2], color="#CBD5E1", lw=1.1, alpha=0.85)
norm_mask = case_p["y_node"] == 0
func_mask = case_p["y_node"] == 1
ax1.scatter(coords[norm_mask, 0], coords[norm_mask, 1], coords[norm_mask, 2], c="#64748B", s=16, alpha=0.35, label="Normal Residue")
ax1.scatter(coords[func_mask, 0], coords[func_mask, 1], coords[func_mask, 2], c="#DC2626", s=45, edgecolor="white", lw=0.4, label="Ground Truth Functional")
ax1.scatter(het[:, 0], het[:, 1], het[:, 2], c="#F59E0B", marker="D", s=40, edgecolor="#78350F", lw=0.5, label="Ligand (HETATM)")
ax1.set_title(f"Cấu trúc 3D thực tế — {case_p['pdb_id']} ({GO_CLASSES[case_p['go_label']][1]})", fontsize=10, fontweight="bold", color="#0F4C5C")
ax1.legend(loc="upper left", fontsize=7.5)
ax1.set_xlabel("X (Å)", fontsize=8); ax1.set_ylabel("Y (Å)", fontsize=8); ax1.set_zlabel("Z (Å)", fontsize=8)

ax2 = fig.add_subplot(122, projection="3d")
ax2.plot(coords[:, 0], coords[:, 1], coords[:, 2], color="#CBD5E1", lw=1.1, alpha=0.85)
sc = ax2.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=case_probs, cmap="YlOrRd", vmin=0.0, vmax=1.0, s=36, edgecolor="#334155", lw=0.25)
ax2.scatter([coords[target_i, 0]], [coords[target_i, 1]], [coords[target_i, 2]], c="#0F4C5C", marker="*", s=220, edgecolor="white", lw=0.8, label=f"Target {case_p['res_names'][target_i]}-{case_p['res_nums'][target_i]}")
cb = plt.colorbar(sc, ax=ax2, shrink=0.68, pad=0.08)
cb.set_label("Xác suất P(functional)", fontsize=8.5)
ax2.set_title(f"Heatmap 3D dự đoán ({best_res['name']})", fontsize=10, fontweight="bold", color="#0F4C5C")
ax2.legend(loc="upper left", fontsize=7.5)
ax2.set_xlabel("X (Å)", fontsize=8); ax2.set_ylabel("Y (Å)", fontsize=8); ax2.set_zlabel("Z (Å)", fontsize=8)

plt.tight_layout()
save_or_show(fig, "fig_03_3d_heatmap.png")

# Vẽ Hình 4: Đồ thị con cục bộ hốc gắn kết (minh họa tương tác tầm xa 1D -> gần 3D)
nbrs_all = np.where((case_p["dist_mat"][target_i] <= 8.0) & (case_p["dist_mat"][target_i] > 0))[0]
sub_nodes = [target_i] + list(nbrs_all[:10])
G_sub = nx.Graph()
for u in sub_nodes:
    G_sub.add_node(u)
for idx_a, u in enumerate(sub_nodes):
    for v in sub_nodes[idx_a + 1 :]:
        if case_p["dist_mat"][u, v] <= 8.0:
            G_sub.add_edge(u, v, dist=case_p["dist_mat"][u, v])

fig, ax = plt.subplots(figsize=(6.8, 4.2))
pos_sub = nx.spring_layout(G_sub, seed=SEED)
node_cols = []
for u in G_sub.nodes():
    if u == target_i:
        node_cols.append("#0F4C5C")
    elif u in long_range_nbrs:
        node_cols.append("#D96B27")
    elif case_p["y_node"][u] == 1:
        node_cols.append("#E76F51")
    else:
        node_cols.append("#94A3B8")

sub_labels = {u: f"{case_p['res_names'][u]}\n#{case_p['res_nums'][u]}" for u in G_sub.nodes()}
edge_cols = ["#D96B27" if (target_i in (u, v) and abs(case_p["res_nums"][u] - case_p["res_nums"][v]) >= 15) else "#CBD5E1" for u, v in G_sub.edges()]
edge_ws = [2.6 if c == "#D96B27" else 1.2 for c in edge_cols]

nx.draw(G_sub, pos_sub, ax=ax, labels=sub_labels, with_labels=True, node_color=node_cols,
        node_size=1350, edgecolors="#1E293B", linewidths=1.3, edge_color=edge_cols, width=edge_ws,
        font_size=7.8, font_weight="bold", font_color="white")
ax.set_title(
    f"Hốc gắn kết quanh {case_p['res_names'][target_i]}-{case_p['res_nums'][target_i]} ({case_p['pdb_id']})\n"
    "Cạnh cam đậm: Tương tác xa chuỗi 1D (>= 15 vị trí) nhưng gần trong 3D (<= 8 Å)",
    fontsize=9.5, fontweight="bold", color="#0F4C5C",
)
ax.margins(0.18)
save_or_show(fig, "fig_04_case_study.png")

# Lưu tóm tắt số liệu JSON (phục vụ kiểm khớp tuyệt đối với slide thuyết trình)
if FIG_DIR:
    summary = {
        "n_proteins": len(proteins),
        "total_nodes": total_nodes,
        "total_pos": total_pos,
        "pos_ratio": round(total_pos / total_nodes * 100, 2),
        "deg_rad_mean": round(float(deg_rad.mean()), 2),
        "deg_rad_std": round(float(deg_rad.std()), 2),
        "deg_knn_mean": round(float(deg_knn.mean()), 2),
        "deg_knn_std": round(float(deg_knn.std()), 2),
        "demo_H1": [[round(float(v), 3) for v in row] for row in H1_demo],
        "results": [
            {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items() if k != "per_protein"}
            for r in results
        ],
        "best_model": best_res["name"],
        "case_study": {
            "pdb_id": case_p["pdb_id"],
            "go_true": f"{GO_CLASSES[case_p['go_label']][0]} ({GO_CLASSES[case_p['go_label']][1]})",
            "go_pred": f"{GO_CLASSES[pred_go][0]} ({GO_CLASSES[pred_go][1]})",
            "f1": round(case_m["f1"], 3),
            "mcc": round(case_m["mcc"], 3),
            "auc": round(case_m["auc"], 3),
            "target_res": f"{case_p['res_names'][target_i]}-{case_p['res_nums'][target_i]}",
            "target_prob": round(float(case_probs[target_i]), 3),
            "dist_to_lig": round(float(case_p["dist_to_lig"][target_i]), 2),
            "long_range": [
                {
                    "res": f"{case_p['res_names'][j]}-{case_p['res_nums'][j]}",
                    "seq_gap": int(abs(case_p["res_nums"][target_i] - case_p["res_nums"][j])),
                    "dist_3d": round(float(case_p["dist_mat"][target_i, j]), 2),
                    "functional": bool(case_p["y_node"][j] == 1),
                }
                for j in long_range_nbrs[:5]
            ],
        },
    }
    with open(os.path.join(FIG_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n=> Hoàn tất toàn bộ quy trình Bài tập 11!")
