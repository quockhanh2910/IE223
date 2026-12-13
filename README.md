# Bài tập 11: Graph Neural Networks in Predicting Protein Function and Functionally-important Residues

Đồ án môn **Phân tích và Mô hình Mạng xã hội** — Ứng dụng Graph Neural Networks (GCN & GAT) trên dữ liệu cấu trúc 3D Protein từ **RCSB PDB** và nhãn chức năng **Gene Ontology (GO)**.

## Cấu trúc thư mục

```text
bai_tap_11_gnn_protein/
├── BaiTap11_Protein_GNN_Colab.ipynb   # Notebook chạy trực tiếp 1-click trên Google Colab
├── main.py                            # Script chạy toàn bộ pipeline từ terminal
├── requirements.txt                   # Các thư viện Python cần thiết
├── README.md                          # Hướng dẫn sử dụng
├── src/
│   ├── __init__.py
│   ├── config.py                      # Danh sách PDB IDs, nhãn GO, siêu tham số
│   ├── data_loader.py                 # Tải .pdb từ RCSB, trích xuất đặc trưng (Biopython) & dựng đồ thị PyG
│   ├── models.py                      # Kiến trúc Multi-Task ProteinGCN & ProteinGAT
│   ├── train_eval.py                  # Huấn luyện, tối ưu, đánh giá F1-score & MCC
│   └── visualize.py                   # Vẽ biểu đồ EDA, so sánh model, Heatmap 3D cấu trúc Protein
└── report/
    ├── BaoCao_BaiTap11_Protein_GNN.md # Báo cáo đồ án đầy đủ dạng Markdown
    └── BaoCao_BaiTap11_Protein_GNN.docx # Báo cáo đồ án dạng Word (.docx)
```

## Hướng dẫn chạy trên Google Colab (Khuyên dùng)

1. Mở [Google Colab](https://colab.research.google.com/).
2. Chọn **File → Upload notebook** và tải lên file `BaiTap11_Protein_GNN_Colab.ipynb`.
3. (Khuyên dùng) Chọn **Runtime → Change runtime type → T4 GPU** (tuy nhiên CPU vẫn chạy tốt trong ~1–2 phút).
4. Nhấn **Runtime → Run all**. Notebook sẽ tự động cài đặt `torch_geometric`, `biopython`, tải dữ liệu `.pdb` thật từ RCSB PDB, huấn luyện 4 biến thể mô hình (`GCN` / `GAT` × `Fixed-Radius` / `k-NN`), in bảng so sánh **F1-score & MCC**, vẽ **Heatmap 3D** và xuất case study diễn giải.
