"""Điểm khởi chạy toàn bộ pipeline Bài tập 11 (tải PDB, huấn luyện, so sánh & trực quan hóa)."""

import os

from src.config import ExperimentConfig
from src.data_loader import (
    build_datasets_by_mode,
    load_protein_records,
    stratified_protein_split,
)
from src.train_eval import run_all_comparisons
from src.visualize import (
    analyze_case_study,
    plot_3d_protein_heatmap,
    plot_dataset_eda,
    plot_model_comparison,
)


def main() -> None:
    cfg = ExperimentConfig()
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("1. Đang tải và tiền xử lý dữ liệu cấu trúc Protein (.pdb) từ RCSB PDB...")
    records = load_protein_records(cfg)
    print(f"-> Đã tải và xử lý thành công {len(records)} cấu trúc protein hợp lệ.")

    datasets_by_mode = build_datasets_by_mode(records, cfg)
    train_idx, val_idx, test_idx = stratified_protein_split(records, seed=cfg.seed)
    print(f"-> Chia tập dữ liệu (Train/Val/Test): {len(train_idx)}/{len(val_idx)}/{len(test_idx)} proteins.")

    print("\n2. Vẽ biểu đồ khám phá dữ liệu (EDA)...")
    plot_dataset_eda(
        records,
        datasets_by_mode,
        save_path=os.path.join(cfg.output_dir, "01_dataset_eda.png"),
    )

    print("\n3. Huấn luyện và so sánh 4 cấu hình: (GCN, GAT) x (Fixed-Radius 8Å, k-NN k=10)...")
    df_summary, results = run_all_comparisons(
        datasets_by_mode, train_idx, val_idx, test_idx, cfg
    )
    print("\n=== BẢNG KẾT QUẢ SO SÁNH (F1-SCORE & MCC) ===")
    print(df_summary.to_string(index=False))
    df_summary.to_csv(os.path.join(cfg.output_dir, "model_comparison.csv"), index=False)

    plot_model_comparison(
        df_summary,
        save_path=os.path.join(cfg.output_dir, "02_model_comparison.png"),
    )

    # Chọn mô hình có Residue MCC cao nhất để vẽ Heatmap 3D và phân tích Case Study
    best_row = df_summary.sort_values(by="Residue MCC", ascending=False).iloc[0]
    best_name = best_row["Model & Graph"]
    best_res = results[best_name]
    print(f"\n4. Mô hình tốt nhất theo Residue MCC: {best_name}")

    sample_data = best_res["test_list"][0]
    probs = plot_3d_protein_heatmap(
        sample_data,
        best_res["model"],
        save_path=os.path.join(cfg.output_dir, "03_protein_3d_heatmap.png"),
        interactive_html=os.path.join(cfg.output_dir, "03_protein_3d_heatmap.html"),
    )
    analyze_case_study(sample_data, probs, threshold=best_res["threshold"])


if __name__ == "__main__":
    main()
