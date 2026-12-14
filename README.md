# AIoT Water Quality Prediction Using Graph Neural Networks

Đồ án chuyên ngành giai đoạn 1 — HK261-DAGD1-049.

## Mục tiêu

Xây dựng nguyên mẫu dự báo chất lượng nước theo tuần bằng ST-GNN (Graph Convolution + GRU), sử dụng bốn chỉ số `pH`, `DO`, `CODMn`, `NH4N`, đồng thời mô phỏng Federated Learning với FedAvg trên ba client.

## Kết quả mới nhất

Pipeline chạy trên dữ liệu thật và tạo 516 cửa sổ thời gian, mỗi cửa sổ gồm 8 tuần, 149 trạm và 4 biến. Dữ liệu được chia theo thời gian thành 412 cửa sổ train và 104 cửa sổ test. Các metric dưới đây được tính bằng `y_mask`, chỉ trên ô mục tiêu có quan sát thực tế.

| Mô hình | MAE scaled | RMSE scaled | R² scaled | MAE đơn vị gốc |
|---|---:|---:|---:|---:|
| GRU theo từng trạm | 0.4404 | 0.8022 | 0.7889 | 0.4689 |
| ST-GNN residual | 0.4400 | 0.7981 | 0.7911 | 0.4738 |
| FedAvg ST-GNN residual | 0.4375 | 0.7938 | 0.7934 | 0.4699 |

Kết quả ba seed 42, 43 và 44 cho thấy ST-GNN residual đạt R² scaled trung bình `0.7916 ± 0.0005`, còn GRU đạt `0.7895 ± 0.0006`. MAE gốc trung bình lần lượt là `0.4705 ± 0.0035` và `0.4658 ± 0.0036`. FedAvg 3 client ở seed 42 đạt R² `0.7934`; ablation 5 client đạt `0.7929`. Chênh lệch nhỏ nên chưa đủ kết luận GraphConv luôn tốt hơn; cần xem đồng thời nhiều metric và persistence baseline.

FedAvg dùng 20 vòng, 3 local epoch, mini-batch 32 và client theo subgraph địa lý. Mean local loss giảm từ 2.8686 ở vòng 1 xuống 1.1327 ở vòng 20; giá trị thấp nhất là 1.1264 ở vòng 19. Checkpoint global có R² scaled 0.7934 trên test mask.

## Cấu trúc repository

```text
AIoT-049/
├── data/
│   ├── raw/                 # dataset local, không commit lên GitHub
│   └── processed/           # metadata và artifact nhỏ; file NPZ lớn bị ignore
├── dashboard/               # dashboard HTML đọc dữ liệu qua API
├── docs/
│   └── architecture/        # sơ đồ kiến trúc draw.io/XML
├── results/                 # metrics/history JSON; checkpoint bị ignore
├── src/
│   ├── data_pipeline.py
│   ├── models.py
│   ├── train.py
│   ├── federated.py
│   └── api.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Cài đặt trên Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dữ liệu và mask

Dataset gốc đặt tại `data/raw/full_dataset.csv`. Chạy preprocessing:

```powershell
python -m src.data_pipeline `
  --input data/raw/full_dataset.csv `
  --output data/processed
```

Pipeline chuyển `< DL` thành missing, tạo `y_mask` trước khi điền, fit scaler trên train, nội suy/điền median chỉ trong train và forward-fill theo quá khứ ở test. `GraphConv` chuẩn hóa adjacency đối xứng trong lúc chạy.

## Huấn luyện centralized

```powershell
python -m src.train --data-dir data/processed --model stgnn --epochs 60 --batch 32 --seed 42
python -m src.train --data-dir data/processed --model gru --epochs 60 --batch 32 --seed 42
```

## Mô phỏng FedAvg

```powershell
python -m src.federated `
  --data-dir data/processed `
  --rounds 20 `
  --clients 3 `
  --local-epochs 3 `
  --batch 32 `
  --seed 42
```

KMeans chia 149 trạm theo latitude/longitude thành các subgraph client. Các file `results/*.json` là nguồn số liệu chuẩn cho báo cáo.

Persistence baseline dùng giá trị cuối cùng trong cửa sổ lookback đạt R² scaled `0.7779`, MAE gốc `0.4363` và RMSE gốc `0.9070`. ST-GNN residual vượt persistence về R²/RMSE nhưng MAE gốc cao hơn nhẹ. Dữ liệu có tỷ lệ missing khoảng 31,0–31,2% tùy chỉ số. ST-GNN residual có 7.012 tham số, payload khoảng 27,39 KB mỗi client mỗi chiều truyền; tổng ước tính 3,21 MB cho 3 client × 20 vòng cả upload/download và 5,35 MB cho 5 client.

```powershell
uvicorn src.api:app --reload
```

Mở `http://127.0.0.1:8000/dashboard/` để xem dashboard live, hoặc `http://127.0.0.1:8000/docs` để xem API. Dashboard đọc metadata, số trạm, metric ba mô hình và lịch sử loss FedAvg qua `fetch()`.

## Báo cáo

Source LaTeX nằm trong `docs/latex_report/`. Các bảng kết quả cần được đối chiếu trực tiếp với `results/stgnn_metrics.json`, `results/gru_metrics.json`, `results/fedavg_metrics.json` và `results/fedavg_history.json`.

## Giới hạn

Các kết quả chính đã được chạy trên ba seed 42, 43 và 44; kết quả seed 43 và 44 nằm trong `results/seed_43` và `results/seed_44`. Flower runtime chính thức và cảnh báo theo QCVN vẫn là hướng phát triển tiếp theo.
