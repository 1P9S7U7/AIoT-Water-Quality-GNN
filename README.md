# AIoT Water Quality Prediction Using Graph Neural Networks

Đồ án chuyên ngành giai đoạn 1 — **HK261-DAGD1-049**.

## Mục tiêu

Xây dựng nguyên mẫu dự báo chất lượng nước theo tuần bằng **ST-GNN residual** (`GraphConv` chuẩn hóa đối xứng + kết nối dư + `GRU`) trên 4 chỉ số `pH`, `DO`, `CODMn`, `NH4N`, đồng thời mô phỏng **Federated Learning (FedAvg)** trên các subgraph địa lý (3 client và thử nghiệm mở rộng 5 client) và cung cấp RESTful API kèm Dashboard trực quan hóa.

## Kết quả mới nhất

Pipeline chạy trên dữ liệu thật tạo **516 cửa sổ thời gian**, mỗi cửa sổ gồm **8 tuần**, **149 trạm** và **4 biến**. Dữ liệu được chia theo trình tự thời gian thành **412 cửa sổ train** và **104 cửa sổ test**. Mọi hàm mất mát và độ đo dưới đây đều được tính bằng `y_mask` chỉ trên các ô mục tiêu có quan sát thực tế (tỷ lệ thiếu dữ liệu gốc khoảng `31,0% – 31,2%`).

### Tổng hợp đa seed (42, 43, 44)

| Mô hình | MAE scaled | RMSE scaled | R² scaled | MAE đơn vị gốc | RMSE đơn vị gốc |
|---|---:|---:|---:|---:|---:|
| Persistence baseline | **0.4186** | 0.8229 | 0.7779 | **0.4363** | 0.9070 |
| GRU theo từng trạm (3 seeds) | 0.4384 ± 0.0019 | 0.8011 ± 0.0011 | 0.7895 ± 0.0006 | 0.4658 ± 0.0036 | 0.8953 ± 0.0028 |
| ST-GNN residual (3 seeds) | 0.4389 ± 0.0010 | 0.7972 ± 0.0010 | 0.7916 ± 0.0005 | 0.4705 ± 0.0035 | 0.8950 ± 0.0054 |
| FedAvg ST-GNN 3 client (3 seeds) | 0.4355 ± 0.0017 | **0.7944 ± 0.0006** | **0.7930 ± 0.0003** | 0.4639 ± 0.0053 | 0.8923 ± 0.0015 |
| FedAvg ST-GNN 5 client (seed 42) | 0.4365 | 0.7946 | 0.7929 | 0.4640 | **0.8873** |

### Kết quả đơn lẻ tại Seed 42

| Mô hình | MAE scaled | RMSE scaled | R² scaled | MAE đơn vị gốc |
|---|---:|---:|---:|---:|
| GRU theo từng trạm | 0.4404 | 0.8022 | 0.7889 | 0.4689 |
| ST-GNN residual | 0.4400 | 0.7981 | 0.7911 | 0.4738 |
| FedAvg ST-GNN residual (3 clients) | 0.4375 | 0.7938 | 0.7934 | 0.4699 |

- FedAvg (3 client, 20 vòng, 3 local epoch, batch 32) ở seed 42 có `mean_local_loss` giảm từ `2.8686` (vòng 1) xuống `1.1327` (vòng 20), đạt cực tiểu `1.1264` ở vòng 19 và R² scaled `0.7934` trên tập test.
- Chênh lệch giữa ST-GNN residual và GRU còn nhỏ ($\Delta R^2 \approx +0.0021$), nên cần đánh giá đồng thời nhiều độ đo và đối chiếu với Persistence baseline.
- `STGNN` có **7.012 tham số** (`GRUBaseline` có **3.780 tham số**); payload trọng số khoảng **27,39 KB/client/chiều**, tương đương ước tính **3,21 MB** cho 3 client × 20 vòng (upload + download) và **5,35 MB** cho 5 client.

## Cấu trúc repository

```text
AIoT-Water-Quality-GNN/
├── dashboard/
│   └── index.html                  # Giao diện web tĩnh (Chart.js) đọc API qua fetch()
├── data/
│   ├── raw/
│   │   └── README.md               # Hướng dẫn định dạng dataset gốc (CSV bị .gitignore)
│   └── processed/
│       ├── metadata.json           # Tham số pipeline và danh sách trạm/tuần
│       └── stations.csv            # 149 trạm quan trắc kèm tọa độ WGS84 (*.npz bị .gitignore)
├── docs/
│   └── architecture/
│       └── Kien_truc_049_v4.drawio.xml  # Sơ đồ kiến trúc tổng thể tham khảo (GĐ1 + GĐ2)
├── results/
│   ├── gru_metrics.json            # Kết quả GRU (seed 42)
│   ├── stgnn_metrics.json          # Kết quả ST-GNN residual (seed 42)
│   ├── fedavg_metrics.json         # Kết quả FedAvg 3 client (seed 42)
│   ├── fedavg_history.json         # Lịch sử loss 20 vòng FedAvg (seed 42)
│   ├── multi_seed_summary.json     # Tổng hợp kết quả 3 seed (42, 43, 44) và ablation 5 client
│   ├── report_stats.json           # Thống kê EDA, ma trận tương quan, Persistence & payload
│   ├── seed_43/                    # Kết quả GRU, ST-GNN, FedAvg cho seed 43
│   ├── seed_44/                    # Kết quả GRU, ST-GNN, FedAvg cho seed 44
│   ├── ablation_clients5/          # Kết quả FedAvg 5 client (seed 42)
│   └── figures/                    # Biểu đồ tái lập từ results/*.json
├── scripts/
│   ├── run_experiments.ps1         # Script tái lập thực nghiệm seed 43, 44 & ablation 5 client
│   ├── report_stats.py             # Tính EDA, tương quan, Persistence baseline & payload
│   ├── aggregate_results.py        # Tổng hợp multi_seed_summary.json
│   └── plot_results.py             # Vẽ 4 biểu đồ báo cáo từ kết quả JSON
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py            # Tiền xử lý chống rò rỉ (y_mask, scaler trên train, k-NN graph)
│   ├── models.py                   # GraphConv, STGNN residual, GRUBaseline
│   ├── train.py                    # Huấn luyện tập trung & tính masked metrics
│   ├── federated.py                # Mô phỏng FedAvg theo subgraph địa lý (KMeans)
│   └── api.py                      # RESTful API FastAPI & mount /dashboard
├── tests/
│   └── test_smoke.py               # Kiểm thử nhanh pipeline, mô hình, FedAvg và API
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

## Dữ liệu và tiền xử lý chống rò rỉ

Đặt dataset gốc tại `data/raw/full_dataset.csv` (chi tiết xem [data/raw/README.md](data/raw/README.md)). Chạy preprocessing từ thư mục gốc:

```powershell
python -m src.data_pipeline `
  --input data/raw/full_dataset.csv `
  --output data/processed
```

Pipeline chuyển `< DL` thành `NaN`, tạo `y_mask` trước khi điền khuyết, chia train/test theo trình tự thời gian (412/104 cửa sổ), fit `StandardScaler` và nội suy/điền median chỉ trên phần train, đồng thời chỉ dùng `forward-fill` từ quá khứ ở phần test. `GraphConv` chuẩn hóa đối xứng ma trận kề $\hat{A} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ trực tiếp trong `forward()`.

## Huấn luyện và mô phỏng thực nghiệm

### Huấn luyện tập trung (Seed 42)

```powershell
python -m src.train --data-dir data/processed --model stgnn --epochs 60 --batch 32 --seed 42
python -m src.train --data-dir data/processed --model gru --epochs 60 --batch 32 --seed 42
```

### Mô phỏng FedAvg (Seed 42)

```powershell
python -m src.federated `
  --data-dir data/processed `
  --rounds 20 `
  --clients 3 `
  --local-epochs 3 `
  --batch 32 `
  --seed 42
```

KMeans chia 149 trạm theo `(latitude, longitude)` thành các subgraph client.

### Tái lập thực nghiệm đa seed, ablation, thống kê và biểu đồ

```powershell
.\scripts\run_experiments.ps1
python scripts/plot_results.py
```

`run_experiments.ps1` chạy thêm seed `43`, `44`, kịch bản ablation `5 clients` (`results/ablation_clients5/`), rồi gọi `scripts/report_stats.py` và `scripts/aggregate_results.py` để tạo `results/report_stats.json` và `results/multi_seed_summary.json`. `scripts/plot_results.py` đọc các file JSON để xuất 4 biểu đồ vào `results/figures/`.

### Kiểm thử nhanh (Smoke Tests)

```powershell
python -m unittest discover -s tests -v
```

## Khởi chạy API và Dashboard

```powershell
uvicorn src.api:app --reload
```

- Dashboard trực quan: `http://127.0.0.1:8000/dashboard/`
- Tài liệu Swagger UI: `http://127.0.0.1:8000/docs`
- Các endpoint chính: `GET /`, `GET /health`, `GET /metadata`, `GET /stations`, `GET /metrics/{model_name}`, `GET /federated`.

## Đối chiếu số liệu cho báo cáo

Báo cáo LaTeX được biên soạn riêng trên Overleaf (không lưu trong repository này). Toàn bộ số liệu và bảng kết quả trong báo cáo được đối chiếu trực tiếp từ các tệp JSON chuẩn trong thư mục `results/`:

- `results/gru_metrics.json`, `results/stgnn_metrics.json`, `results/fedavg_metrics.json`, `results/fedavg_history.json`
- `results/seed_43/`, `results/seed_44/`, `results/ablation_clients5/`
- `results/multi_seed_summary.json`, `results/report_stats.json`

## Giới hạn và hướng phát triển

- Giai đoạn 1 mô phỏng FedAvg bằng PyTorch trong một tiến trình; `flwr` (Flower runtime Client–Server qua gRPC), `TimescaleDB`, `MQTT/LoRaWAN`, `JWT/WebSocket`, bản đồ địa lý và cảnh báo theo **QCVN 08:2023/BTNMT** là các hạng mục triển khai trong Giai đoạn 2.
- Đồ thị không gian hiện mới dựa trên khoảng cách địa lý Haversine $k$-NN; dữ liệu `CODMn` và `NH4N` có giá trị ngoại lai lớn làm tăng HAE đơn vị gốc.
