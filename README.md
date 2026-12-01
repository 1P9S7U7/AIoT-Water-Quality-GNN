# AIoT Water Quality Prediction Using Graph Neural Networks

Đồ án chuyên ngành giai đoạn 1 — HK261-DAGD1-049.

Sinh viên: Nguyễn Ngọc Phú (2212588)  
Giảng viên hướng dẫn: Nguyễn Quang Hùng

## Mục tiêu

Xây dựng nguyên mẫu dự báo chất lượng nước theo tuần bằng ST-GNN (Graph Convolution + GRU), sử dụng bốn chỉ số `pH`, `DO`, `CODMn`, `NH4N`, đồng thời mô phỏng Federated Learning với FedAvg trên ba client.

## Kết quả hiện tại

Pipeline đã chạy trên dataset thật và tạo 516 cửa sổ thời gian, mỗi cửa sổ gồm 8 tuần, 149 trạm và 4 biến. Dữ liệu được chia theo thời gian thành 412 cửa sổ train và 104 cửa sổ test. Ma trận kề có kích thước 149×149, đối xứng và có đường chéo bằng 1.

| Mô hình | MAE scaled | RMSE scaled | R² scaled |
|---|---:|---:|---:|
| GRU | 0.4620 | 0.7004 | 0.0810 |
| ST-GNN | 0.3336 | 0.5180 | 0.4973 |

Trong mô phỏng FedAvg với 3 client và 10 vòng, mean local loss giảm từ 1.3830 xuống 1.2318. Đây là loss cục bộ; checkpoint FedAvg vẫn cần được đánh giá trên test set trước khi kết luận về hiệu năng toàn cục.

## Cấu trúc repository

```text
AIoT-049/
├── data/
│   ├── raw/                 # dataset local, không commit lên GitHub
│   └── processed/           # metadata và artifact nhỏ; file NPZ lớn bị ignore
├── dashboard/               # dashboard HTML nguyên mẫu
├── docs/                    # báo cáo/ghi chú nếu bổ sung
├── reports/latex_report/    # source LaTeX và PDF báo cáo nếu copy vào đây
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

## Dữ liệu

Dataset gốc không được commit vì kích thước lớn và có thể có điều kiện sử dụng riêng. Đặt file tại:

```text
data/raw/full_dataset.csv
```

Sau đó chạy preprocessing:

```powershell
python -m src.data_pipeline `
  --input data/raw/full_dataset.csv `
  --output data/processed
```

Pipeline xử lý các giá trị `< DL` thành missing, căn chỉnh dữ liệu theo tuần, chọn trạm có đủ dữ liệu, nội suy trong miền quan sát, chuẩn hóa và tạo đồ thị k-NN theo khoảng cách địa lý.

## Huấn luyện

```powershell
python -m src.train `
  --data-dir data/processed `
  --model stgnn `
  --epochs 20

python -m src.train `
  --data-dir data/processed `
  --model gru `
  --epochs 20
```

## Mô phỏng FedAvg

```powershell
python -m src.federated `
  --data-dir data/processed `
  --rounds 10 `
  --clients 3 `
  --local-epochs 1
```

Phiên bản hiện tại là mô phỏng FedAvg bằng PyTorch, chưa phải Flower runtime chính thức. Flower Simulation là hướng phát triển tiếp theo; yêu cầu giai đoạn 1 hiện tại chỉ cần mô phỏng FedAvg.

## API và dashboard

```powershell
uvicorn src.api:app --reload
```

Mở `http://127.0.0.1:8000/docs`. Dashboard nguyên mẫu nằm tại `dashboard/index.html`.

## Báo cáo

Báo cáo LaTeX nằm trong bộ source bàn giao riêng. Khi đưa vào repository, đặt tại `reports/latex_report/` và biên dịch bằng XeLaTeX:

```powershell
cd reports/latex_report
xelatex main.tex
xelatex main.tex
```

## Giới hạn và công việc tiếp theo

Metric hiện tại là scaled metrics, chưa phải sai số theo đơn vị gốc. Client FedAvg hiện được chia theo cửa sổ dữ liệu, chưa hoàn toàn tương ứng với các đồ thị con địa lý trong kiến trúc mục tiêu. Cần bổ sung đánh giá global checkpoint FedAvg trên test set, metric theo từng chỉ số, inverse transform, nhiều seed và chia client theo cụm địa lý.

## Tái lập kết quả

Không commit dataset, checkpoint, file cache Python hoặc môi trường ảo. Người dùng cần chuẩn bị dataset local và chạy lại pipeline theo các lệnh trên. Mọi kết quả trong báo cáo phải được đối chiếu từ các file JSON trong `results/`.
