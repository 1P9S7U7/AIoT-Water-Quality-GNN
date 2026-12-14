# Dataset input

Đặt dataset thật tại:

```text
data/raw/full_dataset.csv
```

Dataset không được commit lên GitHub vì kích thước lớn. Các cột bắt buộc:

- `MonitoringLocationIdentifier`
- `LongitudeMeasure_WGS84`
- `LatitudeMeasure_WGS84`
- `MonitoringDate`
- `IndicatorsName`
- `Value`
- `Unit`
- `SourceProvider`

Chạy preprocessing từ thư mục gốc:

```powershell
python -m src.data_pipeline --input data/raw/full_dataset.csv --output data/processed
```
