# Vietnamese NER with BiLSTM-CRF

Mô hình nhận dạng thực thể tiếng Việt dùng BiLSTM-CRF, kèm giao diện web để thử suy luận trực tiếp.

## Cài đặt

```powershell
python -m pip install -r requirements.txt
```

## Chạy webapp

```powershell
python app.py
```

Mở `http://127.0.0.1:8000`.

Checkpoint mặc định: `checkpoints/bilstm_crf/best.pt`. Có thể chọn checkpoint khác bằng biến môi trường `MODEL_CHECKPOINT`:

```powershell
$env:MODEL_CHECKPOINT = "checkpoints/test_run/best.pt"
python app.py
```

## Kiểm thử

```powershell
python -m pytest
```
