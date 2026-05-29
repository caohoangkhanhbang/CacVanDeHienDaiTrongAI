# Hướng dẫn chạy dự án PathISE

Tệp này hướng dẫn cách thiết lập môi trường và chạy nhanh các bước chính trong repo.

## Tổng quan nhanh
- File huấn luyện: `train_mil.py`
- Tính embedding (bắt buộc trước khi huấn luyện): `data_process/emb.py`
- Inference beam-search (tùy): `beam_search.py` (dùng package `swift`)

## Yêu cầu cơ bản
- Python 3.9 - 3.11
- Gói Python chính (thêm chi tiết trong `requirements.txt`): `torch`, `transformers`, `datasets`, `tqdm`, `wandb`, `networkx`, `numpy`, `torch-scatter`, `safetensors`, `pyarrow`
- Nếu chạy GPU: driver NVIDIA + CUDA tương thích với PyTorch bạn cài (ví dụ CUDA 11.8 với một số bản PyTorch hiện đại)
- RAM hệ thống: tối thiểu 16 GB, khuyến nghị 32 GB
- GPU khuyến nghị để huấn luyện / tính embedding lớn: VRAM >= 16 GB (ví dụ RTX 3090/4090, A100). Trên CPU sẽ rất chậm hoặc có thể OOM khi tải `gte-large-en-v1.5`.

## Kiểm tra nhanh máy của bạn
Kiểm tra PyTorch + GPU:

```bash
python -c "import torch; print('torch',torch.__version__); print('cuda',torch.cuda.is_available()); \
print('gpu_count',torch.cuda.device_count()); \
print('device_name', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

Thử load encoder (có thể OOM trên CPU):

```bash
cat > test_load_encoder.py << 'PY'
from model.text_encoder import GTELargeEN
enc = GTELargeEN(device='cpu')
print('Loaded encoder')
print(enc.embed(['hello world']).shape)
PY
python test_load_encoder.py
```

## Thiết lập môi trường (Windows example)
1. Tạo và kích hoạt virtualenv:

```powershell
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
```

2. Cài dependencies chung:

```powershell
pip install -r requirements.txt
```

3. Cài `torch` phù hợp (ví dụ CUDA 11.8):

```powershell
pip install "torch" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Nếu bạn không có GPU, cài bản CPU:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

4. `torch-scatter` cần wheel phù hợp với `torch`+`CUDA`. Nếu pip báo lỗi, dùng conda hoặc theo hướng dẫn chính thức:

```powershell
# Example (adjust the wheel url to match your torch+cuda):
pip install torch-scatter -f https://data.pyg.org/whl/torch-<torch+cu>.html

# Or with conda (often simpler on Windows):
conda install -c pyg -c conda-forge torch-scatter
```

## Chạy pipeline thử nghiệm

1. Tính embeddings (bắt buộc trước khi train):

```bash
python data_process/emb.py --dataset webqsp --text_encoder gte-large-en-v1.5
```

Lưu ý: model `Alibaba-NLP/gte-large-en-v1.5` sẽ được tải từ Hugging Face. Trên CPU sẽ rất chậm và có thể OOM.

2. Chạy huấn luyện (ví dụ một epoch, batch nhỏ để thử):

```bash
python train_mil.py --dataset webqsp --num_epochs 1 --train_batch_size 1 --eval_batch_size 1 --text_encoder_name gte-large-en-v1.5
```

3. Inference beam-search (nếu cần và đã cài `swift`):

```bash
python beam_search.py --ckpt_dir path/to/ckpt_dir --num_beams 5
```

## Lưu ý và khắc phục sự cố
- OOM khi load model: giảm batch size hoặc chạy trên máy có GPU nhiều VRAM, hoặc đổi sang encoder nhỏ hơn.
- `torch-scatter` import error: cần cài wheel tương thích với `torch` + CUDA; dùng conda để cài dễ hơn trên Windows.
- `wandb`: tùy chọn; nếu không muốn đăng nhập, bạn có thể tắt hoặc thay đổi code.
- `beam_search.py` dùng thư viện `swift` (không phải pip chuẩn) — chỉ cần nếu bạn dùng adapter/inference stack đó.

## Tùy chọn: dùng encoder nhỏ hơn để thử cục bộ
Nếu không có GPU, bạn có thể thay `GTELargeEN` bằng một model nhỏ hơn (ví dụ `sentence-transformers/all-MiniLM-L6-v2`) để chạy nhanh hơn. Tôi có thể giúp chỉnh `model/text_encoder.py` nếu bạn muốn.

---

Nếu bạn muốn, tôi có thể tạo thêm script cài đặt (CPU / GPU) hoặc sửa code để tự động dùng encoder nhỏ khi không có GPU. Chọn 1 trong các hành động đó để tôi tiếp tục.
