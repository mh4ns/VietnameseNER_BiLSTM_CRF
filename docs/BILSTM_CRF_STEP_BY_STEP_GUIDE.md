# 📘 Hướng Dẫn Toàn Diện Từng Bước (Step 1 → Step 12): BiLSTM-CRF cho Vietnamese NER

> Tài liệu kỹ thuật thực chiến cho đồ án **Vietnamese NER (PhoNER_COVID19)**, bám sát **100% mã nguồn thực tế** trong repository (`src/`, `scripts/`, `configs/`, `tests/`, `checkpoints/`).
> Mỗi bước trình bày thống nhất 4 phần: **Mục tiêu & Tư duy (kèm công thức) → Giải thích code thực tế → Lệnh kiểm thử & Kết quả thực tế → Lỗi thường gặp & Cách debug**.

---

## 0. Bản Đồ Kiến Trúc Tổng Thể & Luồng Kích Thước Tensor

### Sơ đồ Pipeline End-to-End

```text
Văn bản / File CoNLL (.conll)
   │  Bước 1–2: read_conll() -> normalize_text() [NFC] -> iob1_to_iob2()
   ▼
Danh sách câu: List[Tuple[List[str], List[str]]]
   │  Bước 3: build_vocabs(train) -> word_vocab (PAD=0, UNK=1), char_vocab, tag_to_id (O=0)
   │  Bước 4: build_embedding_matrix() -> Word2Vec/FastText [V, 300] (hoặc khởi tạo ngẫu nhiên)
   ▼
Bước 5: NERDataset + make_collate() -> Dynamic Padding per batch
   ├── words   [B, T]     (torch.long)
   ├── chars   [B, T, L]  (torch.long, cắt tối đa max_word_len = 40)
   ├── tags    [B, T]     (torch.long)
   ├── mask    [B, T]     (torch.bool, True với token thật)
   └── lengths [B]        (torch.long, số token thật mỗi câu)
   ▼
┌─────────────────────────── MÔ HÌNH BiLSTMCRF (Bước 6–9) ───────────────────────────┐
│                                                                                    │
│  words [B, T] ─(word_dropout khi train)─▶ nn.Embedding(V, 300) ────▶ [B, T, 300]   │
│                                                                        │           │
│  chars [B, T, L] ─▶ CharCNN / CharBiLSTM (mask pad char + zero all-pad)─▶ [B, T, 50]│
│                                                                        │           │
│                     concat(dim=-1) ────────────────────────────────▶ [B, T, 350]   │
│                          │                                                         │
│                     Dropout(0.33) ─▶ pack_padded_sequence ─▶ BiLSTM (2 layers,     │
│                     hidden=256/chiều) ─▶ pad_packed_sequence ──────▶ [B, T, 512]   │
│                          │                                                         │
│                     Dropout(0.33) ─▶ nn.Linear(512, K) ────────────▶ emissions     │
│                                                                       [B, T, K]    │
│                          │                                                         │
│        ┌─────────────────┴─────────────────┐                                       │
│        ▼ (use_crf = True)                  ▼ (use_crf = False: Softmax baseline)   │
│  Linear-chain CRF                   Masked Cross-Entropy / argmax                  │
│  - Train: NLL = log Z(X) - s(X, y*) - Train: F.cross_entropy(em[mask], tags[mask]) │
│  - Eval:  Viterbi decode            - Eval:  emissions.argmax(dim=-1)              │
│  - (+ BIO constraints nếu bật)                                                     │
└────────────────────────────────────────────────────────────────────────────────────┘
   │  Bước 10: scripts/train_bilstm.py (Adam + grad clip 5.0 + early stopping theo Dev F1)
   ▼
Checkpoint (`best.pt`, weights_only=True) + `metrics.json` + `test_pred.tsv`
   │  Bước 11: src/evaluation/metrics.py (seqeval strict IOB2) + scripts/analyze_oov.py
   │  Bước 12: src/models/bilstm_crf/inference.py (BiLSTMCRFPredictor: .predict & .predict_entities)
   ▼
Sản phẩm đầu ra: Span-level Strict F1, Phân tích In-Vocab vs OOV, API Suy luận cho Web Demo
```

### Bảng Luồng Kích Thước Tensor End-to-End (Cấu hình `configs/bilstm_crf.yaml`)

| Giai đoạn / Lớp | Đầu vào | Đầu ra (Shape) | Kiểu dữ liệu | Ghi chú kỹ thuật |
|---|---|---|---|---|
| `make_collate()` | Batch $B$ câu | `words`: `[B, T]`, `chars`: `[B, T, L]` | `torch.long` | $T = \max(\text{lengths})$, $L \le 40$ (`max_word_len`) |
| `word_emb` | `words [B, T]` | `[B, T, 300]` | `torch.float32` | `padding_idx=0`; `word_dropout=0.05` chỉ khi `training` |
| `char_enc` (`CharCNN`) | `chars [B, T, L]` | `[B, T, 50]` | `torch.float32` | Mask ký tự pad (`-1e9` trước max-pool) + zero từ toàn pad |
| `torch.cat` + `drop_in` | `[B, T, 300]` & `[B, T, 50]` | `[B, T, 350]` | `torch.float32` | Nếu `use_char=False` thì chỉ còn `[B, T, 300]` |
| `lstm` (2 layers, bidir) | `[B, T, 350]` + `lengths.cpu()` | `[B, T, 512]` | `torch.float32` | $2 \times \text{hidden} = 2 \times 256 = 512$; pack/unpack bỏ qua pad |
| `fc` (`nn.Linear`) | `[B, T, 512]` | `emissions [B, T, K]` | `torch.float32` | Trên PhoNER_COVID19 (`word/train.conll`): $K = 20$ nhãn |
| `CRF.forward` / `decode` | `emissions [B, T, K]`, `mask [B, T]` | Loss scalar / `List[List[int]]` | `float` / `int` | Độ phức tạp Forward & Viterbi: $O(T \cdot K^2)$ |

> 💡 Lưu ý: Để kiểm thử nhanh trên CPU, `configs/test_run.yaml` dùng `dim=128`, `char_dim=24`, `char_filters=32`, `hidden=64`, `num_layers=1` (nên concat ra `[B, T, 160]` và BiLSTM ra `[B, T, 128]`), chạy 2 epochs.

---

## BƯỚC 1 — Hiểu Dữ Liệu CoNLL, Nhãn BIO & Khám Phá Dữ Liệu (EDA)

### 1.1. Mục tiêu & Tư duy
Trước khi xây mô hình, ta phải nắm rõ định dạng dữ liệu CoNLL, hệ thống nhãn chuỗi **IOB2 (BIO)** và phân bố thực tế của **PhoNER_COVID19**.

Trong bài toán gán nhãn chuỗi (Sequence Labeling), mỗi token $w_t$ nhận một nhãn BIO:
- **`B-TYPE` (Begin)**: Token đầu tiên của thực thể loại `TYPE`.
- **`I-TYPE` (Inside)**: Token tiếp theo thuộc **cùng** thực thể `TYPE`.
- **`O` (Outside)**: Token không thuộc thực thể nào.

**Quy tắc hợp lệ BIO:** Chuỗi nhãn IOB2 chuẩn **không bao giờ** cho phép `I-X` đứng ở vị trí đầu câu ($t=0$), đứng ngay sau `O`, hoặc đứng sau `B-Y` / `I-Y` với $Y \neq X$.

**Đặc thù PhoNER_COVID19:**
- Có hai cấp độ token trong `data/processed/`: `word/` (từ ghép nối bằng `_`, ví dụ `Bệnh_viện`, `Hà_Nội`) và `syllable/` (âm tiết rời).
- Miền y tế gồm **10 loại thực thể**: `AGE`, `DATE`, `GENDER`, `JOB`, `LOCATION`, `NAME`, `ORGANIZATION`, `PATIENT_ID`, `SYMPTOM_AND_DISEASE`, `TRANSPORTATION`. Không được hard-code 4 nhãn PER/LOC/ORG/MISC.

### 1.2. Giải thích code thực tế
- [`scripts/download_data.py`](../scripts/download_data.py): Tải file CoNLL gốc từ `VinAIResearch/PhoNER_COVID19` về `data/raw/phoner_covid19/{word,syllable}/{train,dev,test}.conll`, gọi `process_conll_file()` để chuẩn hóa NFC + IOB2 và ghi ra `data/processed/{word,syllable}/{train,dev,test}.conll`.
- [`notebooks/eda.py`](../notebooks/eda.py): Hàm `analyze_split()` dùng `read_conll()` thống kê số câu, số token, từ vựng duy nhất, độ dài câu (Mean, Median, p95, Max, tỉ lệ $> 100$ tokens), phân bố nhãn, đếm số chuyển tiếp `I-` bất hợp lệ và tính OOV rate của Dev/Test so với Train.

### 1.3. Lệnh kiểm thử & Kết quả thực tế
```powershell
.venv\Scripts\python.exe notebooks/eda.py
```

| Tập (`data/processed/word/`) | Số câu | Tokens | Vocab duy nhất (lower) | Độ dài (Mean / Med / p95 / Max) | Câu > 100 tokens | Nhãn `'O'` | Vi phạm BIO | Token OOV rate |
|---|---|---|---|---|---|---|---|---|
| `train.conll` | 5,027 | 132,511 | 4,671 | 26.36 / 24.0 / 50.0 / 161 | 4 (0.08%) | 104,750 (79.05%) | 0 | — |
| `dev.conll` | 2,000 | 56,283 | 3,914 | 28.14 / 25.0 / 54.0 / 138 | 2 (0.10%) | 42,166 (74.92%) | 0 | **2.33%** (1,312 / 56,283) |
| `test.conll` | 3,000 | 85,678 | 4,946 | 28.56 / 26.0 / 55.0 / 162 | 7 (0.23%) | 63,546 (74.17%) | 0 | **2.65%** (2,269 / 85,678) |

### 1.4. Lỗi thường gặp & Cách debug
- **Lệch số cột CoNLL:** VLSP thường có 4 cột (`word POS chunk NER`), PhoNER có 2 cột (`word NER`). Luôn truyền `token_col=0, tag_col=-1` trong `read_conll()`.
- **Ảo giác từ token accuracy:** Vì `'O'` chiếm tới 74%–79% token, một mô hình đoán toàn `'O'` vẫn đạt ~75% token accuracy nhưng F1 = 0%. Phải luôn dùng **span-level strict F1**.

---

## BƯỚC 2 — Đọc CoNLL, Chuẩn Hóa Unicode NFC & Chuyển Đổi IOB1 → IOB2

### 2.1. Mục tiêu & Tư duy
Chuẩn hóa nhất quán văn bản đầu vào (Unicode NFC) và nhãn (IOB2) trên cả lúc đọc file lẫn lúc suy luận câu mới.

**Vì sao Unicode NFC là bắt buộc?**
Tiếng Việt có 2 dạng mã hóa tương đương về hiển thị: **NFC** (dựng sẵn, `ệ` = 1 code point) và **NFD** (tổ hợp, `e` + `\u0302` + `\u0323` = 3 code points). Nếu không chuẩn hóa về NFC, cùng một từ sẽ cho ID khác nhau khi tra `word_vocab` và `char_vocab`.

**Công thức chuyển đổi IOB1 → IOB2 (idempotent):**
$$\text{tag}_t \leftarrow \begin{cases} \text{"B-"} + \text{type}(\text{tag}_t), & \text{nếu } \text{tag}_t.\text{startswith("I-")} \land (\text{prev} = \text{"O"} \lor \text{type}(\text{prev}) \neq \text{type}(\text{tag}_t)) \\ \text{tag}_t, & \text{ngược lại} \end{cases}$$

### 2.2. Giải thích code thực tế (`src/data_loader/conll_dataset.py`)
- [`normalize_text(s: str) -> str`](../src/data_loader/conll_dataset.py#L15-L17): Trả về `unicodedata.normalize("NFC", s).strip()`.
- [`iob1_to_iob2(tags: Sequence[str]) -> List[str]`](../src/data_loader/conll_dataset.py#L20-L35): Áp dụng quy tắc trên và cập nhật `prev = out[-1]`. Hàm có tính **idempotent** (chạy nhiều lần trên chuỗi đã là IOB2 vẫn giữ nguyên).
- [`read_conll(path, token_col=0, tag_col=-1, to_iob2=True)`](../src/data_loader/conll_dataset.py#L38-L71): Đọc từng dòng UTF-8, tách câu theo dòng trống hoặc `-DOCSTART-`, bỏ qua dòng `< 2` cột, chuẩn hóa NFC cho token và tùy chọn chuẩn hóa IOB2.

### 2.3. Lệnh kiểm thử & Kết quả thực tế
```powershell
.venv\Scripts\pytest.exe tests/test_data.py -k "test_iob1_to_iob2 or test_nfc" -v
```
Kết quả quan sát: `2 passed` (`test_iob1_to_iob2` và `test_nfc` kiểm tra `"Vie\u0323\u0302t"` → `"Việt"`).

### 2.4. Lỗi thường gặp & Cách debug
- **Tự tách từ lại từ bản syllable:** Dễ làm gãy ranh giới nhãn khi 2 âm tiết khác nhãn bị ghép thành 1 từ ghép. Luôn dùng trực tiếp bộ `word/` đã được căn chỉnh sẵn nếu có.
- **Quên `flush()` cuối file:** Nếu file không có dòng trống cuối cùng, câu cuối sẽ bị bỏ sót nếu không `flush()` sau vòng lặp.

---

## BƯỚC 3 — Xây Dựng Từ Điển Vocab (Word / Char / Tag)

### 3.1. Mục tiêu & Tư duy
Ánh xạ chuỗi từ, ký tự và nhãn BIO thành chỉ số nguyên (`int`).

**Quy tắc vàng chống Data Leakage:**
Chỉ xây `word_vocab`, `char_vocab`, `tag_to_id` từ **tập `train`**. Không đưa token từ `dev` hoặc `test` vào từ điển.

**Quy ước ID trong repo:**
- `PAD = "<PAD>"` → `pad_id = 0`
- `UNK = "<UNK>"` → `unk_id = 1`
- Nhãn `"O"` luôn ở `tag_to_id["O"] = 0`.
- `word_vocab` mặc định `lower_words=True` (khớp embedding tiền huấn luyện lowercase), còn `char_vocab` giữ nguyên **chữ hoa/thường** để giữ tín hiệu viết hoa tên riêng.

### 3.2. Giải thích code thực tế (`src/data_loader/conll_dataset.py`)
- [`Vocab`](../src/data_loader/conll_dataset.py#L74-L113): Lưu `itos`, `stoi`, và tần suất `self.freq: Counter[str]`. Phương thức `@classmethod from_itos(cls, itos, specials=(PAD, UNK))` cho phép khôi phục `Vocab` từ list thuần `itos` trong checkpoint.
- [`build_vocabs(train, min_word_freq=1, lower_words=True)`](../src/data_loader/conll_dataset.py#L116-L136): Trả về `(word_vocab, char_vocab, tag_to_id, id_to_tag)` với tags sắp xếp theo `(t != "O", t)`. Trên `data/processed/word/train.conll`: `len(word_vocab) = 4,673`, `len(char_vocab) = 170`, `len(tag_to_id) = 20` (vì `I-GENDER` không xuất hiện trong train).

### 3.3. Lệnh kiểm thử & Kết quả thực tế
```powershell
.venv\Scripts\pytest.exe tests/test_data.py -k "test_vocab_properties" -v
.venv\Scripts\python.exe -c "from src.data_loader.conll_dataset import read_conll, build_vocabs; tr=read_conll('data/processed/word/train.conll'); wv,cv,t2i,i2t=build_vocabs(tr); print('word_vocab:', len(wv), 'char_vocab:', len(cv), 'tags:', len(t2i))"
```
Kết quả quan sát: `1 passed`; `word_vocab: 4673 char_vocab: 170 tags: 20`.

### 3.4. Lỗi thường gặp & Cách debug
- **Lệch `lower_words` khi suy luận:** Train với `lower_words=True` nhưng lúc inference không lowercase từ trước khi tra `wv.get()` sẽ khiến mọi từ viết hoa rơi vào `<UNK>`.
- **Thứ tự `tag_to_id` không ổn định:** Đã được khóa bằng `sorted(..., key=lambda t: (t != "O", t))`.

---

## BƯỚC 4 — Word2Vec / FastText & Kiểm Tra Độ Bao Phủ (Coverage)

### 4.1. Mục tiêu & Tư duy
Tạo ma trận embedding `[len(word_vocab), dim]` (`float32`) để khởi tạo `nn.Embedding` của nhánh từ, thay vì học hoàn toàn từ đầu trên tập NER nhỏ.

**Chiến lược khởi tạo trong `build_embedding_matrix()`:**
- Vị trí `PAD` (`pad_id = 0`): vector toàn `0.0`.
- Từ OOV (hoặc khi `kv=None`): khởi tạo đều trong $[-\sqrt{3/d}, +\sqrt{3/d}]$ (thang Xavier/He) với `np.random.default_rng(seed)` để tái lập 100%.
- Từ có trong `KeyedVectors`: thử khớp `tok`, sau đó fallback `tok.lower()`.

### 4.2. Giải thích code thực tế (`src/data_loader/embeddings.py` & `src/data_loader/__init__.py`)
- [`load_pretrained(path, binary=False)`](../src/data_loader/embeddings.py#L10-L12): Nạp `.vec`/`.txt` hoặc `.bin` bằng `KeyedVectors.load_word2vec_format`.
- [`train_word2vec(sentences, dim=300, window=5, min_count=2, epochs=10, sg=1, workers=4)`](../src/data_loader/embeddings.py#L15-L34): Tự huấn luyện Skip-gram (`sg=1`) bằng `gensim.models.Word2Vec`.
- [`build_embedding_matrix(vocab, kv, dim=300, seed=42)`](../src/data_loader/embeddings.py#L37-L72): Kiểm tra `assert kv.vector_size == dim`, điền vector pretrained (ưu tiên nguyên dạng rồi lowercase), trả về `(mat, {"vocab", "found", "coverage"})` với mẫu số `max(1, len(vocab) - 2)` (loại `PAD`, `UNK`).
- [`inspect_coverage(vocab, kv, top_k=20)`](../src/data_loader/embeddings.py#L75-L111): Thống kê `vocab`, `found`, `coverage`, `oov_count`, và `top_oov` — danh sách tối đa `top_k` từ OOV có tần suất cao nhất dựa trên `vocab.freq` (sắp xếp theo `(-freq, token)`). Khi `kv is None`, trả về `found=0, coverage=0.0`, toàn bộ token trừ `PAD`/`UNK` nằm trong danh sách OOV.
- [`src/data_loader/__init__.py`](../src/data_loader/__init__.py#L1-L37): Re-export đầy đủ các hàm từ `conll_dataset.py` và `embeddings.py`.

### 4.3. Lệnh kiểm thử & Kết quả thực tế
```powershell
.venv\Scripts\pytest.exe tests/test_embeddings.py -v
```
Kết quả quan sát: `3 passed` (`test_build_embedding_matrix_without_pretrained`, `test_train_word2vec_and_build_embedding_matrix_and_load`, `test_inspect_coverage_ordering_and_none`).

### 4.4. Lỗi thường gặp & Cách debug
- **Coverage `< 60%` khi dùng pretrained:** Gần như chắc chắn lệch tokenization giữa dữ liệu (âm tiết rời `Hà Nội`) và embedding (`Hà_Nội`), hoặc lệch lowercase. Gọi `inspect_coverage(wv, kv, top_k=20)` để soi ngay 20 từ OOV phổ biến nhất.
- **Lệch số chiều (`dim mismatch`):** Ví dụ dùng embedding 100d nhưng `configs/bilstm_crf.yaml` đang để `embedding.dim: 300`. Hàm `build_embedding_matrix` sẽ raise `AssertionError` ngay lập tức.

---

## BƯỚC 5 — `NERDataset`, `make_collate`, Dynamic Padding & Mask

### 5.1. Mục tiêu & Tư duy
Đóng gói các câu có độ dài khác nhau thành batch tensor gọn nhẹ theo từng mini-batch:
- `words [B, T]`, `chars [B, T, L]`, `tags [B, T]`, `mask [B, T]` (`bool`), `lengths [B]`.
- Cắt độ dài từ ở `max_word_len = 40` để một từ dị thường/URL dài không làm phình bộ nhớ tensor 3 chiều `[B, T, L]`.

### 5.2. Giải thích code thực tế (`src/data_loader/conll_dataset.py`)
- [`NERDataset`](../src/data_loader/conll_dataset.py#L139-L164): Mã hóa `w_ids` (có lowercase nếu `lower_words=True`), `c_ids` (cắt `t[:self.mwl]`, giữ nguyên hoa/thường), và `t_ids`.
- [`make_collate(pad_word=0, pad_char=0, pad_tag=0)`](../src/data_loader/conll_dataset.py#L167-L200): Tính `T = int(lengths.max())` và `L = max(max((len(w) ...), default=1), 1)`. Khởi tạo tensor pad bằng `torch.full`, gán lát cắt dữ liệu thật, và tạo `mask = torch.arange(T).unsqueeze(0) < lengths.unsqueeze(1)`.
- [`make_loader(...)`](../src/data_loader/conll_dataset.py#L203-L216): Tạo `DataLoader` dùng `make_collate`.

### 5.3. Lệnh kiểm thử & Kết quả thực tế
```powershell
.venv\Scripts\pytest.exe tests/test_data.py -v
```
Kết quả quan sát: `4 passed in 1.19s`.

### 5.4. Lỗi thường gặp & Cách debug
- **L=0 khi batch có câu/từ rỗng:** `make_collate` ép `L = max(L, 1)` để tránh tensor 0 chiều gây crash `Conv1d`.
- **`mask` không phải `bool`:** Nếu tự viết lại collate mà để `mask` kiểu `float` hoặc `long`, phép `~mask` trong `CharCNN` hay `CRF` sẽ sai bit!

---

## BƯỚC 6 — Character Encoder (`CharCNN` & `CharBiLSTM`) với Padding Mask

### 6.1. Mục tiêu & Tư duy
Trích xuất vector đặc trưng hình thái **cố định kích thước** (`50` chiều) cho mỗi từ từ chuỗi ký tự `[B, T, L]`, giúp cứu các từ OOV (tên riêng `Chợ_Rẫy_Mới`, mã số `BN91`, ngày tháng `18/03/2020`).

- **Char-CNN (Ma & Hovy, 2016):** Embedding ký tự (`30d`) → Dropout → `Conv1d(kernel_size=3, padding=1, filters=50)` → ReLU → **Max-pooling theo chiều ký tự $L$** (lấy đặc trưng n-gram ký tự nổi bật nhất).
- **Char-BiLSTM (Lample et al., 2016):** Chạy BiLSTM 1 tầng (hidden `25`/chiều → `50d`) trên chuỗi ký tự thật bằng `pack_padded_sequence`, nối trạng thái ẩn cuối hai chiều `[h_n[0], h_n[1]]`. Dùng cho ablation so sánh với Char-CNN.

**Điểm tinh tế bắt buộc: Mask ký tự pad & Triệt tiêu vị trí từ toàn pad (all-pad word slots):**
Nếu chỉ dùng `nn.Embedding(..., padding_idx=0)`, vector embedding tại vị trí pad là `0`, **nhưng** `Conv1d` vẫn có **bias** khác 0! Nếu không mask, `max-pooling` có thể chọn nhầm giá trị bias ở vị trí pad, hoặc tệ hơn ở những từ toàn bộ là pad (`[0, 0, ..., 0]` của câu ngắn hơn $T$):
1. Trước `max(dim=2)`, điền `-1e9` vào mọi vị trí `~char_mask.unsqueeze(1)` để `max-pool` không bao giờ chọn ký tự pad.
2. Sau `max(dim=2)`, nhân với `has_char = char_mask.any(dim=1)` (ép kiểu về `pooled.dtype`) để mọi slot từ toàn pad xuất ra **chính xác vector `0.0`** (không rò bias, không lọt `-1e9`).

### 6.2. Giải thích code thực tế (`src/models/bilstm_crf/char_encoder.py`)
- [`CharCNN`](../src/models/bilstm_crf/char_encoder.py#L8-L44):
  - Lưu `self.pad_idx = pad_idx`, `self.out_dim = num_filters`.
  - Trong `forward(chars)`: flatten thành `flat_chars = chars.view(B * T, L)`, tính `char_mask = flat_chars != self.pad_idx` và `has_char = char_mask.any(dim=1)`.
  - Sau `torch.relu(self.conv(x))` (`[BT, num_filters, L]`):
    - `x = x.masked_fill(~char_mask.unsqueeze(1), -1e9)`
    - `pooled = x.max(dim=2).values`
    - `pooled = pooled * has_char.unsqueeze(1).to(pooled.dtype)` → reshape `[B, T, num_filters]`.
- [`CharBiLSTM`](../src/models/bilstm_crf/char_encoder.py#L47-L91):
  - Kiểm tra `if hidden_dim < 1: raise ValueError(...)`, `self.out_dim = hidden_dim * 2`.
  - Tính `word_lens = (flat_chars != self.pad_idx).sum(dim=-1).clamp(min=1).cpu()`, dùng `pack_padded_sequence`, nối `[h_n[0], h_n[1]]`, và nhân `has_char.unsqueeze(-1).to(char_rep.dtype)` để từ toàn pad cũng xuất vector `0.0`.

### 6.3. Lệnh kiểm thử & Kết quả thực tế
```powershell
.venv\Scripts\pytest.exe tests/test_char_encoder.py -v
```
Kết quả quan sát: `5 passed` (kiểm tra shape `[B, T, out_dim]`, output bằng `0` tuyệt đối với all-pad word slots, tính bất biến khi thêm trailing padding `L -> L + 5` ở chế độ `eval()`, gradient flow qua cả `CharCNN` và `CharBiLSTM` với `emb.weight.grad[0] == 0`, và validation `hidden_dim < 1`).

### 6.4. Lỗi thường gặp & Cách debug
- **Max-pool trả về `-1e9`:** Xảy ra nếu chỉ `masked_fill(..., -1e9)` mà quên nhân `has_char` cho các word slot toàn pad (do câu ngắn trong batch).
- **Trailing padding làm lệch output của `CharCNN` ở `train()` mode:** Vì `Dropout` ngẫu nhiên; luôn gọi `enc.eval()` khi kiểm tra tính bất biến padding.

---

## BƯỚC 7 — BiLSTM Contextual Encoder

### 7.1. Mục tiêu & Tư duy
Mã hóa ngữ cảnh hai chiều (trái → phải và phải → trái) cho mỗi token $x_t = [\text{word\_emb}(w_t) \mathbin{;} \text{char\_enc}(c_t)] \in \mathbb{R}^{350}$ để tạo ra vector ngữ cảnh $h_t = [\overrightarrow{h}_t \mathbin{;} \overleftarrow{h}_t] \in \mathbb{R}^{512}$ và chiếu tuyến tính xuống `emissions` $[B, T, K]$.

Hai cơ chế bảo vệ bắt buộc:
1. **`pack_padded_sequence(..., enforce_sorted=False)` & `pad_packed_sequence(..., total_length=T)`:** Ngăn LSTM cập nhật trạng thái ẩn qua các token pad ở cuối câu ngắn, đồng thời khôi phục đúng độ dài `T` lớn nhất của batch khi `total_length=T` được truyền vào.
2. **3 điểm Dropout:** `drop_in` sau concat `[word ; char]`, `dropout` giữa 2 tầng BiLSTM (PyTorch chỉ kích hoạt khi `num_layers > 1`), và `drop_out` trước lớp `nn.Linear(2 * hidden, num_tags)`.

### 7.2. Giải thích code thực tế (`src/models/bilstm_crf/model.py`)
Trong [`BiLSTMCRF._emissions()`](../src/models/bilstm_crf/model.py#L93-L115):
- Ghép `self.word_emb(words)` và `self.char_enc(chars)` (nếu `self.use_char`).
- Ép `cpu_lengths = lengths.cpu().clamp(min=1)` trước `pack_padded_sequence(x, cpu_lengths, batch_first=True, enforce_sorted=False)`.
- `pad_packed_sequence(out, batch_first=True, total_length=T)` đảm bảo shape luôn khớp `[B, T, 2 * hidden]` kể cả khi batch có câu rỗng hoặc toàn bộ bị pad.
- `self.fc(self.drop_out(out))` trả về `emissions` `[B, T, num_tags]`.

### 7.3. Lệnh kiểm thử & Kết quả thực tế
Được kiểm thử đồng thời cùng Bước 9 qua `tests/test_model.py`:
```powershell
.venv\Scripts\pytest.exe tests/test_model.py -v
```
Kết quả quan sát: `4 passed`.

### 7.4. Lỗi thường gặp & Cách debug
- **`RuntimeError: 'lengths' argument should be a 1D CPU int64 tensor`:** Khi chạy trên GPU mà quên `.cpu()` trên `lengths`. Code đã xử lý bằng `lengths.cpu().clamp(min=1)`.
- **Thiếu `total_length=T` trong `pad_packed_sequence`:** Có thể làm tensor trả về ngắn hơn `batch["mask"].shape[1]` nếu câu dài nhất nằm ở vị trí có độ dài nhỏ hơn `T` của `DataParallel` hoặc slice.

---

## BƯỚC 8 — Linear-Chain CRF & Ràng Buộc BIO (Tự Cài Đặt Từ Đầu)

### 8.1. Mục tiêu & Tư duy
Softmax độc lập từng token có thể sinh ra chuỗi nhãn phi lý (`O → I-LOCATION → I-DATE`). **Linear-Chain CRF** mô hình hóa xác suất có điều kiện trên **cả chuỗi nhãn** $y = (y_1, \dots, y_N)$:

**1. Hàm điểm chuỗi (Sequence Score):**
$$s(X, y) = \text{start}_{\text{eff}}[y_1] + \sum_{t=1}^{N} E_{t, y_t} + \sum_{t=2}^{N} A_{\text{eff}}[y_{t-1}, y_t] + \text{end}[y_N]$$
trong đó $E_{t, k}$ là `emissions[t, k]`, $\text{start}_{\text{eff}} = \text{start\_transitions} + \text{start\_constraints}$, $A_{\text{eff}} = \text{transitions} + \text{trans\_constraints}$.

**2. Hàm mất mát NLL (Negative Log-Likelihood):**
$$P(y^* \mid X) = \frac{\exp(s(X, y^*))}{Z(X)}, \quad Z(X) = \sum_{y' \in \mathcal{Y}^N} \exp(s(X, y'))$$
$$\mathcal{L}_{\text{NLL}} = -\log P(y^* \mid X) = \log Z(X) - s(X, y^*) \ge 0$$

**3. Thuật toán Forward tính $\log Z(X)$ trong Log-space (độ phức tạp $O(N \cdot K^2)$ thay vì vét cạn $O(K^N)$):**
$$\alpha_1(k) = \text{start}_{\text{eff}}[k] + E_{1, k}$$
$$\alpha_t(k) = E_{t, k} + \operatorname{logsumexp}_{j=1}^{K} \left( \alpha_{t-1}(j) + A_{\text{eff}}[j, k] \right)$$
$$\log Z(X) = \operatorname{logsumexp}_{k=1}^{K} \left( \alpha_N(k) + \text{end}[k] \right)$$

**4. Giải mã Viterbi tìm chuỗi nhãn tốt nhất $\hat{y} = \arg\max_y s(X, y)$:**
Thay `logsumexp` bằng `max`, lưu con trỏ ngược `best_prev` tại mỗi bước $t$, sau đó lần ngược từ `lengths[b] - 1` về `0`.

**5. Mặt nạ ràng buộc BIO cứng (`build_bio_constraints`):**
- $\text{start\_constraints}[j] = -10^4$ nếu $\text{tag}_j$ bắt đầu bằng `"I-"`.
- $\text{trans\_constraints}[i, j] = -10^4$ nếu $\text{tag}_j$ bắt đầu bằng `"I-"` và ($\text{tag}_i = \text{"O"}$ hoặc $\text{tag}_i[2:] \neq \text{tag}_j[2:]$).
- Lưu dưới dạng `register_buffer` (không cập nhật gradient khi train) để giữ nguyên ràng buộc cứng nhưng vẫn cho phép `transitions` tự do học trọng số cho các cặp hợp lệ.

### 8.2. Giải thích code thực tế (`src/models/bilstm_crf/crf.py`)
- [`build_bio_constraints(id_to_tag, penalty=-1e4)`](../src/models/bilstm_crf/crf.py#L8-L34): Chuẩn hóa key sang `int`, kiểm tra tập key phải liên tục `0..K-1`, trả về `(start_constraints [K], trans_constraints [K, K])`.
- [`CRF`](../src/models/bilstm_crf/crf.py#L37-L170):
  - `__init__(num_tags, id_to_tag=None, constrain_bio=False, constraint_penalty=-1e4)`: Kiểm tra hợp lệ (`constrain_bio=True` bắt buộc có `id_to_tag` khớp `num_tags`), đăng ký buffer `start_constraints` và `trans_constraints`.
  - `_eff_start()` và `_eff_trans()`: Cộng tham số học được với buffer ràng buộc, dùng thống nhất trong `_score`, `_log_partition`, và `decode`.
  - `_log_partition()`: Dùng `torch.where(mask[:, t].unsqueeze(1), nxt, alpha)` để đóng băng trạng thái $\alpha$ tại các bước padding.
  - `decode()`: Xử lý an toàn cả trường hợp câu $T=1$ và chiều dài `n == 0`.

### 8.3. Lệnh kiểm thử & Kết quả thực tế
```powershell
.venv\Scripts\pytest.exe tests/test_crf.py -v
```
Kết quả quan sát: `7 passed`:
- So khớp tuyệt đối (`atol=1e-4`) `log Z` và `Viterbi path` với vét cạn $K^T$ (`brute_force`) cho cả CRF tự do lẫn CRF có ràng buộc BIO.
- Kiểm tra câu $T=1$ (`constrain_bio=False/True`), kiểm tra chặn 100% chuyển tiếp phi lý (`START->I-PER`, `O->I-LOC`, `B-PER->I-LOC`) dù `emissions` ép `+50.0` cho nhãn sai, kiểm tra buffer không nằm trong `named_parameters()`, và kiểm tra loss giảm $>90\%$ sau 50 bước tối ưu.

### 8.4. Lỗi thường gặp & Cách debug
- **Loss âm:** Xảy ra nếu `_score` quên dùng cùng `_eff_start`/`_eff_trans` hoặc cộng nhầm `end_transitions` ở vị trí pad thay vì `last_idx = (mask.long().sum(1) - 1).clamp(min=0)`.
- **Sai chỉ số backtrack trong `decode`:** Khi `n = lengths[b]`, vòng lặp lùi phải chạy `range(n - 1, 0, -1)` và tra `history[t - 1][b, tag]`. Luôn đối chiếu với `brute_force` trên câu ngắn có padding.

---

## BƯỚC 9 — Ghép Mô Hình `BiLSTMCRF` (Hỗ Trợ Softmax Switch) & Overfit 1 Batch

### 9.1. Mục tiêu & Tư duy
Kết nối toàn bộ Word Embedding + Char Encoder + BiLSTM + Linear + (CRF hoặc Softmax) vào một lớp `BiLSTMCRF` duy nhất.

**Hai tính năng kỹ thuật quan trọng:**
1. **Word Dropout (`word_dropout = 0.05`):** Khi `self.training` là `True`, thay ngẫu nhiên 5% token (khác `pad_idx`) bằng `unk_idx`. Mục đích: ép mô hình học cách khai thác **nhánh Char** và **ngữ cảnh BiLSTM** thay vì học vẹt ID từ trong tập train.
2. **Công tắc `use_crf` (CRF vs Softmax Baseline):**
   - Khi `use_crf=True`: `loss()` gọi `self.crf(...)`, `predict()` gọi `self.crf.decode(...)`.
   - Khi `use_crf=False`: `self.crf = None`; `loss()` dùng `F.cross_entropy(emissions[mask], tags[mask], reduction="mean")` (trả `emissions.sum() * 0.0` nếu `mask` toàn `False` để tránh `NaN`); `predict()` dùng `emissions.argmax(dim=-1)` cắt theo `lengths`.
3. **Bảo toàn trạng thái `self.training` trong `predict()`:** Lưu `was_training = self.training`, bật `self.eval()` trong khối `try`, và khôi phục `self.train(was_training)` trong `finally` để việc gọi `predict()` giữa quá trình train không vô tình tắt dropout cho các bước sau!

### 9.2. Giải thích code thực tế
- [`src/models/bilstm_crf/model.py`](../src/models/bilstm_crf/model.py#L14-L138): Lớp `BiLSTMCRF` nhận đầy đủ `use_char`, `char_encoder_type` (`"cnn"` / `"bilstm"`), `char_dropout`, `freeze_emb`, `use_crf`, `constrain_bio`, `id_to_tag`.
- [`src/models/bilstm_crf/__init__.py`](../src/models/bilstm_crf/__init__.py#L1-L13): Re-export `CharCNN`, `CharBiLSTM`, `CRF`, `build_bio_constraints`, `BiLSTMCRF`, `BiLSTMCRFPredictor`.
- [`scripts/overfit_one_batch.py`](../scripts/overfit_one_batch.py#L1-L97): Script sanity check lấy 8 câu đầu của tập train, tắt dropout (`dropout=0.0, char_dropout=0.0, word_dropout=0.0`), tối ưu 300 bước Adam (`lr=0.01`) và kiểm tra loss `< 0.1` cùng 100% khớp nhãn ở câu đầu tiên.

### 9.3. Lệnh kiểm thử & Kết quả thực tế
Chạy unit tests cho `BiLSTMCRF`:
```powershell
.venv\Scripts\pytest.exe tests/test_model.py -v
```
Kết quả: `4 passed` (test đủ 5 biến thể cấu hình, `freeze_emb` + empty mask Softmax, bảo toàn `self.training`, và overfit 1 batch cho cả CRF và Softmax).

Chạy sanity check overfit trên dữ liệu thật `PhoNER_COVID19`:
```powershell
.venv\Scripts\python.exe scripts/overfit_one_batch.py --data data/processed/word/train.conll --batch_size 8 --steps 300
```
Kết quả quan sát thực tế:
```text
Lấy 8 câu đầu tiên từ data/processed/word/train.conll
Vocab sizes: words=166, chars=106, tags=13

--- Bắt đầu Overfit 1 Batch ---
Step 001/300 | Loss: 88.1818
Step 050/300 | Loss: 0.0336
Step 100/300 | Loss: 0.0127
Step 150/300 | Loss: 0.0090
Step 200/300 | Loss: 0.0069
Step 250/300 | Loss: 0.0054
Step 300/300 | Loss: 0.0044
...
✅ THÀNH CÔNG: Mô hình overfit hoàn hảo trên 1 batch (Loss < 0.1 và 100% nhãn khớp).
```

### 9.4. Lỗi thường gặp & Cách debug
- **Loss không giảm khi overfit 1 batch:** Kiểm tra lại `mask` (có bị toàn `False` không), `word_dropout` (nên tắt về `0.0` trong sanity check), hoặc learning rate quá nhỏ.
- **Quên khôi phục `self.train(was_training)` sau `predict()`:** Gây giảm chất lượng regularization nếu đánh giá giữa chừng trong vòng train. Đã được xử lý bằng `try ... finally` trong `model.py`.

---

## BƯỚC 10 — Vòng Huấn Luyện Đầy Đủ, Checkpointing & Config

### 10.1. Mục tiêu & Tư duy
Huấn luyện mô hình trên tập `train`, theo dõi **Strict Span F1 trên tập `dev`** sau mỗi epoch để chọn checkpoint tốt nhất (`Early Stopping`), và **chỉ đánh giá đúng 1 lần trên `test`** bằng `best.pt`.

Các điểm kỹ thuật bắt buộc:
- **Gradient Clipping (`clip_grad_norm_(..., 5.0)`):** Chống bùng nổ gradient đặc trưng của LSTM.
- **Checkpoint tương thích `torch.load(..., weights_only=True)`:** Chỉ lưu các kiểu dữ liệu nguyên thủy Python (`list`, `dict`, `int`, `str`) và `state_dict` tensor vào `best.pt` — không pickle đối tượng `Vocab` hay `Path`.
- **Đo tốc độ suy luận (`avg_latency_ms`):** Dùng `time.perf_counter()` trên tập `test` (có `torch.cuda.synchronize()` nếu dùng GPU) để báo cáo độ trễ trung bình `ms/câu` phục vụ so sánh với PhoBERT/LLM.

### 10.2. Giải thích code thực tế
- [`configs/bilstm_crf.yaml`](../configs/bilstm_crf.yaml) & [`configs/test_run.yaml`](../configs/test_run.yaml): Cấu hình đầy đủ cho `data`, `embedding`, `model` (gồm `use_char`, `char_encoder_type`, `char_dropout`, `use_crf`, `constrain_bio`), và `train`.
- [`scripts/train_bilstm.py`](../scripts/train_bilstm.py#L1-L222):
  - Hỗ trợ CLI overrides: `--config`, `--seed`, `--out_dir`, `--epochs`.
  - Khi `embedding.path` là `null`, gọi `build_embedding_matrix(wv, None, e["dim"], seed=cfg["train"]["seed"])` để khởi tạo chuẩn có kiểm soát `PAD=0` và tái lập theo seed.
  - Lưu `best.pt`, `test_pred.tsv` (định dạng `Token\tTrue\tPred`), và `metrics.json` (gồm `best_dev_f1`, `test_precision`, `test_recall`, `test_f1`, `avg_latency_ms`, `history`, `cfg`).

### 10.3. Lệnh kiểm thử & Kết quả thực tế
Chạy pipeline test nhanh 2 epochs với `configs/test_run.yaml`:
```powershell
.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/test_run.yaml
```
Kết quả quan sát từ [`checkpoints/test_run/metrics.json`](../checkpoints/test_run/metrics.json):
- Epoch 1: `train_loss = 16.7036` | `dev_f1 = 0.7605`
- Epoch 2: `train_loss = 3.4445` | `dev_f1 = 0.8637`
- **Best Dev F1:** `0.8637` (`86.37%`)
- **Test Precision:** `0.8742` (`87.42%`) | **Test Recall:** `0.8376` (`83.76%`) | **Test F1 (Strict):** `0.8555` (`85.55%`)
- **Avg Inference Latency:** `0.722 ms/câu` (`0.7219 ms/sent` trên CPU)

Huấn luyện đầy đủ 50 epochs (tùy chọn override seed để chạy multi-seed):
```powershell
.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/bilstm_crf.yaml --seed 42 --out_dir checkpoints/bilstm_crf_s42
```

### 10.4. Lỗi thường gặp & Cách debug
- **`UnpicklingError` khi load với `weights_only=True` trên PyTorch 2.6+:** Do lưu object custom hoặc `Path` vào checkpoint. `train_bilstm.py` đã chuẩn hóa lưu `list(wv.itos)`, `dict(tag2id)`, `{int(k): str(v) ...}`.
- **Chạm vào tập `test` trong lúc tinh chỉnh siêu tham số:** Gây rò rỉ ngầm và lạc quan hóa kết quả. Mọi quyết định chọn `lr`, `dropout`, `patience` chỉ được nhìn `dev_f1`.

---

## BƯỚC 11 — Đánh Giá Span-Level Strict F1 & Phân Tích Chính Xác In-Vocab vs OOV

### 11.1. Mục tiêu & Tư duy
Đánh giá mô hình bằng **Entity-level Strict Span F1 (IOB2)** và bóc tách hiệu năng giữa **thực thể toàn In-Vocab** với **thực thể chứa ít nhất 1 từ OOV**.

**Vì sao dùng Strict Span F1?**
Với thực thể `Bệnh_viện Bạch_Mai` (`LOCATION`, 2 tokens): nếu đoán đúng `Bệnh_viện` (`B-LOCATION`) nhưng bỏ sót `Bạch_Mai` (`O`), cả span bị tính là **1 FP** (span dự đoán sai) + **1 FN** (span thật bị bỏ lỡ) — phản ánh trung thực năng lực trích xuất thực thể.
$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

**Thuật toán phân hoạch Span In-Vocab vs OOV chính xác (không đếm trùng FP):**
Nếu áp dụng cách mask token đơn giản (giữ nguyên nhãn các từ In-Vocab, đổi OOV thành `O` hoặc ngược lại), một dự đoán sai (False Positive) nằm trên token `O` hoặc chuỗi bị cắt nửa sẽ có thể bị đếm trùng FP ở cả hai tập.
Giải pháp chuẩn xác trong `scripts/analyze_oov.py`:
1. Trích xuất tập span thực thể thật $G = \{(tag, start, end)\}$ và dự đoán $P = \{(tag, start, end)\}$ của từng câu bằng `seqeval.scheme.Entities(..., scheme=IOB2, suffix=False)`.
   > ⚠️ **Chi tiết sống còn của `seqeval`:** `Entity.end` là chỉ số **EXCLUSIVE** (dùng lát cắt `tokens[e.start:e.end]`, tuyệt đối không cộng `+1`!).
2. Một span $(tag, start, end)$ (dù là gold hay pred) thuộc nhóm **OOV** khi và chỉ khi tồn tại ít nhất 1 vị trí $i \in [start, end)$ mà từ chuẩn hóa tại $i$ không nằm trong `train_vocab`. Ngược lại thuộc **In-Vocab**.
3. Do tập span $(G, P)$ được phân hoạch **rời nhau hoàn toàn** ($G = G_{\text{in}} \sqcup G_{\text{oov}}$, $P = P_{\text{in}} \sqcup P_{\text{oov}}$), ta luôn có:
   $$\text{TP}_{\text{in}} + \text{TP}_{\text{oov}} = \text{TP}_{\text{overall}}, \quad \text{FP}_{\text{in}} + \text{FP}_{\text{oov}} = \text{FP}_{\text{overall}}, \quad \text{FN}_{\text{in}} + \text{FN}_{\text{oov}} = \text{FN}_{\text{overall}}$$
   và `Overall F1` khớp với `seqeval.metrics.f1_score(..., mode="strict", scheme=IOB2)` tới sai số $< 10^{-6}$.

### 11.2. Giải thích code thực tế
- [`src/evaluation/metrics.py`](../src/evaluation/metrics.py#L1-L67):
  - `compute_span_metrics(y_true, y_pred, digits=4)`: Gọi `precision_score`, `recall_score`, `f1_score`, `classification_report` với `mode="strict"`, `scheme=IOB2`, `zero_division=0`.
  - `evaluate_prediction_file(file_path)`: Đọc file `Token\tTrue\tPred` và trả về `compute_span_metrics`.
- [`scripts/analyze_oov.py`](../scripts/analyze_oov.py#L1-L181):
  - `parse_prediction_file(path)` và `compute_oov_metrics(pred_sents, train_vocab, lower=True)` cài đặt thuật toán phân hoạch span rời nhau nêu trên.

### 11.3. Lệnh kiểm thử & Kết quả thực tế
Chạy phân tích OOV trên kết quả của `test_run`:
```powershell
.venv\Scripts\python.exe scripts/analyze_oov.py --pred checkpoints/test_run/test_pred.tsv --train data/processed/word/train.conll
```
Kết quả quan sát thực tế:

```text
Tập từ vựng train: 4671 từ duy nhất.
Tập test: 3000 câu.

==============================================================================
Tập đánh giá               | Gold    | Pred    | P        | R        | F1 (Strict)
==============================================================================
Toàn bộ tập Test           | 11735   | 11243   |  87.42% |  83.76% |    85.55%
Thực thể In-Vocab (100%)   | 10346   | 10501   |  87.53% |  88.85% |    88.19%
Thực thể chứa OOV (>=1)    | 1389    | 742     |  85.85% |  45.86% |    59.78%
==============================================================================

Phần trăm thực thể OOV: 11.84%
```
Nhận xét: Overall F1 (`85.55%`) khớp hoàn toàn với `test_f1` (`0.855514`) trong `checkpoints/test_run/metrics.json`. Nhánh Char-CNN giúp mô hình đạt Precision rất cao (`85.85%`) trên nhóm thực thể OOV ngay cả khi mới train 2 epochs từ đầu, nhưng Recall OOV (`45.86%`) vẫn còn khoảng trống lớn để cải thiện bằng huấn luyện đủ 50 epochs + Pretrained Word2Vec/PhoW2V.

---

## BƯỚC 12 — Suy Luận Văn Bản Mới (`BiLSTMCRFPredictor`) cho Web Demo

### 12.1. Mục tiêu & Tư duy
Cung cấp một lớp wrapper gọn nhẹ để Web Demo (Streamlit) hoặc script bên ngoài nạp `best.pt` và trích xuất trực tiếp cặp `(token, BIO_tag)` cũng như danh sách thực thể đã gộp hoàn chỉnh từ văn bản tiếng Việt thô.

**Nguyên tắc đồng nhất:** Tiền xử lý lúc inference (`normalize_text` → `segmenter` → `lower_words` → `max_word_len`) phải giống hệt lúc train.

### 12.2. Giải thích code thực tế (`src/models/bilstm_crf/inference.py`)
[`BiLSTMCRFPredictor`](../src/models/bilstm_crf/inference.py#L12-L117):
- `__init__(checkpoint_path, device=None, segmenter=None)`:
  - Tải checkpoint an toàn bằng `torch.load(checkpoint_path, map_location=self.device, weights_only=True)`.
  - Khôi phục `Vocab.from_itos(...)`, chuẩn hóa khóa `self.id_to_tag = {int(k): v for k, v in raw_id2tag.items()}`.
  - Khởi tạo lại `BiLSTMCRF` đúng kiến trúc trong `cfg` (`use_char`, `char_encoder_type`, `char_dropout`, `use_crf`, `constrain_bio`, `id_to_tag`, đặt `dropout=0.0, word_dropout=0.0` và `.eval()`).
  - Dùng `pyvi.ViTokenizer.tokenize(text).split()` làm `segmenter` mặc định (fallback `.split()` nếu thiếu `pyvi`), đọc `max_word_len` từ `cfg["data"]`.
- `predict(text: str) -> List[Tuple[str, str]]`: Chuẩn hóa NFC → tách từ → tạo batch `NERDataset` + `make_collate()` → suy luận trả về `[(token, tag), ...]`.
- `predict_entities(text: str) -> List[Dict[str, Any]]`: Dùng `Entities([tags], scheme=IOB2, suffix=False)` gộp các chuỗi `B-X, I-X...` thành danh sách dict `{"text": " ".join(tokens[e.start:e.end]), "label": e.tag, "start": e.start, "end": e.end}`.

### 12.3. Lệnh kiểm thử & Kết quả thực tế
Chạy toàn bộ unit test đánh giá và inference:
```powershell
.venv\Scripts\pytest.exe tests/test_eval_and_inference.py -v
.venv\Scripts\pytest.exe tests -v
```
Kết quả quan sát: `test_eval_and_inference.py` đạt `4 passed`; toàn bộ bộ kiểm thử `tests/` đạt **`27 passed in 5.41s`** (`4 test_data + 3 test_embeddings + 5 test_char_encoder + 7 test_crf + 4 test_model + 4 test_eval_and_inference`).

Smoke test suy luận trực tiếp trên câu tiếng Việt thực tế:
```powershell
.venv\Scripts\python.exe -c "from src.models.bilstm_crf import BiLSTMCRFPredictor; p = BiLSTMCRFPredictor('checkpoints/test_run/best.pt'); s = 'Bệnh nhân 91 đang điều trị tại Bệnh viện Chợ Rẫy ở TP.HCM từ ngày 18/03/2020.'; print('predict:', p.predict(s)); print('entities:', p.predict_entities(s))"
```
Kết quả quan sát:
```text
predict: [('Bệnh_nhân', 'O'), ('91', 'B-PATIENT_ID'), ('đang', 'O'), ('điều_trị', 'O'), ('tại', 'O'), ('Bệnh_viện', 'B-LOCATION'), ('Chợ_Rẫy', 'I-LOCATION'), ('ở', 'O'), ('TP.', 'B-LOCATION'), ('HCM', 'I-LOCATION'), ('từ', 'O'), ('ngày', 'O'), ('18', 'B-DATE'), ('/', 'O'), ('03', 'B-DATE'), ('/', 'O'), ('2020', 'I-DATE'), ('.', 'O')]
entities: [{'text': '91', 'label': 'PATIENT_ID', 'start': 1, 'end': 2}, {'text': 'Bệnh_viện Chợ_Rẫy', 'label': 'LOCATION', 'start': 5, 'end': 7}, {'text': 'TP. HCM', 'label': 'LOCATION', 'start': 8, 'end': 10}, {'text': '18', 'label': 'DATE', 'start': 12, 'end': 13}, {'text': '03', 'label': 'DATE', 'start': 14, 'end': 15}]
```
*(Nhận xét: mô hình 2-epoch nhận đúng `91` là `PATIENT_ID`, `Bệnh_viện Chợ_Rẫy` và `TP. HCM` là `LOCATION`, các thành phần ngày `18`, `03` là `DATE`.)*

### 12.4. Lỗi thường gặp & Cách debug
- **`KeyError` trên `id_to_tag` khi load checkpoint JSON/PyTorch:** Nếu khóa bị lưu thành chuỗi `"0"` thay vì số `0`. `BiLSTMCRFPredictor` đã chuẩn hóa `{int(k): v for k, v in raw_id2tag.items()}`.
- **Mismatch segmenter giữa train và demo:** Dữ liệu PhoNER_COVID19 `word/` dùng VnCoreNLP (có thể tách `18/03/2020` thành `18/03/2020`), trong khi `pyvi` tách thành `18`, `/`, `03`, `/`, `2020`. Nếu đưa vào báo cáo/demo thực tế, hãy cân nhắc truyền `segmenter` khớp với chuẩn train.

---

## 📊 Kế Hoạch & Cấu Hình 8 Thí Nghiệm Ablation

Mỗi thí nghiệm nên chạy ít nhất **3 seeds** bằng CLI override (`--seed 42`, `--seed 100`, `--seed 2024` và `--out_dir` riêng) trên cấu hình nền `configs/bilstm_crf.yaml` để báo cáo `mean ± std` của Test F1, In-Vocab F1, OOV F1 và Latency.

| # | Tên thí nghiệm | Câu hỏi nghiên cứu | Chỉnh sửa YAML (so với `configs/bilstm_crf.yaml`) | Lệnh chạy mẫu (Seed 42) |
|---|---|---|---|---|
| **1** | Word-only + Random + Softmax | Baseline thấp nhất (không Char, không CRF) | `embedding.path: null`, `model.use_char: false`, `model.use_crf: false` | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_1.yaml --seed 42 --out_dir checkpoints/abl1_s42` |
| **2** | + CRF (Word-only + Random + CRF) | Tầng CRF đóng góp bao nhiêu F1? | `embedding.path: null`, `model.use_char: false`, `model.use_crf: true` | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_2.yaml --seed 42 --out_dir checkpoints/abl2_s42` |
| **3** | + Pretrained Word2Vec (Fine-tune) | Pretrained Word2Vec/PhoW2V cải thiện bao nhiêu? | `embedding.path: data/embeddings/word2vec_vi.vec`, `embedding.freeze: false`, `model.use_char: false`, `model.use_crf: true` | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_3.yaml --seed 42 --out_dir checkpoints/abl3_s42` |
| **4** | Pretrained Word2Vec (Freeze) | Freeze vs Fine-tune embedding cái nào tốt hơn? | Giống #3 nhưng đặt `embedding.freeze: true` | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_4.yaml --seed 42 --out_dir checkpoints/abl4_s42` |
| **5** | + Char-CNN (Full BiLSTM-CRF) | Char-CNN cứu được bao nhiêu OOV F1? | `model.use_char: true`, `model.char_encoder_type: cnn`, `model.use_crf: true` | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_5.yaml --seed 42 --out_dir checkpoints/abl5_s42` |
| **6** | Char-BiLSTM vs Char-CNN | Char-BiLSTM có tốt hơn / chậm hơn Char-CNN không? | Giống #5 nhưng đổi `model.char_encoder_type: bilstm` | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_6.yaml --seed 42 --out_dir checkpoints/abl6_s42` |
| **7** | CRF + Ràng buộc BIO cứng | `constrain_bio: true` có tăng F1 hay giảm lỗi BIO? | Giống #5 nhưng đặt `model.constrain_bio: true` | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_7.yaml --seed 42 --out_dir checkpoints/abl7_s42` |
| **8** | Syllable-level vs Word-level | Token âm tiết hay từ ghép phù hợp BiLSTM-CRF hơn? | Đổi `data.train/dev/test` sang `data/processed/syllable/{train,dev,test}.conll` (và khớp `embedding.path` bản syllable nếu có) | `.venv\Scripts\python.exe scripts/train_bilstm.py --config configs/ablation_8.yaml --seed 42 --out_dir checkpoints/abl8_s42` |

> Sau mỗi thí nghiệm, chạy thêm `.venv\Scripts\python.exe scripts/analyze_oov.py --pred <out_dir>/test_pred.tsv --train <train_conll>` để lấy bảng **In-Vocab F1** và **OOV F1**.

---

## ✅ 10 Câu Hỏi Tự Kiểm Tra & Đáp Án Ngắn Gọn

1. **Chuỗi `O, I-PER` có hợp lệ IOB2 không? CRF xử lý điều này thế nào?**
   - **Đáp án:** Không hợp lệ (`I-PER` chỉ được đứng sau `B-PER` hoặc `I-PER`). CRF học điểm âm rất lớn cho `transitions[O, I-PER]` từ dữ liệu, hoặc khi bật `constrain_bio=True` sẽ cộng phạt `-1e4` qua `trans_constraints` để chặn cứng chuyển tiếp này trong Viterbi.
2. **Vì sao chuẩn hóa NFC quan trọng với tiếng Việt? Bỏ qua sẽ hỏng ở đâu?**
   - **Đáp án:** Cùng một chữ tiếng Việt có thể ở dạng NFC (1 code point) hoặc NFD (nhiều code point dấu tổ hợp). Nếu không gọi `normalize_text` (NFC), từ đúng sẽ bị tra nhầm thành `<UNK>` ở `word_vocab` và lệch ký tự ở `char_vocab`.
3. **Vì sao chỉ xây `Vocab` từ tập `train`?**
   - **Đáp án:** Để tránh data leakage (rò rỉ phân bố từ mới từ dev/test vào kiến trúc/bảng embedding). Từ mới ở dev/test phải đi qua `<UNK>` và được nhánh Char + ngữ cảnh BiLSTM xử lý.
4. **Word2Vec khác FastText ở điểm nào? Khi nào FastText có lợi hơn?**
   - **Đáp án:** Word2Vec học vector ở mức nguyên từ (gặp từ ngoài từ điển là bó tay); FastText cộng thêm vector các n-gram ký tự con nên có thể nội suy vector cho từ hiếm/sai chính tả/OOV.
5. **`mask` được dùng ở những chỗ nào trong pipeline? Nếu quên mask ở CRF thì sao?**
   - **Đáp án:** Dùng ở 3 nơi: (1) `CharCNN`/`CharBiLSTM` (`char_mask`, `has_char`) để triệt tiêu ký tự pad; (2) `BiLSTM` (`pack_padded_sequence`); (3) `CRF` (`_score`, `_log_partition`, `decode`) và `eval`. Quên mask ở CRF làm chuỗi padding bị cộng điểm chuyển tiếp & emission giả vào `log Z` và `s(X, y*)`, làm sai hoàn toàn loss và path.
6. **`log Z(X)` được tính bằng thuật toán gì và độ phức tạp bao nhiêu?**
   - **Đáp án:** Thuật toán Forward (quy hoạch động trong log-space bằng `torch.logsumexp`), giảm độ phức tạp từ $O(K^N)$ (vét cạn) xuống còn $O(N \cdot K^2)$.
7. **Max-pooling trong `CharCNN` làm mất thông tin gì? `CharBiLSTM` bù đắp thế nào?**
   - **Đáp án:** Max-pooling chỉ giữ lại phản hồi mạnh nhất bất kể vị trí, nên làm mất thứ tự tương đối và thông tin tiền tố/hậu tố dài. `CharBiLSTM` đọc tuần tự hai chiều nên bảo toàn được thứ tự và cấu trúc đầu–cuối của từ.
8. **Vì sao `word_dropout` giúp mô hình tốt hơn trên tập có nhiều từ OOV?**
   - **Đáp án:** Khi train, 5% từ thật bị che thành `<UNK>`, buộc mạng không thể ỷ lại hoàn toàn vào `word_emb` mà phải dựa vào đặc trưng hình thái từ `char_enc` và ngữ cảnh hai phía từ `BiLSTM`.
9. **Tại sao chọn `best.pt` theo `Dev F1` và chỉ chạm vào `Test` một lần?**
   - **Đáp án:** Vì nếu chọn checkpoint hay chỉnh siêu tham số dựa trên tập Test, mô hình sẽ bị overfit gián tiếp vào Test và làm mất tính khách quan của kết quả báo cáo.
10. **Token accuracy 95% có đồng nghĩa mô hình NER tốt không?**
    - **Đáp án:** Không. Trong PhoNER_COVID19 có 74%–79% token là `'O'`. Hơn nữa, một thực thể 4 token bị cắt mất 1 token cuối vẫn có token accuracy 75% nhưng ở mức thực thể (strict span) thì bị tính là **sai hoàn toàn (0 TP, 1 FP, 1 FN)**.
