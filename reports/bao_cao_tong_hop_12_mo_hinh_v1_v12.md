# Báo Cáo Tổng Hợp Quá Trình Phát Triển 12 Phiên Bản Mô Hình (V1 – V12) — Kaggle Store Sales

**Dự án:** Kaggle Store Sales - Time Series Forecasting (Corporación Favorita, Ecuador) • **Thước đo:** RMSLE trên chân trời 16 ngày (`2017-08-16` → `2017-08-31`, `28,512` dòng) • **Kỷ lục Public LB:** `0.36731` (**V11 Grandmaster Leap**) • **Kỷ lục 5-Fold LOFO CV:** `0.373203` (**V12 Zenith**)

---

## 1. Tổng Quan Bài Toán, Nền Tảng Đánh Giá & Bảng Tiến Hóa 12 Phiên Bản

Bài toán yêu cầu dự báo doanh số bán lẻ hàng ngày trong 16 ngày kế tiếp (`2017-08-16` đến `2017-08-31`) cho toàn bộ `1,782` chuỗi thời gian (`54` cửa hàng × `33` ngành hàng) tại hệ thống siêu thị Corporación Favorita ở Ecuador. Lưới thời gian hoàn chỉnh trải dài từ `2013-01-01` đến `2017-08-31` với tổng cộng `3,036,528` dòng dữ liệu, chịu tác động mạnh từ nhiều yếu tố thực tế phức tạp: chu kỳ lương nửa tháng (ngày `15` và cuối tháng), mùa tựu trường vùng Sierra (tháng `8–9`) đối lập vùng Costa (tháng `4–5`), trận động đất ngày `2016-04-16` gây tích trữ nhu yếu phẩm bất thường, nhiều cửa hàng đóng cửa cải tạo dài ngày (như Store `18` và Store `25` vào tháng `8–10/2016`), và đặc biệt là sự khác biệt phân phối lớn giữa `15` ngành hàng thiết yếu tần suất cao (`PRODUCE`, `DAIRY`, `GROCERY I`, `BEVERAGES`) với `18` ngành hàng thưa thớt nhiều ngày bằng `0` (`LINGERIE`, `GROCERY II`, `CELEBRATION`, `HARDWARE`, `SCHOOL AND OFFICE SUPPLIES`).

Để chống rò rỉ dữ liệu tương lai và đo chính xác năng lực tổng quát hóa, hệ thống sử dụng giao thức **5-Fold Rolling-Origin Cross-Validation** chuẩn hóa trên `142,560` mẫu ngoài tập huấn luyện (`5` cửa sổ `16` ngày trượt lùi liên tiếp từ `2017-05-28` đến `2017-08-15`, trong đó **Fold 1** `2017-07-31..2017-08-15` đóng vai trò thước đo then chốt cho mùa tựu trường tháng 8), kết hợp tối ưu trọng số **Leave-One-Fold-Out (LOFO)** chặt chẽ. Toàn bộ quá trình huấn luyện được thực hiện trên máy trạm Windows với CPU `16` luồng và GPU NVIDIA GeForce RTX 4060 Laptop (`8 GB` VRAM, CUDA `13.5`; PyTorch chạy bản `2.15.0+cpu` trên CPU).

![Biểu đồ tiến hóa điểm Public LB và Cross-Validation từ V1 đến V12](figures_v7/v1_v12_progression_chart.png)

Bảng tổng hợp dưới đây khái quát toàn bộ hành trình 12 phiên bản từ mô hình khởi điểm **V1 Baseline** cho đến kỷ lục điểm LB ở **V11 Leap** (`0.36731`) và kỷ lục điểm CV ở **V12 Zenith** (`0.373203`):

| Phiên bản | Tên & Định hướng chính | Thành phần mô hình cốt lõi | Thời gian huấn luyện (CV / Full) | 3-Fold LOFO | 5-Fold LOFO | Fold 1 (Aug) | Kaggle Public LB | Trạng thái |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **V1** | Baseline & Thăm dò ban đầu | LightGBM Global (`h=16`, `lag ≥ 16`), kèm thử nghiệm Hybrid Ridge, CatBoost, PyTorch MLP, SLSQP | ~2–5 phút CPU (baseline full) | — | — | — | Baseline khởi điểm | Nền tảng đầu |
| **V2** | Multi-Arch Direct Ensemble | 6 trụ cột (`LGB_DeepWide`, `LGB_4B_Deep`, `CatBoost`, `LGB_4B_63`, `NN_ResMLP`, `LGB_Direct_63`, `2016+`) | ~15–25 phút CPU (full) | `0.38276` | — | `0.39134` | **`0.40266`** | Baseline nộp đầu |
| **V3** | Two-Stage Hurdle Super-Ensemble | 7 trụ cột Hurdle (`ŷ = p_pos × μ_pos`, `2015+`, `LGB Fam/4B/5B/Glob + Ridge + NN + XGB`) | ~25–35 phút CPU (full) | `0.37805` | — | `0.38279` | **`0.39725`** | Cải thiện `-0.00541` LB |
| **V4** | Multi-Feature & 2-Segment *(Thoái lui #1)* | 11 trụ cột (`features_v3` + `features_v2`) + chia trọng số riêng `SCHOOL` vs 32 ngành | ~45–60 phút CPU (full) | `0.37674` | — | `0.38064` | *(Tệ hơn thực tế)* | **Overfit 2-Segment** |
| **V5** | CleanTrain & Lịch sử `2014-05+` | 9 trụ cột (`CleanTrain` xóa ngày đóng cửa, `GlitchFix` Ridge/NN, loại `features_v3`, L2=0.005) | ~40–55 phút CPU (full) | `0.37684` | — | `0.38040` | *(Baseline kiểm chứng)* | Mở đường cho V6 |
| **V6** | Grandmaster Breakthrough | 8 trụ cột `2014-05+` (`P14b/P14c Recursive` + `3WPool` + `CB GPU` + `G_CORE_V4`) + Giải cứu Broadcast `16/08` (`test_fix`) | CV 20 trụ: `534.0` phút; Full 8 trụ: ~45–60 phút | `0.37407` | `0.37367` | `0.37662` | **`0.36792`** | **Nhảy vọt `-0.02933` LB** |
| **V7** | Polish Non-Tree *(Thoái lui #2)* | V6 + `P13 PyTorch Seq2Seq` + `P12 Ridge` + `P14b` 5-seed + Smooth 4-Group Blend (10 trụ cột) | Full thêm 3 trụ: `33.3` phút (`P13`: `1,704s` CPU) | `0.37395` | `0.37356` | `0.37678` | **`0.36812`** | **Tụt Fold 1 → lùi `+0.00020` LB** |
| **V8** | GPU CUDA Edition | V7 + `P19_XGB_GPU_Glob_Rec_14` (kỷ lục đơn lẻ `5F=0.37663`, từ 5 trụ GPU RTX 4060, tổng 11 trụ) | CV 5 trụ GPU: `121.6` phút; Full `P19`: `4.3` phút | `0.37393` | `0.37350` | `0.37689` | **`0.36796`** | Vẫn giữ `P13/P12` gây tụt F1 |
| **V9** | Sniper Dual-Gate | Loại `P13/P12`, neo 95.9% quanh V6 + 4.1% `P19` (9 trụ cột); loại `P24_Recent` | Tổng thực thi: `6.2` phút (không retrain full) | `0.37401` | `0.37361` | `0.37661` | **`0.36794`** | Xác nhận vùng bão hòa V6–V9 |
| **V10** | Breakthrough Edition | `seasonal_exp_decay(α=2.0)` + LightGBM `linear_tree=True` + Ridge-Residual + 2-Regime Meta (18 trụ cột) | CV 9 trụ: `236.9` phút; Full 10 trụ mới: `100.5` phút | `0.37352` | `0.37337` | `0.37628` | **`0.36769`** | **Phá vùng bão hòa `-0.00023`** |
| **V11** | Grandmaster Leap ★ | Nội suy đóng cửa `7,558` ngày + `P35` Spatial Ridge `1,782×16` + `P36b` Sparse18 + Calibration `b=-0.00789` (21 trụ) | CV 5 trụ mới: `96.0` phút; Full 4 trụ mới: ~30–40 phút | `0.37337` | `0.37328` | `0.37587` | **`0.36731` ★** | **KỶ LỤC PUBLIC LB** |
| **V12** | Zenith Edition | `P39` Lưu lượng khách 2 tầng + `Exact16H` Direct/Hurdle + `LinearTree/CB Direct` + `P44 Seq2Seq V12` (27 trụ) | CV 6 trụ mới: `394.4` phút; Full 5 trụ mới: `93.6` phút | **`0.37319`** | **`0.37320`** | **`0.37565`** | **`0.36733`** | **Kỷ lục CV; lùi `0.00002` LB (lỗi dội lễ 18/08)** |

---

## 2. Giai Đoạn Khởi Đầu & Xây Dựng Nền Móng (V1 → V3)

### Ban đầu sử dụng mô hình nào và được điểm như thế nào?
Ở giai đoạn khởi đầu (**V1** — `src/train_lgb.py` và `src/train_full_submission.py`), dự án tiếp cận bài toán theo cấu trúc tiêu chuẩn nhất: biến đổi mục tiêu bằng `log1p(sales)` để chuyển trực tiếp bài toán tối ưu RMSLE thành hồi quy RMSE thông thường, rồi huấn luyện một mô hình **LightGBM Global** duy nhất trên toàn bộ tập dữ liệu từ `2016-01-01` đến `2017-08-15`. Để bảo đảm an toàn không rò rỉ dữ liệu trên chân trời dự báo 16 ngày (`h = 1..16`), toàn bộ biến trễ (`lag`) ở bước đầu đều bị ép lùi tối thiểu 16 ngày (`lag 16, 17, 18, 21, 28, 35, 42`), tính kèm các trung bình trượt `rolling_mean_7/14/28` dựa trên `lag_16`. Song song với V1, nhóm cũng thử nghiệm độc lập nhiều nhánh mô hình thăm dò gồm Hybrid Ridge + LightGBM (`src/hybrid_model.py`), CatBoost (`src/train_catboost.py`), PyTorch MLP (`src/train_dl.py`) và tối ưu tổ hợp SLSQP (`src/ensemble.py`).

Tuy nhiên, việc dồn chung cả 16 ngày dự báo vào một mô hình toàn cục dùng `lag ≥ 16` khiến mô hình V1 mất hoàn toàn thông tin bán hàng tươi mới nhất trong 15 ngày gần gốc (`t_0`) khi dự báo cho những ngày đầu (`h = 1, 2, 3`). Đồng thời, V1 chưa xử lý việc các cửa hàng mới mở (như Store `52` khai trương `2017-04-20`) hoặc ngày đóng cửa làm méo trung bình trượt, dẫn đến sai số tổng quát hóa khá cao khi bước sang giai đoạn đánh giá nghiêm ngặt.

### Tiếp theo cải thiện bằng mô hình gì, tại sao dùng mô hình đấy, và được điểm như thế nào?
Để khắc phục điểm nghẽn của V1, bước chuyển sang **V2 Ensemble** (`src/features_v2.py` + `src/train_full_v2_ensemble.py`) mang lại hai thay đổi nền tảng:
1. **Tái cấu trúc đặc trưng dịch gốc theo chân trời (`Horizon-Aware Origin Shifting`)**: Thay vì ép mọi ngày dùng chung `lag ≥ 16`, `features_v2.py` định nghĩa rõ ngày gốc dự báo `u = t - h` và trích xuất thông tin bán hàng ngay sát gốc `u`, kết hợp ma trận cùng thứ trong tuần (`dow_mean_4/8`, `dow_ewm_4`), tỷ lệ tăng trưởng YoY, lưu lượng khách `transactions.csv`, và mặt nạ `NaN` trước ngày khai trương (`STORE_OPENINGS`).
2. **Tổ hợp đa kiến trúc 6 trụ cột (`Multi-Architecture Blending`)**: Kết hợp cả mô hình toàn cục `h=16` (`LGB_DeepWide`, `LGB_Direct_63`), chia giỏ theo chân trời `4-Bucket` (`h=4,8,12,16`), cây đối xứng `CatBoost depth=7` và mạng nơ-ron `TabularResNet` học phần dư trên mỏ neo DOW. Kết quả **V2** đạt **3-Fold LOFO = `0.38276`** (`Fold 1 = 0.39134`) và ghi nhận điểm **Public LB = `0.40266`**.

Ngay sau V2, phân tích phần dư cho thấy một đặc điểm chí mạng của dữ liệu bán lẻ Favorita: có tới hơn **30% số dòng mang giá trị `sales = 0`** (do ngành hàng không bán tại chi nhánh hoặc nhu cầu thưa thớt). Một mô hình hồi quy `log1p(sales)` trực tiếp thường xuyên dự báo "rò rỉ dương nhỏ" (`0.2 – 0.8`) thay vì `0`, tạo ra sai số RMSLE khổng lồ trên diện rộng. Vì vậy, **V3 Hurdle** (`src/train_full_v3_hurdle.py`) được thiết kế dựa trên mô hình **Hurdle Hai Tầng (Two-Stage Hurdle)**: tầng phân loại nhị phân dự báo xác suất có phát sinh giao dịch `p_pos = P(sales > 0)` và tầng hồi quy có điều kiện dự báo kỳ vọng `μ_pos = E[log1p(sales) | sales > 0]` chỉ trên các mẫu dương, sau đó nhân lại `ŷ = p_pos × μ_pos`. Kết hợp mở rộng lịch sử về `2015-01-01+`, bổ sung mô hình tách riêng 33 ngành hàng (`LGB_Fam_Hurdle_15`, chiếm trọng số `0.3096`), hồi quy tuyến tính tương tác (`Ridge_Interact_15`) và XGBoost Hist, **V3** kéo giảm **3-Fold LOFO xuống `0.37805`** (`Fold 1 = 0.38279`) và hạ **Public LB từ `0.40266` xuống `0.39725`** (`-0.00541`).

---

## 3. Phân Tích 3 Ngưỡng Suy Thoái & Chững Điểm (Tại Sao Điểm Lại Tệ Đi Và Cách Xử Lý?)

Trong quá trình nâng cấp liên tục từ V1 đến V12, hệ thống đã ba lần chạm phải hiện tượng quen thuộc trong thực chiến ML: thêm đặc trưng, thêm mô hình hoặc thậm chí cải thiện CV lại khiến điểm thực tế tệ đi. Việc mổ xẻ chính xác nguyên nhân từng lần suy thoái chính là động lực tạo ra những bước nhảy vọt tiếp theo.

### Ngưỡng 1 — Cạm bẫy Overfitting ở V4 & Lỗ hổng CV–LB `+0.019` ở V2–V3
Sau thành công của V3, phiên bản **V4** (`src/train_full_v4_hurdle.py`) bổ sung ồ ạt bộ đặc trưng mới trong `features_v3.py` (thêm hàng loạt biến tỷ lệ ngày `0` có điều kiện, hồi quy điều kiện, và cờ lịch dài ngày), tăng lên `11` trụ cột, đồng thời tách bộ tối ưu trọng số thành 2 phân khúc riêng (`SCHOOL` vs 32 ngành còn lại). Dù **3-Fold LOFO giảm xuống `0.37674`**, khả năng tổng quát hóa thực tế lại **xấu đi**:
- **Nguyên nhân 1 (Loãng chia cây):** Các biến Hurdle bổ sung trong `features_v3` mang tính dư thừa cao, làm cơ chế chọn ngẫu nhiên cột (`colsample_bytree`) của LightGBM/XGBoost bỏ lỡ các đặc trưng lõi mạnh hơn.
- **Nguyên nhân 2 (Overfit phân khúc nhỏ):** Phân khúc `SCHOOL AND OFFICE SUPPLIES` chỉ chiếm 1/33 dữ liệu và trên `47/48` ngày trong 3 Fold CV không nằm đúng đỉnh tựu trường tháng 8 nên trọng số tối ưu cho phân khúc này bị nhiễu nặng.
- **Nguyên nhân 3 (Khoảng cách CV–LB `+0.019` ở V2–V5):** Quan trọng hơn cả, bất chấp CV `0.3768 – 0.3780`, điểm Public LB vẫn mắc kẹt gần `0.397`. Kiểm toán pháp chứng dữ liệu `test.csv` đã phanh phui **cú sốc phát tán khuyến mãi ERP (`2017-08-16` Broadcast Dump)** khiến tổng `onpromotion` ngày đầu tiên của tập Test tăng gấp đôi bất thường (`30,539` so với `16,117` cùng thứ Tư tuần trước), làm mô hình dự báo vống `1,443.4` đơn vị văn phòng phẩm tại các siêu thị vùng biển vốn gần như không bán mặt hàng này trong tháng 8 (`21.0` thực tế).

**Cách xử lý (`V5 → V6`):** V5 loại bỏ toàn bộ `features_v3` và cơ chế chia 2 phân khúc của V4, kéo lịch sử về `2014-05-01+` (bắt đủ 3 mùa tựu trường). Đến **V6 Grandmaster**, hệ thống chính thức khóa chặt **20+ thí nghiệm ablation (`src/exp_ablation_v6.py`)** để giữ lại duy nhất tập đặc trưng tinh gọn `G_CORE_V4`, áp dụng mặt nạ `sales_clean` cho toàn bộ ngày đóng cửa sửa chữa (cứu Store `18` và Store `25` năm 2016), bổ sung cơ chế sửa lỗi khuyến mãi `promo_mode="test_fix"` (chặn ngọn `2017-08-16` từ `30,539 → 16,225` mà vẫn giữ nguyên vẹn mega-promo Akí cuối tháng), và đưa vào **Recursive `h=1` (`P14b`, `P14c`)** cùng **3-Week Pooled Exact-Horizon (`P02`, `P09`)**. Kết quả: **5-Fold LOFO giảm mạnh xuống `0.37367`**, và **Public LB nhảy vọt một mạch `-0.02933` từ `0.39725` xuống `0.36792`**.

### Ngưỡng 2 — Lệch pha mùa vụ ở V7–V8 & Vùng bão hòa `0.36792 – 0.36812`
Khi đã chạm mốc `0.36792` ở V6, nỗ lực tăng đa dạng kiến trúc trong **V7 Polish** bằng cách nạp lại mạng nơ-ron PyTorch Seq2Seq (`P13`, khởi đầu `2015-06+`, `hl=120d`) và Ridge (`P12`, `2015-01+`) đã đẩy **5-Fold LOFO xuống `0.37356`**. Tuy nhiên, trên Kaggle Public LB, **V7 lại lùi điểm lên `0.36812` (`+0.00020` tệ hơn V6)**; sang **V8 GPU**, dù bổ sung trụ cột đơn lẻ kỷ lục `P19_XGB_GPU_Glob_Rec_14` (`5F = 0.37663`), việc vẫn giữ `P13/P12` khiến LB chỉ dừng ở `0.36796`.

**Nguyên nhân cốt lõi:** Khi đánh giá bằng trung bình 5 Fold, các Fold mùa hè (`Fold 2–5`: tháng 5–7) được `P13` và `P12` hỗ trợ giảm sai số khá tốt, làm điểm **5F LOFO** đẹp hơn. Nhưng riêng **Fold 1 (Tháng 8)** — đại diện gần nhất cho tập Test `16–31/08` — lại **bị kéo tụt từ `0.37662` (V6) lên `0.37678` (V7) và `0.37689` (V8)** do `P13` và `P12` không được huấn luyện qua chu kỳ tháng 8 năm 2014 và dùng `halflife` suy giảm quá ngắn. Khi **V9 Sniper** áp dụng cổng kép khắt khe loại `P13/P12` và neo chặt quanh V6, điểm LB cũng chỉ nhích lại `0.36794`, chứng minh toàn bộ họ mô hình V6–V9 đã **bão hòa quanh `0.36792–0.36796`** vì dùng chung một phép biến đổi đặc trưng cây, chung hàm suy giảm thời gian tuyến tính, và không thể ngoại suy xu hướng tăng trưởng.

**Cách xử lý (`V10 → V11`):** Để phá vỡ trần bão hòa, **V10 Breakthrough** thay đổi tận gốc 4 cơ chế: (1) trọng số theo mùa **`seasonal_exp_decay(alpha=2.0)`** ưu tiên các cửa sổ lịch sử cùng thời điểm tháng 8 hàng năm; (2) **LightGBM Piecewise-Linear Trees (`linear_tree=True`)** gắn hồi quy tuyến tính tại mỗi lá cây để mở khóa khả năng ngoại suy thay vì kẹt bậc thang; (3) **Hurdle phần dư Ridge 2 tầng (`P28`)** và (4) **2-Regime Meta-Ensemble** tách 15 ngành dày và 18 ngành thưa. Đến **V11 Leap**, hệ thống bổ sung thêm 3 tín hiệu trực giao hoàn toàn mới (nội suy đóng cửa `7,558` ngày + hồi quy tương quan chéo `1,782 × 16` + mô hình chuyên biệt `Sparse18` + `LOFO global_shift_shrink`). Nhờ đó, **LB bứt phá liên tiếp từ `0.36792` → `0.36769` (V10) → `0.36731` (V11)**.

### Ngưỡng 3 — Nghịch lý V12 Zenith: Phá kỷ lục mọi thước đo CV nhưng Public LB lại kém nhẹ V11 (`0.36733` vs `0.36731`)
Trong **V12 Zenith**, toàn bộ 6 trụ cột mới (`P39..P44`) đều đạt chất lượng xuất sắc: **5-Fold LOFO phá kỷ lục xuống `0.373203`** (`-0.000077` so với V11), **3-Fold LOFO xuống `0.373194`** (`-0.000172`), và ngay cả **Fold 1 Tháng 8 cũng lập kỷ lục mới `0.375653`** (`-0.000220`). Thế nhưng khi nộp lên Kaggle, V12 chỉ đạt **`0.36733`**, kém **`0.00002`** so với V11 (`0.36731`).

**Phân tích pháp chứng tìm ra chính xác 2 nguyên nhân gốc rễ trong dữ liệu Test (`2017-08-16..31`) vs OOF (`2017-05-28..08-15`):**
1. **Hiệu ứng dội sóng Quốc lễ `2017-08-11` vào đúng Thứ Sáu `2017-08-18` (Test Day 3):** Ngày `2017-08-11` (Thứ Sáu, `t_0 - 4`) là Quốc lễ **Primer Grito de Independencia** của Ecuador khiến doanh số tăng vọt bất thường đúng trước ngày chốt sổ `2017-08-15`. Điểm mù chí mạng nằm ở chỗ **cả 5 Fold OOF (`2017-05-28..08-15`) đều KHÔNG có ngày Quốc lễ nào rơi vào cửa sổ `[t_0 - 6 .. t_0]`**, nên lỗi này vô hình trên toàn bộ CV! Khi sang tập Test, kiến trúc mạng sâu **`P44_DL_Seq2Seq_Seas_V12`** dùng skip-connection `t - 7` chưa khử lễ (`aug18 - aug25 = +0.0947` trên thang `log1p`, chiếm `9.56%` trọng số trên nhóm ngày `D3–7`) và **`P39_FootTraffic_PromoShift_Spatial_Ridge`** dùng `21` ngày lag thô chưa khử lễ (`aug18 - aug25 = +0.0747`) đã phản xạ lại cú tăng giả của ngày `2017-08-11` sang đúng Thứ Sáu **`2017-08-18`**, đẩy tổng doanh số dự báo ngày `2017-08-18` của V12 lên **`773,639`** (vống **`+7,837`** đơn vị so với V11 `765,802`, `d12_11 = +0.00742` — lớn nhất trong 16 ngày Test!), đồng thời hai mô hình này dự báo thấp kỳ lương `2017-08-31` (`3.48–3.50` so với các cây `3.55–3.57`).
2. **Độ dịch chuyển hiệu chỉnh nhỏ hơn trên nền dự báo vẫn hơi vống ở Tháng 8:** Các cây Direct RMSE (`P41/P42`) và `P44` triệt tiêu thiên lệch âm của tầng Hurdle, khiến mức lệch trung bình trên 5-Fold OOF giảm đi và bộ hiệu chỉnh LOFO chọn mức dịch xuống nhẹ hơn (`b = -0.00626` ở V12 so với `-0.00789` ở V11), làm `mean log1p` toàn bộ tập Test của V12 cao hơn V11 `+0.00092` trong khi Fold 1 Tháng 8 thực tế vẫn còn thiên lệch dự báo cao (`y - pred = -0.029` đến `-0.032`).

---

## 4. Phân Tích Chi Tiết Từng Phiên Bản Mô Hình (V1 – V12)

### V1: LightGBM Baseline & Thử Nghiệm Đơn Kiến Trúc Khởi Đầu
- **Lý do áp dụng:** Thiết lập mốc chuẩn (`benchmark`) nhanh, chống rò rỉ tương lai trên toàn lưới để kiểm định hạ tầng xử lý dữ liệu và xác định hành vi từng họ thuật toán (GBDT, Linear, Deep Learning).
- **Ý tưởng hoạt động:** Huấn luyện hồi quy trực tiếp trên biến mục tiêu `y = log1p(sales)` sao cho hàm mất mát RMSE tối thiểu hóa trực tiếp metric RMSLE của cuộc thi. Để tránh dùng dữ liệu bán hàng trong khung 16 ngày dự báo, mọi biến trễ được dịch cứng từ `t - 16` trở về trước.
- **Các thành phần bên trong (`src/features.py`, `src/train_lgb.py`, `src/train_full_submission.py`, `src/hybrid_model.py`, `src/train_dl.py`, `src/train_catboost.py`):**
  - *Đặc trưng:* `lag 16, 17, 18, 21, 28, 35, 42` trên `log_sales`; `rolling_mean_7/14/28` và `rolling_std_7` tính trên `lag_16`; biến lịch, ngày lễ, giá dầu thô và biến phân loại tĩnh (`store_nbr`, `family`, `city`, `state`, `type`, `cluster`).
  - *Mô hình:* LightGBM (`750` vòng, `lr=0.08`, `num_leaves=63`, `max_depth=8`, `2016-01-01+`, loại bỏ dòng ảo trước ngày mở cửa Store `52`); đi kèm các kịch bản so sánh Hybrid Ridge+LGB, CatBoost, PyTorch MLP Entity Embeddings và hậu xử lý ép `0` cho `53` chuỗi lịch sử bằng `0` tuyệt đối.
- **Thời gian huấn luyện:** Khoảng `2–5 phút` trên CPU 16 luồng cho mô hình baseline toàn cục.
- **Kết quả đạt được:** Thiết lập chuẩn so sánh ban đầu sạch hoàn toàn về mặt đường ống, nhưng điểm hội tụ còn xa ngưỡng tối ưu do mất toàn bộ thông tin `lag 1..15` ở các chân trời gần (`h = 1..15`).

### V2: Multi-Architecture Direct Ensemble & Đặc Trưng Dịch Gốc Theo Chân Trời
- **Lý do áp dụng:** Khắc phục tình trạng mất thông tin gần gốc của V1 bằng cách thiết kế `features_v2.py` dịch chuẩn xác mốc thời gian `u = t - h`, đồng thời giảm phương sai dự báo bằng cách phối hợp nhiều kiến trúc khác biệt.
- **Ý tưởng hoạt động:** Mỗi dòng dữ liệu gắn với một chân trời `horizon` cụ thể và luôn chỉ truy cập lịch sử tính đến đúng ngày gốc `u = t - h`. Khi tổ hợp các mô hình có cách biểu diễn không gian đặc trưng khác nhau (cây bất đối xứng LightGBM, cây đối xứng CatBoost, mạng ResNet liên tục), sai số ngẫu nhiên độc lập bị triệt tiêu đáng kể.
- **Các thành phần bên trong (`src/features_v2.py`, `src/train_full_v2_ensemble.py`):**
  - *Nâng cấp đặc trưng:* Mặt nạ `NaN` trước ngày mở cửa cho 8 chi nhánh mới (`STORE_OPENINGS`), thống kê cùng thứ trong tuần (`dow_mean_4/8`, `dow_median_4`, `dow_ewm_4`), chuỗi thời gian gián đoạn (`days_since_positive`), lưu lượng khách `transactions.csv`, tỷ lệ YoY và tổng hợp chéo theo `Family`/`Store`/`State-Family`.
  - *6 trụ cột trong tổ hợp (trên dữ liệu `2016-01-01+`, `halflife = 90–120d`):* `LGB_DeepWide` (`h=16`, `leaves=127`, 2 seeds, trọng số `0.2947`), `LGB_4B_Deep` (`4-Bucket h=4,8,12,16`, `leaves=127`, `0.2286`), `CatBoost` (`depth=7`, `0.1555`), `LGB_4B_63` (`0.1461`), `NN_ResMLP` (PyTorch `TabularResNet` học phần dư quanh mỏ neo `0.55×dow_ewm_4 + 0.45×ewm_015`, 2 seeds, `0.1065`) và `LGB_Direct_63` (`0.0685`).
- **Thời gian huấn luyện:** Khoảng `15–25 phút` trên CPU cho toàn bộ 6 trụ cột full-data.
- **Kết quả đạt được:** **3-Fold LOFO = `0.38276`** (`All-OOF = 0.38203`, `Fold 1 = 0.39134`), đạt **Kaggle Public LB = `0.40266`**.

### V3: Two-Stage Hurdle Multi-Architecture Super-Ensemble
- **Lý do áp dụng:** V2 sử dụng hồi quy trực tiếp trên chuỗi có > 30% giá trị bằng `0`, khiến phần lớn cây phân chia phải "cân bằng gượng" giữa trạng thái mở bán/không bán và độ lớn doanh số, tạo thiên lệch dương trên các chuỗi 0 hoặc thưa thớt.
- **Ý tưởng hoạt động:** Mô hình hóa quy trình phát sinh doanh số qua 2 bước tách biệt theo **Hurdle Two-Stage**: (1) Bộ phân loại nhị phân ước lượng xác suất chuỗi có phát sinh giao dịch dương `p_pos = P(sales > 0)`; (2) Bộ hồi quy huấn luyện **duy nhất trên các quan sát dương** để ước lượng cường độ `μ_pos = E[log1p(sales) | sales > 0]`; kết quả cuối lấy `ŷ = p_pos × μ_pos`. Song song mở rộng tập huấn luyện về `2015-01-01+`.
- **Các thành phần bên trong (`src/train_full_v3_hurdle.py`):**
  - *7 trụ cột đa mô hình:* `LGB_Fam_Hurdle_15` (tách 33 mô hình LightGBM Hurdle cho từng ngành hàng, 2 seeds, trọng số `0.3096`), `LGB_4B_Hurdle_15` (`0.2418`), `LGB_5B_Hurdle_16` (`2016+`, `0.1556`), `LGB_Hurdle_15` (`0.1366`), `Ridge_Interact_15` (33 mô hình Ridge tương tác theo ngành, `0.0682`), `NN_ResMLP_16` (2 seeds, `0.0491`) và `XGB_Hurdle_15` (`hist`, `0.0392`).
- **Thời gian huấn luyện:** Khoảng `25–35 phút` (CPU) vì mỗi trụ cột cây phải huấn luyện gấp đôi số mô hình (Classifier + Regressor).
- **Kết quả đạt được:** **3-Fold LOFO giảm mạnh `-0.00471` xuống `0.37805`** (`0.37809` LOFO / `0.37754` All-OOF, `Fold 1 = 0.38279`); **Kaggle Public LB cải thiện từ `0.40266` xuống `0.39725`** (`-0.00541`).

### V4: Multi-Feature V3 & Tổ Hợp Phân Khúc 2 Nhánh *(Thoái lui #1)*
- **Lý do áp dụng:** Tham vọng tiếp tục đẩy sâu hiệu năng bằng cách kỹ thuật thêm hàng loạt đặc trưng riêng cho Hurdle (`features_v3.py`), bổ sung nhiều mô hình và tối ưu riêng trọng số cho nhóm ngành khó `SCHOOL AND OFFICE SUPPLIES`.
- **Ý tưởng hoạt động:** Xây dựng bộ đặc trưng `features_v3` tính tỷ lệ số `0` theo EWMA/DOW (`orig_ewm_zero_015`, `orig_dow_zero_4/8`), trung bình dương có điều kiện (`orig_pos_rmean_28`), tách ngày lương giữa/cuối tháng, độ trễ YoY đúng ngày `365`, kết hợp 11 trụ cột (8 trên `features_v3` + 3 trên `features_v2`) và chia tổ hợp 2 phân khúc riêng.
- **Các thành phần bên trong (`src/features_v3.py`, `src/train_full_v4_hurdle.py`):**
  - *11 trụ cột:* 8 trụ `V3_*` (`LGB_Fam`, `LGB_Fam_3B`, `LGB_Hurdle`, `LGB_5B`, `XGB`, `CatBoost depth=6`, `Ridge`, `NN_ResMLP`) + 3 trụ `V2_*` (`LGB_Fam`, `LGB_4B`, `LGB_5B`).
  - *Trọng số `SCHOOL` (4 trụ):* Tập trung `50.06%` vào `V2_LGB_Fam_Hurdle_15` và `43.33%` vào 2 trụ `V3_Fam`.
- **Thời gian huấn luyện:** Khoảng `45–60 phút` CPU cho 11 trụ cột full-data.
- **Kết quả đạt được & Vấn đề phát sinh:** **3-Fold LOFO đạt `0.37674`** (`[0.38064, 0.38402, 0.36557]`), tuy nhiên **khả năng tổng quát hóa thực tế đi xuống** do đặc trưng `features_v3` rườm rà làm loãng cây và bảng trọng số riêng cho `SCHOOL` bị overfit nặng trên các ngày ngoài mùa tựu trường.

### V5: CleanTrain, Sửa Lỗi GlitchFix Cho Linear/NN & Kéo Lịch Sử Về `2014-05-01`
- **Lý do áp dụng:** Sửa triệt để hai nguyên nhân gây thoái lui ở V4 (`features_v3` và phân khúc `SCHOOL` overfit), mở rộng dữ liệu về `2014-05-01+` để cây học đủ 3 chu kỳ mùa tựu trường tháng 8, đồng thời xử lý các ngày cửa hàng đóng cửa làm nhiễm chuỗi huấn luyện.
- **Ý tưởng hoạt động:**
  1. Áp dụng **`CleanTrain`**: loại khỏi mẫu huấn luyện toàn bộ dòng trước khai trương, ngày `01/01` và các ngày toàn chi nhánh có tổng `sales ≤ 1e-3`.
  2. Áp dụng **`GlitchFix`** riêng cho Ridge và NN-ResMLP để vá các ngày rơi dữ liệu `onpromotion` đơn lẻ (từ `t-7`/`t-14`), tránh các mô hình tuyến tính đánh sập dự báo theo `onpromotion = 0`.
  3. Chuẩn hóa trọng số toàn cục duy nhất với phạt `L2 = 0.005` trên 9 trụ cột sạch.
- **Các thành phần bên trong (`src/train_full_v5_hurdle.py`):**
  - `Clean_Fam_3B_14` (`0.2185`), `Clean_Fam_14` (`0.2104`), `Clean_4B_14` (`0.1672`), `Clean_4B_15` (`0.1360`), `Clean_Glob_14` (`0.1273`), `Clean_XGB_15` (`0.0616`), `Clean_GF_Ridge_15` (`0.0504`), `Clean_CB_16` (`0.0266`), `Clean_GF_NN_16` (`0.0020`).
- **Thời gian huấn luyện:** Khoảng `40–55 phút` CPU cho 9 trụ cột full-data.
- **Kết quả đạt được:** **3-Fold LOFO = `0.37684`**, **`Fold 1 = 0.38040`** (`-0.00239` so với V3 `0.38279` trên Fold tháng 8). File V5 được giữ làm chuẩn đối chiếu pháp chứng, qua đó giúp phát hiện lỗi `2017-08-16` Broadcast ở tập Test (`V5` dự báo nhầm `1,443.4` đơn vị văn phòng phẩm vùng biển!).

### V6: Grandmaster Edition — Giải Cứu Broadcast `2017-08-16`, Closure `NaN` & Recursive `h=1`
- **Lý do áp dụng:** Phá tan khoảng cách `+0.019` giữa CV (`~0.377`) và Public LB (`~0.397`) bằng kiểm toán pháp chứng toàn diện trên dữ liệu Test, thiết kế bộ đặc trưng tối giản chống rò rỉ `features_v4.py`, và đưa vào cơ chế dự báo **đệ quy 1 bước (`Recursive`)** cùng **3-Week Pooled Exact-Horizon (`3WPool`)**.
- **Ý tưởng hoạt động:**
  1. **Giải cứu thảm họa Broadcast `2017-08-16` (`promo_mode="test_fix"`):** Bộ dò tự động phát hiện duy nhất ngày `2017-08-16` có ≥ 16 ngành đồng loạt gắn khuyến mãi trên ≥ 50/54 cửa hàng (`30,539` mã). Thuật toán chặn trần `min(p_raw, round(0.5×p(t-7) + 0.5×p(t+7)))` khôi phục về `16,225` mã, đồng thời vá 5 ngày rơi dropout nhưng giữ nguyên 4 sự kiện mega-promo cuối tháng thật của chuỗi Akí (`2017-08-30/31`). Thí nghiệm mô phỏng `A6_Sim` trên ngày thật `2017-08-02` chứng minh lỗi broadcast không sửa làm sụp đổ RMSLE từ `0.37714 → 0.79594`, và `test_fix` giải cứu `-0.39805` RMSLE.
  2. **Che mặt nạ `NaN` cho ngày đóng cửa (`sales_clean`):** Biến các ngày đóng cửa sửa chữa kéo dài của Store `18` (`08–12/2016`) và Store `25` (`08–10/2016`) thành `NaN` trước khi tính rolling/DOW/YoY, triệt tiêu lỗi tụt mức YoY giả tạo.
  3. **Kiến trúc đa mô hình 20 trụ cột 5-Fold CV (`src/train_cv_*_v6.py`) & Tuyển chọn 8 trụ cột `2014-05+` (`M2_Horizon_uniform`):** Phối hợp **1-Step Recursive** (`P14b` Global #1 đạt `5F=0.37689`, `P14c` Per-Family), **Stride-2 3-Week Pooled** (`P02` LGB `0.37775`, `P09` XGB GPU `0.37788`), **CatBoost GPU `h=16`** (`P11b` mạnh nhất tuần 2–3), và hậu xử lý **`zero_90d_excl_school`** (`1,280` ô bằng `0`).
- **Các thành phần bên trong (`src/features_v4.py`, `src/optimize_ensemble_v6.py`, `src/train_full_v6_grandmaster.py`):**
  - Toàn bộ 182 đặc trưng trong `features_v4.py` và 2 bộ đệ quy đều vượt qua kiểm tra **100× biến đổi doanh số/lượt khách tương lai với sai khác `0.00e+00`**.
  - 8 trụ cột hoạt động: `P14b_LGB_Glob_Rec_14` (`0.2417`), `P14c_LGB_Fam_Rec_14` (`0.1607`), `P11b_CB_GPU_h16_14` (`0.1429`), `P04_LGB_Fam_h16_14` (`0.1365`), `P02_LGB_3WPool_ExactH_14` (`0.1098`), `P09_XGB_GPU_3WPool_14` (`0.1034`), `P05_LGB_Fam_4BW_14` (`0.0930`), `P01_LGB_Glob_h16_14` (`0.0121`).
- **Thời gian huấn luyện:** Tổng thời gian chạy 5-Fold CV cho 20 trụ cột: `32,038 giây` (`534.0 phút` ≈ `8.9 giờ`, gồm 16 trụ lõi `434.2 phút` và 4 trụ nâng cấp `2014+` `99.7 phút`); huấn luyện Full-data 8 trụ cột: ~`45–60 phút`.
- **Kết quả đạt được:** **5-Fold LOFO = `0.37367 ± 0.00615`** (`3-Fold = 0.37407`, `Fold 1 = 0.37662`), **Kaggle Public LB vọt từ `0.39725` xuống `0.36792` (`-0.02933`)**.

![Phân tích Counterfactual What-If SHAP chứng minh sửa lỗi Broadcast ngày 2017-08-16](figures_v7/v7_shap_counterfactual_broadcast_aug16.png)

### V7: Polish Edition — Đa Dạng Phi-Cây (Seq2Seq + Ridge) & Giảm Phương Sai *(Thoái lui #2)*
- **Lý do áp dụng:** Thử nghiệm đưa thêm hai họ mô hình hoàn toàn phi-cây đã có sẵn OOF 5-Fold (`P13_DL_Seq2Seq_MultiOut_16` PyTorch 1D-TCN+DLinear và `P12_Ridge_MH_Interact_15`), đồng thời tăng số seed cho trụ cột số 1 `P14b` lên 5 seeds để giảm phương sai đệ quy.
- **Ý tưởng hoạt động:** Ghép trọng số trơn qua 4 nhóm chân trời (`D1-2`, `D3-7`, `D8-14`, `D15-16`) với phạt mượt `lam_sm=0.002`, khóa trần trọng số `P13 ≤ 0.08`, `P12 ≤ 0.05` và gắn cổng chuyển riêng ngành `SCHOOL` về 8 trụ cây của V6 (do `P13` có `SCHOOL RMSLE = 0.764`).
- **Các thành phần bên trong (`src/train_v7_polish_pillars.py`, `src/optimize_ensemble_v7.py`):**
  - 8 trụ V6 (trong đó `P14b` nâng cấp từ 3 seeds lên **5 seeds**) + `P13_DL_Seq2Seq_MultiOut_16` (mạng Dilated TCN + skip DLinear 4 tuần, trọng số trung bình `0.0708` ngoài `SCHOOL`) + `P12_Ridge_MH_Interact_15` (`0.0098`).
- **Thời gian huấn luyện:** Tận dụng 100% OOF 5-Fold cache từ V6; phần bổ sung full-data tốn **`1,995.5 giây` (`33.3 phút`)**, trong đó `P14b` (+2 seeds) `204.3s`, `P12 Ridge` `87.2s`, và `P13 Seq2Seq` chạy 2 seeds trên CPU mất `1,704.0s`.
- **Kết quả đạt được & Vấn đề phát sinh:** **5-Fold LOFO cải thiện xuống `0.373557`** (`3-Fold = 0.37395`), **nhưng `Fold 1 (Tháng 8)` lại tăng lỗi từ `0.37662 → 0.37678`**, dẫn tới **Public LB tụt ngược lên `0.36812`** (`+0.00020` so với V6) do `P13` (`2015-06+`, `hl=120d`) và `P12` (`2015-01+`) thiếu dữ liệu mùa hè/tháng 8 năm 2014.

### V8: GPU Edition — Đưa Bộ Trụ Cột XGBoost CUDA & CatBoost GPU Lên `2014-05-01+`
- **Lý do áp dụng:** Tận dụng GPU RTX 4060 (`CUDA`) để huấn luyện nhanh 5 trụ cột `2014-05+` thuần GPU với cơ chế mới (`XGB Global/Family Recursive`, `XGB Lossguide 3WPool`, `CatBoost Global Recursive`), bổ sung sức mạnh phi-LightGBM vào tổ hợp V7.
- **Ý tưởng hoạt động:** Bù đắp độ trễ dự báo bằng bộ đệ quy GPU thuần `CUDA hist`, trong đó `P19_XGB_GPU_Glob_Rec_14` kết hợp khả năng chia ngẫu nhiên chặt chẽ của XGBoost với toàn bộ 3 chu kỳ tháng 8.
- **Các thành phần bên trong (`src/train_cv_v8_gpu_pillars.py`, `src/optimize_ensemble_v8.py`, `src/train_full_v8_gpu.py`):**
  - 5 trụ mới được huấn luyện CV: `P19_XGB_GPU_Glob_Rec_14` (`5F = 0.37663`, phá kỷ lục đơn lẻ của `P14b`), `P23_XGB_GPU_Lossguide_3WPool_14` (`0.37797`), `P22_XGB_GPU_Fam_h16_14` (`0.38076`), `P21_CB_GPU_Glob_Rec_14` (`0.38099`), `P20_XGB_GPU_Fam_Rec_14` (`0.38132`).
  - Tổ hợp LOFO chọn **`V8_11_P19`**: 10 trụ của V7 + **`P19`** (chiếm trọng số cao nhất toàn đội hình `0.2191`, riêng `D1-2` lên tới `0.2854`).
- **Thời gian huấn luyện:** Huấn luyện 5-Fold CV cho 5 trụ GPU: **`7,297.5 giây` (`121.6 phút`)** (`P19` chỉ mất `704.9s` cho cả 5 Fold); Full-data `P19` 3 seeds + ghép 10 trụ cached: **`259.2 giây` (`4.3 phút`)**.
- **Kết quả đạt được:** **5-Fold LOFO hạ xuống `0.373498`** (`3-Fold = 0.37393`), kéo **Public LB từ `0.36812` về `0.36796`** (`-0.00016`), nhưng vẫn thua V6 `0.00004` vì vẫn giữ lại cặp `P13/P12` gây hại cho **Fold 1 (`0.37689`)**.

### V9: Sniper Edition — Kiểm Định Cổng Kép & Xác Nhận Điểm Bão Hòa
- **Lý do áp dụng:** Thực nghiệm cô lập tác động của việc giữ lại `P13/P12` ở V7–V8 bằng một quy trình "bắn tỉa" siết cổng kép (**Dual-Gate**: bắt buộc cải thiện **đồng thời** cả `5-Fold LOFO < 0.373671` và `Fold 1 < 0.376620`), đồng thời kiểm định mô hình ngắn hạn hậu động đất (`P24_Rec_Recent_2016Plus`).
- **Ý tưởng hoạt động:** Giữ đúng 8 trụ cột `2014-05+` của V6 làm tâm neo mạnh (`lam_v6 = 0.002`), chỉ cho phép bổ sung các trụ mới nếu chứng minh cải thiện đồng thời trên mọi Fold và tháng 8; kiểm thử `P24` (chỉ học từ `2016-06-01`, `hl=90d`) để xem nhịp tăng trưởng gần nhất có giúp tháng 8/2017 tốt hơn không.
- **Các thành phần bên trong (`src/run_v9_sniper.py`):**
  - `P24_Rec_Recent_2016Plus` (LGB + XGB GPU Recursive từ `2016-06+`) đạt `F1 = 0.39164`, `5F = 0.38023` — làm xấu Fold 1 (`0.37674–0.37694`) nên bị **loại bỏ**.
  - Tổ hợp thắng cuộc: `95.9%` trên 8 trụ V6 + `4.1%` từ `P19_XGB_GPU_Glob_Rec_14` (4 nhóm chân trời).
- **Thời gian huấn luyện:** Toàn bộ script chạy **`374.6 giây` (`6.2 phút`)** (`309.4s` cho CV `P24`; 0 giây retrain full vì toàn bộ 9 trụ đã cached sẵn).
- **Kết quả đạt được:** **5-Fold LOFO = `0.373610`**, **Fold 1 = `0.376614`** (thắng V6 trên cả 5 Fold liên tiếp `[0.37661, 0.38213, 0.36328, 0.37348, 0.37254]`), **Public LB = `0.36794`**. Dù sạch hơn V7–V8, kết quả V6 (`0.36792`), V8 (`0.36796`) và V9 (`0.36794`) xác nhận rõ hệ thống **đã đụng trần bão hòa** nếu tiếp tục giữ nguyên cấu trúc đặc trưng/mô hình cũ.

### V10: Breakthrough Edition — Trọng Số Mùa Vụ, Cây Tuyến Tính Từng Phần & Tổ Hợp 2 Chế Độ
- **Lý do áp dụng:** Đập tan vùng bão hòa `0.36792–0.36812` của V6–V9 bằng những đột phá thực chất về **hàm trọng số theo mùa**, **kiến trúc cây có khả năng ngoại suy tuyến tính**, **học phần dư Ridge-Hurdle** và **phân tách chế độ Dense vs Sparse**.
- **Ý tưởng hoạt động (đã qua kiểm định Gate A/B/C/D trước khi huấn luyện 5-Fold):**
  1. **`seasonal_exp_decay(hl=240d, alpha=2.0, xmas_down=0.4)` (`src/features_v5_surgical.py`):** Cấp trọng số gấp đôi cho các tháng cùng chu kỳ mùa vụ (tháng 8 các năm `2014, 2015, 2016`) thay vì suy giảm đơn điệu theo thời gian.
  2. **LightGBM Piecewise-Linear Trees (`linear_tree=True`):** Gắn mô hình hồi quy tuyến tính ở nút lá của cây GBDT, giải quyết nhược điểm cố hữu của cây quyết định tiêu chuẩn khi không thể ngoại suy vượt đỉnh lịch sử (`SCHOOL` tăng trưởng từ `2,639/ngày` ở V6 lên `2,802/ngày` ở V10).
  3. **Hurdle Phần Dư Ridge 2 Tầng (`P28`):** Stage-1 Smooth Ridge bắt xu hướng vĩ mô dài hạn, Stage-2 XGBoost CUDA Hurdle sửa sai số phi tuyến.
  4. **Meta-Ensemble 2 Chế Độ × Chân Trời (`M4_50M2_50M3`):** Chia nhân quả thành **15 ngành thiết yếu dày (Dense Staples)** (ưu tiên mô hình Per-Family & Recursive) và **18 ngành thưa thớt (Sparse/Intermittent)** (ưu tiên `LinearTree` toàn cục `P30` lên tới `33.14%` ở `D15-16` và `P33`).
- **Các thành phần bên trong (`src/train_cv_v10*.py`, `src/optimize_ensemble_v10.py`, `src/train_full_v10_breakthrough.py`):**
  - Huấn luyện 9 trụ mới `P25..P34` (loại bỏ `BoundedTabResNetMH` ở Gate D và loại `P29` có `5F > 0.382`); top 3 trụ mới mạnh nhất: `P25_XGB_GPU_4BW_Seas_14` (`0.37666`), `P30_LGB_LinearTree_4BW_Seas_14` (`0.37667`), `P32_XGB_GPU_Rec_Seas_14` (`0.37667`).
  - Tổ hợp 18 trụ cột hoạt động (các trụ mới V10 chiếm tới **`62.1%` tổng trọng số**).
- **Thời gian huấn luyện:** Huấn luyện 5-Fold CV cho 9 trụ cột V10: **`14,214.1 giây` (`236.9 phút` ≈ `3.95 giờ`)**; Full-data retrain 2 seeds cho 10 trụ mới (nạp lại 8 cache cũ): **`100.5 phút`**.
- **Kết quả đạt được:** **5-Fold LOFO bứt phá xuống `0.373373`** (`3-Fold = 0.373516`, `Fold 1 = 0.376284`), giúp **Public LB phá vỡ mốc bão hòa xuống `0.36769`** (`-0.00023` so với V6!).

![Top ngành hàng có sai số RMSLE cao nhất và thấp nhất trên 5-Fold LOFO CV](figures_v7/v7_error_slice_families.png)

### V11: Grandmaster Leap — Nội Suy Đóng Cửa, Spatial-Temporal Ridge `1,782 × 16` & Chuyên Biệt Sparse18 *(Kỷ lục LB `0.36731`)*
- **Lý do áp dụng:** V10 vẫn phụ thuộc 100% vào một họ đặc trưng `G_CORE_V4` và bị thiên lệch ở nhóm **18 ngành hàng thưa thớt chiếm tới `83%` tổng sai số MSE**. V11 được xây dựng để bơm vào hệ thống 4 nguồn tín hiệu chưa từng xuất hiện.
- **Ý tưởng hoạt động:**
  1. **Nội suy nhân quả ngày đóng cửa & sụt giảm cục bộ (`src/features_v11_closure.py`):** Phát hiện tự động `7,552` ngày đóng cửa bằng `0` cộng `6` ngày sự cố bán một phần nặng (`0 < st_sales < 0.15 × store_median`, tính chặt `< 2017-05-01`), gán `sample_weight = 0`, giảm nhiễu tích trữ động đất tháng 4–5/2016 (`0.35×`), và nội suy chuỗi sạch `mat_log_interp` qua khoảng đóng cửa (đồng thời khôi phục YoY cho Store `18` và `25` bằng trung bình 2 năm).
  2. **Hồi quy không-thời gian đa đầu ra đồng thời (`P35_CrossSeries_MultiOut_Ridge`):** Dự báo đồng thời toàn bộ `54 cửa hàng × 16 ngày` cho mỗi ngành từ ma trận trễ 21 ngày sạch đóng cửa, tương quan chéo cùng Thành phố/Cluster/Type, `16` nhân tố SVD vĩ mô, cùng thông tin khuyến mãi, ngày lương, quốc lễ và tựu trường (`0.00e+00` trên kiểm tra rò rỉ `100×`).
  3. **Mô hình chuyên biệt cho 18 ngành thưa (`P36b_Sparse18_LGB_LinTree_4BW_14`):** Huấn luyện riêng trên 18 ngành thưa với đặc trưng Croston/gián đoạn (`nonzero_rate_14d/28d/56d`, `log1p_days_since_pos`, `store_promo_spillover`) và cách ly hoàn toàn trọng số vào nhánh `sparse`.
  4. **Hiệu chỉnh dịch chuyển có thu nhỏ theo LOFO (`Strictly-LOFO Shift Calibration`):** Phát hiện các mô hình Hurdle hai tầng thường có thiên lệch nhẹ dưới mức trung bình `log1p`; kiểm định `global_shift_shrink(shrink=0.65, b=-0.007886)` khép kín từng fold LOFO.
- **Các thành phần bên trong (`src/train_v11_grandmaster_leap.py`):**
  - 21 trụ cột hoạt động (`M4_50M3`, `P36a` tự động bị tỉa bỏ), trong đó **`P35` đứng top 8 trọng số toàn hệ thống (`eff_w = 0.0540`)**, `P38_V11Clean_LGB_LinTree_Rec_Seas_14` (`0.0286`), `P37` (`0.0069`) và `P36b` (`max_w = 0.0420` trong `Sparse18`).
- **Thời gian huấn luyện:** Huấn luyện 5-Fold CV cho 5 trụ cột mới: **`5,759.9 giây` (`96.0 phút`)**, đáng chú ý **`P35 Spatial Ridge` chỉ mất `91.9 giây`**; Full-data cho 4 trụ mới (tái sử dụng `18` cache của V10): ~`30–40 phút`.
- **Kết quả đạt được:** **5-Fold LOFO = `0.373279`** (`3-Fold = 0.373366`, **`Fold 1 = 0.375873`** lần đầu phá mốc `< 0.37600`), xác lập **kỷ lục Public LB cao nhất dự án: `0.36731`** (bước nhảy **`-0.00038`** so với V10 và **`-0.00061`** so với V6!).

### V12: Zenith Edition — Lưu Lượng Khách 2 Tầng, Exact-16H, Direct-RMSE & Seq2Seq Nâng Cấp *(Kỷ lục CV `0.373203`)*
- **Lý do áp dụng:** V11 vẫn còn `94.6%` trọng số tập trung vào các mô hình **Hurdle** (dễ mang thiên lệch chọn lọc) và gặp hiện tượng sai số "răng cưa" tại ranh giới gộp chân trời `4BW` (`h=6: +0.0252` → `h=8: -0.0084` → `h=14: +0.0106`), đồng thời chưa khai thác hết tín hiệu dự báo trực tiếp **lượt giao dịch khách hàng (`transactions.csv`)** và biến động khuyến mãi từ gốc tới đích.
- **Ý tưởng hoạt động:**
  1. **`P39_FootTraffic_PromoShift_Spatial_Ridge`:** Tầng 1 dùng Spatial-Temporal Ridge với **5 block OOF không chồng chéo (`±16` ngày đệm)** để dự báo `log1p(transactions)` toàn bộ 54 cửa hàng × 16 ngày (đạt RMSLE `0.07352`), sau đó đưa lượt khách dự báo này cùng độ chênh khuyến mãi `P[t+h] - P_rm14[t_0]` vào tầng 2 dự báo doanh số (`5F = 0.39424`, `F1 = 0.39181`, vượt qua kiểm định `100×` rò rỉ `0.00e+00`).
  2. **Bộ đôi `Exact-16H` (`P40` Hurdle `5F=0.37792` & `P41` Direct `log1p` RMSE `5F=0.37979`):** Huấn luyện `16` mô hình XGBoost CUDA tách biệt cho từng ngày `h = 1..16`, nhân đôi trọng số `2×` cho các gốc cùng thứ `DOW`, triệt tiêu hoàn toàn thiên lệch răng cưa giữa các giỏ chân trời.
  3. **Đa dạng Direct-RMSE & Deep Learning V12:** Bổ sung `P42_LGB_LinTree_Direct_4BW_Seas` (`5F = 0.37816`), `P43_CB_GPU_Direct_3WPool_Seas` (`5F = 0.38237`) và **`P44_DL_Seq2Seq_Seas_V12`** (nâng cấp từ V6/V7 bằng dữ liệu nội suy đóng cửa `features_v11`, trọng số mùa vụ `alpha=2.0`, đặc trưng YoY & promo-shift tương lai, kết hợp cổng `Causal SCHOOL Gate` chuyển `SCHOOL` về `P30` giúp giảm 5F của `P44` từ `0.38989 → 0.38631`).
- **Các thành phần bên trong (`src/train_v12_zenith.py`):**
  - Toàn bộ `6` trụ cột mới (`P39..P44`) đều giữ được trọng số trong **`27` trụ cột hoạt động** (`M4_35M3(lr=0.003,lg=0.0005)` + `global_shift_shrink(shrink=0.6, b=-0.006262)`), trong đó **`P39` đứng hạng #7 (`eff_w = 0.0656`)** và **`P44` đứng hạng #10 (`eff_w = 0.0429`)**.
- **Thời gian huấn luyện:** Huấn luyện 5-Fold CV 6 trụ cột mới: **`23,663.9 giây` (`394.4 phút` ≈ `6.57 giờ`)** (nặng nhất là `P44 Seq2Seq` chạy trên CPU `8,702.0s` và `P40+P41 Exact16H` `10,102s`); Full-data 2 seeds cho 5 trụ mới: **`93.6 phút`**.
- **Kết quả đạt được:** Vượt Hard Promotion Gate toàn diện để trở thành **kỷ lục CV mọi thời đại (`5F = 0.373203`, `3F = 0.373194`, `Fold 1 = 0.375653`)**. Tuy nhiên trên Kaggle Public LB, hiệu ứng dội sóng Quốc lễ `2017-08-11` vào ngày `2017-08-18` (từ `P44` và `P39`) kết hợp mức dịch `b` nhỏ hơn V11 làm V12 dừng ở **`0.36733`** (kém V11 `0.00002`).

---

## 5. Kết Luận, Lựa Chọn Phiên Bản Nộp Bài & Hướng Cải Tiến Tiếp Theo (V13)

Từ mốc **V2 (`0.40266`)** tới kỷ lục **V11 (`0.36731`)**, tổng mức cải thiện Public LB đạt **`-0.03535` RMSLE** (tương ứng **5-Fold LOFO giảm từ `~0.38276` xuống `0.37320`**). Ba bài học thực chiến lớn nhất rút ra qua 12 thế hệ mô hình là:

- **Bài học 1 — Pháp chứng dữ liệu quyết định 80% bước nhảy LB:** Việc tìm ra lỗi Broadcast ngày `2017-08-16` và đóng cửa Store `18/25` mang lại bước nhảy `-0.02933` LB mà không một thuật toán ML phức tạp nào tự bù đắp được.
- **Bài học 2 — Điểm CV trung bình không đủ bảo chứng cho tháng 8:** Bất kỳ mô hình nào có cửa sổ lịch sử thiếu chu kỳ tháng 8 năm 2014 (`V7/V8 P13/P12`) hoặc nhạy với sự kiện cục bộ hiếm gặp (`V12` dội lễ `2017-08-11` sang `2017-08-18`) đều có thể cải thiện trung bình 5 Fold nhưng suy giảm trên Test thực tế.
- **Bài học 3 — Đa dạng kiến trúc thực sự thắng tăng tham số:** Chuyển từ cây thuần túy sang tổ hợp **Cây Tuyến Tính Từng Phần (`LinearTree`) + Đệ quy 1 bước + Spatial Ridge `1,782 × 16` + Chuyên biệt `Sparse18` + Hurdle/Direct** giúp V10–V12 liên tục phá vỡ trần bão hòa của V6–V9.

**Khuyến nghị sử dụng & Nâng cấp tiếp theo:**
- **Bản nộp tốt nhất hiện tại để dùng làm kết quả chính thức trên Public LB:** **`submissions/submission_v11_leap.csv` (`0.36731` LB)** — đang giữ hạng #1 toàn bộ các lần nộp.
- **Hướng khắc phục trực tiếp cho V13 (mục tiêu `< 0.3670` LB):** (1) Khử trung hòa hiệu ứng ngày Quốc lễ `is_true_holiday` ra khỏi chuỗi lịch sử `mat_log_interp` trước khi nạp vào skip-connection `t-7` của **`P44_DL_Seq2Seq`** và lag `21` ngày của **`P39`/`P35`** để triệt tiêu hoàn toàn cú dội giả `2017-08-18`; (2) Duy trì đồng bộ mức hiệu chỉnh dịch xuống `b ≈ -0.0079` như V11 cho nửa cuối tháng 8; và (3) Bổ sung kiểm định **Holiday-Adjacent Fold Audit** (kiểm tra riêng các gốc dự báo nằm ngay sau ngày lễ trong lịch sử) để mọi điểm mù tương tự `2017-08-11` đều lộ diện ngay trên CV.

---
*Báo cáo kỹ thuật tổng hợp từ mã nguồn `src/`, log thực thi huấn luyện và tệp kiểm định `work_v6/` của dự án Kaggle Store Sales (V1–V12).*
