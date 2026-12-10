# soc-autoclose-risk-control

Auto-close alert trong SOC có chứng nhận rủi ro khi label bị chọn lọc (selective labels).

SOC thường auto-close các incident có score dưới một threshold và escalate phần
còn lại cho analyst. Chọn threshold từ các verdict trong quá khứ khó hơn vẻ
ngoài: incident đã bị auto-close thì không bao giờ có verdict, nên chính những
incident thật bị threshold bỏ sót lại không để lại dấu vết nào trong dữ liệu.
Recalibration chỉ dựa trên các label tình cờ quan sát được vì thế đánh giá thấp
tỷ lệ bỏ sót, và threshold trôi dần lên theo thời gian.

Repo này hiện thực và đánh giá một cách chọn threshold có bảo đảm với mẫu hữu
hạn (finite-sample guarantee), vẫn đúng khi thiếu label:

> Trong mỗi recalibration window, threshold được chọn `tau` thỏa
> `P( FNR(tau) <= beta ) >= 1 - delta`, với FNR là tỷ lệ incident thật bị
> auto-close.

Đây là mã nguồn của luận văn thạc sĩ về audit-calibrated risk control cho
triage alert. Repo có đủ những gì cần để chạy lại thực nghiệm: phương pháp, bộ
mô phỏng closed loop, pipeline dữ liệu cho GUIDE và các bộ alert, bảy thực
nghiệm E1–E7 có tiêu chí đăng ký trước (pre-registered) cùng phần thống kê, và
bộ kiểm thử.

## Cách hoạt động

1. **Audit lottery.** Mỗi incident bị auto-close vẫn được gửi cho analyst với
   xác suất biết trước `pi(x) >= pi_min` (đồng đều, hoặc dồn về gần threshold
   theo Neyman allocation). Incident được escalate luôn có label, nên mỗi
   incident `i` có label với propensity `p_i` đã biết.
2. **Ước lượng theo thiết kế (design-based).** Label được nhân trọng số
   `1 / p_i` (Horvitz-Thompson) hoặc kết hợp với xác suất mô hình `m(x)`
   (doubly robust). Cả hai đều không chệch mà không cần mô hình hóa lý do thiếu
   label.
3. **Ràng buộc tuyến tính.** `FNR(tau) <= beta` đúng khi và chỉ khi trung bình
   của `Z_i(tau) = u_i (1{s_i <= tau} - beta)` không dương, nên mỗi threshold
   ứng viên chỉ cần một upper confidence bound cho trung bình của một biến bị
   chặn.
4. **Testing by betting.** Một betting martingale (Waudby-Smith và Ramdas)
   kiểm định `E[Z(tau)] > 0`; bound Hoeffding và empirical Bernstein được giữ
   để so sánh. Miền giá trị của từng số hạng lấy theo audit floor có hiệu lực
   lúc incident đó đến.
5. **Fixed-sequence testing.** Các ứng viên được kiểm định từ bảo thủ nhất trở
   lên và dừng ở lần đầu không chứng nhận được (RCPS / Learn then Test): không
   cần union bound trên grid vì FNR tăng theo `tau`.
6. **Closed loop.** Cuối mỗi window, threshold được recalibrate trên `K`
   window gần nhất có label đã matured (quyết định cách đây ít nhất `L_max`
   giờ, để label delay không gây chệch ước lượng).

Phần mở rộng: proxy doubly robust, audit chủ động, adaptive target cho drift
(ACI, chỉ thắt chặt), chứng nhận theo nhóm tenant (Mondrian) và density-ratio
weights cho tenant mới. Phần toán ở [docs/method.md](docs/method.md); kế hoạch
nghiên cứu tóm tắt ở [docs/ke-hoach-nghien-cuu.md](docs/ke-hoach-nghien-cuu.md).

## Các phương pháp so sánh

| Mã | Phương pháp | Label dùng | Bảo đảm |
|---|---|---|---|
| B0 | Threshold cố định chọn trên dữ liệu lịch sử có label đầy đủ | Chỉ lịch sử | Không |
| B1 | Recalibration theo window trên label quan sát được, không trọng số | Escalate + audit | Không (bị chệch) |
| B2 | Split conformal hai threshold trên label quan sát được | Escalate + audit | Chỉ khi label đầy đủ và exchangeable |
| B3 | Chứng nhận false-omission rate chỉ từ mẫu audit (audit rate hằng, martingale test) | Chỉ audit | FOR, audit rate hằng |
| P1 | IPW + betting bound + fixed-sequence testing, audit đồng đều | Tất cả, có trọng số | FNR trong window (A1–A4) |
| P1-FOR | P1 với ràng buộc FOR, để so với B3 | Tất cả, có trọng số | FOR |
| P2 / P2-DR | P1 với audit chủ động (Neyman) / với proxy doubly robust | Tất cả, có trọng số | FNR |
| P3 | P1 với sliding window và adaptive target | Tất cả, có trọng số | Kiểm chứng bằng thực nghiệm khi có drift |
| P4 | P1 theo nhóm tenant (Mondrian, `delta / G`), có thể thêm density-ratio weights | Tất cả, có trọng số | Theo nhóm |
| Oracle | Threshold lớn nhất có FNR <= beta trên label ẩn của window | Label ẩn | Mốc so sánh mức tự động hóa |

## Cấu trúc repo

```
configs/                 default.yaml và một file YAML cho mỗi thực nghiệm (E1–E7, ablations)
docs/                    phương pháp, thực nghiệm, dữ liệu, tái lập, kế hoạch nghiên cứu
notebooks/               ví dụ trên một stream tổng hợp (không chạy thực nghiệm từ notebook)
scripts/                 tải và chuẩn bị dữ liệu, một script cho mỗi thực nghiệm, sinh báo cáo
src/autoclose/
  calib/                 calibration set, estimator, bound, chọn threshold, baseline,
                         nhóm Mondrian, adaptive target, density-ratio weights
  sim/                   bộ mô phỏng closed loop: audit design, label delay, phương pháp, runner
  data/                  stream tổng hợp có rủi ro biết trước, GUIDE, AIT-ADS, bộ alert, SOC lab, drift
  features/              hàm tạo feature an toàn theo thời gian (out-of-fold rate, trailing count)
  scorers/               scorer logistic, gradient boosting, rule-based kèm m(x) đã calibrate
  eval/                  thống kê, tổng hợp, hình, tiêu chí đăng ký trước và báo cáo
  experiments/           mở rộng grid và chạy thực nghiệm
tests/                   kiểm thử đơn vị, pipeline, bộ mô phỏng và tính hợp lệ thống kê
```

## Cài đặt

Cần Python 3.10 trở lên.

```bash
git clone https://github.com/cvdoancyber/soc-autoclose-risk-control.git
cd soc-autoclose-risk-control
python -m pip install -e ".[dev]"          # thêm ,lightgbm,parquet cho bản đầy đủ
make test                                   # kiểm thử nhanh (khoảng 15 giây)
make test-all                               # gồm cả kiểm thử thống kê chậm
```

Không có `lightgbm` thì scorer gradient boosting dùng
`HistGradientBoostingClassifier` của scikit-learn; không có `pyarrow` thì bảng
được ghi dạng `.csv.gz` thay cho Parquet.

## Chạy nhanh (dữ liệu tổng hợp, vài phút)

```bash
python -m autoclose.experiments.run --exp e1 --profile quick     # hoặc: make e1
python -m autoclose.eval.report                                  # sinh results/*/*/report.md
make quick                                                       # mọi thực nghiệm, profile quick
```

Mỗi lần chạy ghi vào `results/<thực nghiệm>/<profile>/`: bản ghi theo từng
window (`runs.parquet`), bảng tổng hợp theo cấu hình và phương pháp
(`summary.csv`), `config.json` (cấu hình đã resolve, seed, phiên bản thư viện,
revision của mã), các hình, và sau `make report` là `report.md` gồm các bảng,
kiểm định theo cặp và kết luận cho từng tiêu chí đăng ký trước. Profile `quick`
chỉ để kiểm tra chạy được (stream nhỏ, 10 lần lặp); kết quả dùng cho luận văn
lấy từ `--profile full` (200 lần lặp, grid đầy đủ) hoặc `--profile main` (cấu
hình chính, 500 lần lặp).

Có thể gọi phương pháp trực tiếp:

```python
from autoclose.calib import CalibrationSet, rcps_threshold

cs = CalibrationSet(s=scores, y=labels_or_nan, observed=observed, p=propensities, floor=floors)
tau = rcps_threshold(cs, level=0.05, delta=0.10)        # threshold lớn nhất được chứng nhận, hoặc -inf
auto_close = new_scores <= tau
```

`labels_or_nan` phải là `NaN` ở mọi chỗ label chưa quan sát được; constructor
từ chối nếu thấy label ẩn.

## Dữ liệu thật

**GUIDE** (Microsoft Security Incident Prediction, khoảng 1 triệu incident từ
khoảng 6.100 tổ chức) không được phát hành lại trong repo. Khi đã cấu hình
Kaggle CLI:

```bash
make guide                     # scripts/download_guide.sh + scripts/prepare_guide.sh
make guide-runs PROFILE=full   # E1–E6 trên data/processed/guide_scored_gbm.parquet
```

Bước chuẩn bị tạo một dòng cho mỗi incident từ bằng chứng có trong 15 phút sau
alert đầu tiên, loại các trường sinh ra sau triage, tính feature lịch sử theo
kiểu out-of-fold, chia thời gian thành lịch sử (S1, 40%), warm-up (S2, 10%) và
đánh giá (S3, 50%), giữ lại 20% tenant cho E5 và chỉ fit scorer trên S1. Chi
tiết và quy tắc chống leakage: [docs/data.md](docs/data.md).

**Dữ liệu cấp alert** (E7): AIT-ADS, các bộ alert công khai dạng JSON lines và
alert của SOC lab ghép với nhật ký tấn công được đưa về cùng dạng bảng bằng
`python -m autoclose.data.prepare_alerts` (AIT-ADS chia theo kiểu
leave-one-scenario-out).

## Thực nghiệm

| | Câu hỏi | Phương pháp | Yếu tố chính | Tiêu chí đăng ký trước (quy tắc bác bỏ) |
|---|---|---|---|---|
| E1 | Recalibration ngây thơ có vi phạm không? (H1) | B0, B1, B2, P1 | beta × audit rate × window | Kiểm định nhị thức không cho thấy vi phạm của cả B1 và B2 ở đa số cấu hình |
| E2 | Tính hợp lệ và hiệu quả (H2a, H2b) | B3, P1, P1-FOR | beta × bound × budget | Cận dưới Clopper-Pearson đồng thời > delta ở bất kỳ đâu; trung vị automation < 50% oracle ở beta = 0,05, audit 2% |
| E3 | Audit chủ động có tiết kiệm label không? (H3) | P1, P2, P2-DR | budget × pi_min × scorer | Mức tiết kiệm audit trung vị ở cùng automation < 30%, hoặc khoảng tin cậy 95% chứa 0 |
| E4 | Drift theo thời gian (H4a) | P1, P3 | loại drift × tốc độ × K × gamma | Deployment violation của P3 > 2 delta ở đa số kịch bản drift |
| E5 | Tenant khác nhau và tenant mới (H4b) | P1, P4 | số nhóm × trọng số | Khác biệt ở nhóm xấu nhất không có ý nghĩa (Wilcoxon, Holm) |
| E6 | Label delay và label nhiễu (H4c) | P1, P2 | audit delay (× BenignPositive × thời điểm quyết định trên GUIDE) | Vi phạm > delta dù chỉ dùng label đã matured |
| E7 | Tính tổng quát trên dữ liệu alert | B1, B2, B3, P1, P2 | beta × budget | Kết luận của E1–E3 đổi chiều |

Thống kê: vi phạm được đếm trên một window chọn ngẫu nhiên từ trước cho mỗi
replicate stream (các quan sát độc lập) kèm khoảng Clopper-Pearson; các khoảng
tin cậy khác dùng cluster bootstrap theo stream; so sánh theo cặp dùng
Wilcoxon signed-rank kèm khoảng bootstrap cho trung vị của hiệu và hiệu chỉnh
Holm. Giao thức đầy đủ: [docs/experiments.md](docs/experiments.md).

## Tái lập

Mỗi replicate stream có seed riêng và common random numbers (audit lottery và
label delay) dùng chung cho mọi phương pháp, nên các so sánh là theo cặp. Hai
lần chạy cùng seed cho kết quả giống hệt nhau (có kiểm thử). Profile `full` của
mọi thực nghiệm tốn khoảng 20 giờ CPU và chạy song song theo stream
(`--jobs`). Có Docker image để dựng lại môi trường: xem
[docs/reproducibility.md](docs/reproducibility.md).

## Phạm vi và hạn chế

Bảo đảm áp dụng cho tổng thể đã sinh ra calibration window (A1: exchangeability
trong window). Khi có drift, threshold được áp cho một window sau đó, nơi bảo
đảm chỉ còn gần đúng; E4 đo mức độ sai lệch. Audit được mô phỏng bằng một
lottery có xác suất biết trước; khi triển khai thật, mọi lần rút thăm phải được
ghi log. Verdict của analyst được coi là ground truth. Đối thủ thích nghi phản
ứng theo threshold nằm ngoài phạm vi.

## Trích dẫn

Xem [CITATION.cff](CITATION.cff).

## Giấy phép

MIT, xem [LICENSE](LICENSE). Các bộ dữ liệu giữ giấy phép riêng của chúng.
