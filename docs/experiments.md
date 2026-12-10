# Thực nghiệm

Bảy thực nghiệm kiểm tra các giả thuyết của luận văn; thêm một bộ chạy
ablation thay đổi từng yếu tố một. Mỗi thực nghiệm là một file YAML trong
`configs/experiments/`, liệt kê các phương pháp, grid yếu tố của từng profile,
các tiêu chí đăng ký trước và các so sánh theo cặp. Mọi thứ chạy từ script và
file cấu hình, không chạy từ notebook.

## Giao thức chung

* **Replicate stream.** Stream tổng hợp được sinh với seed riêng
  (`seed + stream`). Bảng dữ liệu thật được lấy mẫu lại theo tenant
  (bootstrap tổ chức, mỗi tổ chức giữ nguyên dòng thời gian của mình). Mọi
  phương pháp thấy cùng các stream và cùng common random numbers cho audit
  lottery và label delay, nên các phương pháp được so sánh theo cặp.
* **Các giai đoạn.** Lịch sử S1 (40% đầu theo thời gian) dùng để huấn luyện
  scorer và cố định threshold lịch sử B0; warm-up S2 (10% kế tiếp) chạy B0 với
  audit đồng đều ở $q_0 = 5\%$; đánh giá S3 (50% cuối) là closed loop, chia
  thành các window 24 giờ theo mặc định.
* **Giá trị mặc định** (`configs/default.yaml`): $\beta = 0.05$,
  $\delta = 0.10$, bộ nhớ calibration $K = 3$ window, audit budget $b = 2\%$
  số incident bị auto-close, $\pi_{\min} = b/2$, độ trễ khi escalate có phân
  phối log-normal trung vị 2 giờ, độ trễ audit trung vị 8 giờ ($\sigma = 0.5$),
  maturity $L_{\max}$ = phân vị 99% của độ trễ chậm hơn (khoảng 26 giờ), grid
  200 điểm.
* **Profile.** `quick`: 10 stream dài 10 ngày, 300 incident mỗi giờ, grid rút
  gọn, chỉ để kiểm tra chạy được; `full`: grid yếu tố đầy đủ, 200 stream;
  `main`: chỉ cấu hình chính, 500 stream.

## Chỉ số (theo window, `sim/runner.py`)

| Cột | Ý nghĩa |
|---|---|
| `viol_in` | FNR của threshold đã chọn trên tổng thể calibration vượt $\beta$ (sự kiện M2 chặn); chính xác trên dữ liệu tổng hợp, tính trên mọi label ẩn với dữ liệu khác |
| `viol_dep` | như trên nhưng trên window kế tiếp, nơi threshold được áp dụng (tác động của drift) |
| `viol_for_in` | vi phạm FOR với các phương pháp chứng nhận FOR (B3, P1-FOR) |
| `automation`, `rel_automation` | tỷ lệ bị auto-close, và tỷ số so với oracle của window |
| `audit_rate` | tỷ lệ incident bị auto-close được audit |
| `missed_per_1000` | incident thật bị auto-close và không được audit, trên 1.000 incident |
| `load_per_day` | số escalate cộng số audit mỗi ngày |
| `worst_group_viol_in` | vi phạm trong window ở nhóm tenant xấu nhất (nhóm đánh giá dùng chung) |
| `fnr_hajek_in` | ước lượng theo thiết kế của FNR của threshold đã chọn (để báo cáo) |
| `after_drift`, `backlog` | window sau điểm thay đổi; backlog của analyst khi có đặt capacity |

## Thống kê (`eval/stats.py`, `eval/metrics.py`, `eval/report.py`)

* **Tính hợp lệ.** Các window trong cùng một stream phụ thuộc nhau, nên vi
  phạm được đếm trên một window mỗi stream, chọn ngẫu nhiên từ chỉ số stream và
  seed trước khi xem kết quả. Kiểm định nhị thức một phía cho "tần suất
  $\le \delta$" dùng để chỉ ra vi phạm của baseline (H1). Với các phương pháp
  có bảo đảm, cận dưới Clopper-Pearson ở độ tin cậy 95%, đồng thời cho mọi cấu
  hình của thực nghiệm (Bonferroni), được so với $\delta$ (H2a, H4c). Tần suất
  trên mọi window có khoảng tin cậy cluster bootstrap theo stream.
* **Hiệu quả.** Hiệu theo cặp giữa hai phương pháp trên cùng stream; kiểm
  định Wilcoxon signed-rank, khoảng bootstrap 95% cho trung vị của hiệu, hiệu
  chỉnh Holm trong mỗi thực nghiệm.
* **Tiết kiệm audit (H3).** Với mỗi stream, mức automation P1 đạt được ở mỗi
  budget được đối chiếu trên đường automation theo budget của P2 (làm cho không
  giảm rồi nội suy); mức tiết kiệm là $1 - b_{P2}/b_{P1}$. Trung vị trên các
  stream và budget có khoảng tin cậy cluster bootstrap.
* **Phục hồi sau drift.** Số window từ điểm thay đổi đến khi tần suất
  deployment violation trở lại dưới $\delta$ sau khi đã vượt.

`python -m autoclose.eval.report` ghi `report.md` cạnh mỗi kết quả, gồm bảng
tính hợp lệ và automation, các so sánh theo cặp, bảng phục hồi và kết luận cho
từng tiêu chí ("ủng hộ", "bác bỏ", "chưa đánh giá được"). Kết luận từ profile
`quick` chỉ để kiểm tra chạy được, không phải bằng chứng.

## Đăng ký trước

Giả thuyết, quy tắc bác bỏ, cấu hình chính và các chỉ số chính được cố định
trước khi chạy chính thức. Các ngưỡng 50% oracle (H2b), tiết kiệm 30% (H3) và
$2\delta$ (H4a) là giá trị khởi điểm, chốt lại sau khi kiểm toán dữ liệu và
trước khi chạy profile `full`. Mọi cấu hình đã chạy đều được báo cáo; cấu hình
thất bại đưa vào phụ lục.

## Các thực nghiệm

### E1: recalibration ngây thơ (H1)

Recalibration từ label quan sát được mà không đánh trọng số làm mất các
incident thật bị auto-close, nên B1 và B2 được kỳ vọng vi phạm rõ rệt, càng
nặng khi có ít audit. Phương pháp B0, B1, B2, P1 và oracle; yếu tố
$\beta \in \{0.01, 0.02, 0.05, 0.10\}$, audit rate $\in \{0, 0.5\%, 1\%, 2\%\}$,
window $\in \{6, 12, 24\}$ giờ. Bác bỏ nếu kiểm định nhị thức không cho thấy
vi phạm của cả B1 và B2 ở đa số cấu hình. P1 với budget 0 minh họa M3: không
chứng nhận được gì.

### E2: tính hợp lệ và hiệu quả (H2a, H2b)

P1 phải hợp lệ ở mọi nơi; ở $\beta = 0.05$ và audit 2%, nó phải auto-close được
ít nhất một nửa so với oracle. Các bound: Hoeffding, empirical Bernstein,
betting. B3 (chỉ dùng mẫu audit, chứng nhận FOR) được so với P1-FOR trên chính
loại rủi ro mà B3 kiểm soát. H2a bị bác bỏ nếu cận dưới đồng thời vượt
$\delta$ ở bất kỳ cấu hình nào; H2b bị bác bỏ nếu trung vị tỷ số automation
dưới 50% (khi đó báo cáo như một kết quả âm về hiệu quả, kèm đường biên rủi
ro–khối lượng–budget).

### E3: audit chủ động (H3)

Audit Neyman (P2) và proxy doubly robust (P2-DR) so với audit đồng đều ở các
budget $\{0.5\%, 1\%, 2\%, 5\%\}$, với ba mức chất lượng scorer (dữ liệu tổng
hợp) hoặc ba scorer (logistic, gradient boosting, rule-based trên GUIDE). Grid
đầy đủ còn thay đổi $\pi_{\min}/b \in \{0.25, 0.5, 0.75\}$, chính là floor mà
design chủ động đánh đổi lấy phương sai (xem `docs/method.md`, mục 8). Bác bỏ
nếu mức tiết kiệm audit trung vị ở cùng automation dưới 30% hoặc khoảng tin
cậy chứa 0.

### E4: drift (H4a)

Ba kịch bản: tỷ lệ incident thật tăng gấp đôi, một detector mới có các
incident thật mang score kém thông tin hơn, và scorer bị suy giảm. Drift bắt
đầu ở 65% chiều dài stream và diễn ra từ từ (tăng dần trong 48 giờ) hoặc đột
ngột. P3 điều chỉnh target với bước $\gamma \in \{0.1, 0.5, 1\}$; bộ nhớ
calibration $K \in \{1, 3, 7\}$. Bác bỏ nếu tần suất deployment violation của
P3 vượt $2\delta$ ở đa số kịch bản. Trên GUIDE: drift về tỷ lệ và drift của
scorer được đưa vào bảng đã chấm điểm (scorer suy giảm là chính mô hình đã
đóng băng nhưng các feature quan trọng nhất bị làm hỏng); detector mới là một
bảng riêng được chuẩn bị với một số detector bị giữ lại khỏi huấn luyện.

### E5: tenant (H4b)

Calibration gộp (P1) so với chứng nhận theo nhóm (P4) với
$G \in \{2, 4, 8\}$ nhóm theo khối lượng cộng một nhóm tenant mới, có hoặc
không có density-ratio weights. Mọi phương pháp được đánh giá trên cùng các
nhóm. Bác bỏ nếu mức giảm vi phạm ở nhóm xấu nhất của P4 không có ý nghĩa
(Wilcoxon, Holm, 5%).

### E6: label delay và label nhiễu (H4c)

Trung vị audit delay 4, 8, 24 và 48 giờ trên stream tổng hợp dài bốn tuần
(stream GUIDE được kéo dài bằng các bản bootstrap của S3). Chỉ label đã matured
được dùng, nên tính hợp lệ phải được giữ và chỉ automation bị ảnh hưởng. Trên
GUIDE, định nghĩa label (BenignPositive tính là dương) và thời điểm quyết định
(0, 15, 60 phút) là các yếu tố ở bước chuẩn bị dữ liệu. Bác bỏ nếu P1 hoặc P2
vi phạm (cận dưới đồng thời lớn hơn $\delta$).

### E7: tính tổng quát trên dữ liệu cấp alert

Lặp lại E1–E3 ở cấu hình chính trên dữ liệu cấp alert: AIT-ADS
(leave-one-scenario-out), các bộ alert công khai và alert của SOC lab, cùng một
stream tổng hợp tỷ lệ dương thấp. Kết luận của E1–E3 phải giữ nguyên chiều. Mỗi
window có ít alert thật: budget là 5% và bộ nhớ là 7 window.

### Ablation

Thay đổi từng yếu tố một quanh cấu hình chính cho P1: estimator (HT, DR), kích
thước grid (50, 200, 1.000), độ dài window, bộ nhớ calibration, audit rate ở
warm-up, $\delta$ và chất lượng score. Scorer kém phải làm giảm automation,
không bao giờ làm mất tính hợp lệ.

## Lệnh chạy

```bash
make e3 PROFILE=full JOBS=16                 # một thực nghiệm
make full JOBS=16                            # mọi thực nghiệm, dữ liệu tổng hợp
make guide-runs PROFILE=full JOBS=16         # E1–E6 trên bảng GUIDE
python -m autoclose.experiments.run --exp e3 --table data/processed/guide_scored_rule.parquet
python -m autoclose.experiments.run --exp e1 --set settings.delta=0.05 --streams 50
make report
```

`--set key=value` ghi đè bất kỳ thiết lập nào (`settings.*`, `data.*`); các
yếu tố của grid dùng cùng khóa, với `@m1,m2` để giới hạn một yếu tố cho một số
phương pháp và `a+b` để thay đổi hai khóa cùng nhau.
