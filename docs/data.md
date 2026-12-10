# Dữ liệu

Mọi nguồn dữ liệu được đưa về một bảng chuẩn, mỗi dòng là một đơn vị quyết
định (một incident với GUIDE, một alert với dữ liệu cấp alert), để bộ mô phỏng
phát lại. Dữ liệu thô không bao giờ được commit; các script tải hoặc đọc dữ
liệu và dựng lại bảng.

## Bảng chuẩn

| Cột | Ý nghĩa |
|---|---|
| `t` | thời điểm quyết định, tính bằng giờ từ đầu dữ liệu |
| `org` | tenant (tổ chức; với AIT-ADS là kịch bản) |
| `phase` | `S1` lịch sử, `S2` warm-up, `S3` đánh giá |
| `y` | verdict, 1 = incident thật (calibrator không được thấy) |
| `s`, `m` | score và xác suất đã calibrate, do `autoclose.scorers.train` thêm vào |
| `s_degraded`, `m_degraded` | đầu ra của cùng mô hình khi các feature quan trọng nhất bị làm hỏng (drift của scorer) |
| `heldout` | tenant bị giữ lại khỏi huấn luyện (tenant mới, E5) |
| feature | các cột số không chứa label, dùng cho scorer |

Stream tổng hợp có thêm `pi1` (xác suất là incident thật) và `comp` (thành phần
của score), cho phép tính chính xác rủi ro của mọi threshold.

## GUIDE

GUIDE (Freitas và cộng sự, 2024; Kaggle dataset
`Microsoft/microsoft-security-incident-prediction`) có khoảng 13 triệu bằng
chứng, 1,6 triệu alert và 1 triệu incident từ khoảng 6.100 tổ chức, với label
triage do analyst của các tổ chức gán.

```bash
bash scripts/download_guide.sh          # cần Kaggle CLI và API token
bash scripts/prepare_guide.sh           # NROWS=200000 để thử trên các dòng đầu
VARIANTS=1 bash scripts/prepare_guide.sh   # thêm các bảng phân tích độ nhạy cho E6
```

`autoclose.data.guide` (`--train GUIDE_Train.csv --out ...`) dựng bảng
incident:

* **Đơn vị và label.** Mỗi dòng là một `(OrgId, IncidentId)`. `y = 1` với
  TruePositive; BenignPositive và FalsePositive cho 0 (`--bp-as-positive` tính
  BenignPositive là 1, dùng cho E6). Grade của incident là grade chiếm đa số
  trong các dòng bằng chứng của nó.
* **Thời điểm quyết định.** `t_dec` = thời điểm bằng chứng đầu tiên + Δ, mặc
  định Δ = 15 phút (`--delta-minutes`, 0 và 60 cho E6). Feature chỉ dùng bằng
  chứng có `Timestamp <= t_dec`.
* **Quy tắc chống leakage.** `IncidentGrade` là label; `ActionGrouped` và
  `ActionGranular` mô tả việc analyst làm sau triage. Không cột nào trong số
  này là feature. Các cột kiểu verdict (`LastVerdict`, `SuspicionLevel`) không
  được đọc, vì không có tài liệu nói chúng có từ lúc nào. Các mã định danh
  không bao giờ là feature.
* **Feature.** Các số đếm trong incident đến `t_dec` (bằng chứng, alert,
  detector, category, entity type), số đếm của các category, entity type,
  evidence role và kỹ thuật ATT&CK phổ biến nhất (bộ từ vựng chọn trên S1), giờ
  trong ngày, ngày trong tuần, khối lượng incident của tenant trong 24 giờ
  trước, và các rate lịch sử: tỷ lệ true-positive đã làm trơn của tenant và của
  các detector của incident, học từ label của S1 và tính theo kiểu out-of-fold
  (khối thời gian) cho chính các incident của S1.
* **Các giai đoạn.** S1 = 40% incident đầu theo thời gian, S2 = 10% kế tiếp,
  S3 = 50% cuối. Cách chia train/test có sẵn của GUIDE không dùng cho closed
  loop.
* **Tenant giữ lại.** 20% tổ chức (`--heldout-frac`) không bao giờ dùng để
  huấn luyện scorer; E5 phát lại chúng như tenant gia nhập ở S3, các thực
  nghiệm khác loại chúng ra.
* **Detector mới (E4).** `--holdout-detector-frac 0.2` bỏ khỏi S1 và S2 các
  incident có detector chính thuộc một tập ngẫu nhiên chiếm khoảng 20% số
  incident, để scorer và các rate lịch sử không bao giờ thấy các detector đó;
  chúng xuất hiện ở S3.
* **Metadata.** `<table>_meta.json` ghi lại các tùy chọn, kích thước, tỷ lệ
  label và danh sách feature.

### Scorer

`python -m autoclose.scorers.train --table ... --scorer {logistic,gbm,rule}`
fit trên S1 (không gồm tenant giữ lại): 80% đầu theo thời gian để huấn luyện mô
hình, 20% cuối để fit một ánh xạ isotonic (hoặc Platt) từ `s` sang `m`. Scorer
rule-based là rate true-positive lịch sử cao nhất trong các detector của
incident. Báo cáo (`*_report.json`) cho AUROC, AUPRC, Brier score và expected
calibration error trên S2, cùng AUROC của scorer suy giảm.
`s_degraded`/`m_degraded` có được bằng cách hoán vị ba feature có
permutation importance lớn nhất trên phần calibration của S1. AUROC cao bất
thường, hoặc hiệu năng sụt mạnh khi đổi từ chia ngẫu nhiên sang chia theo thời
gian, là dấu hiệu đầu tiên của leakage.

## Replicate stream và các thay đổi có kiểm soát

`autoclose.experiments.run` dựng mỗi replicate stream từ một bảng đã chấm điểm:

* **Tenant bootstrap.** Lấy mẫu lại các tổ chức có hoàn lại, mỗi tổ chức giữ
  nguyên dòng thời gian của mình; các bản sao có mã định danh riêng.
* **Đưa drift vào** (`data.drift`, E4): `{type: prevalence, at, factor}` lấy
  mẫu bớt incident lành tính sau điểm thay đổi để tỷ lệ incident thật nhân lên
  `factor` lần; `{type: scorer, at, q}` thay `s` và `m` bằng phiên bản suy
  giảm cho một tỷ lệ `q` incident sau điểm thay đổi (nhiễu đều nếu bảng không
  có cột suy giảm). `at` là tỷ lệ trong khoảng thời gian của S3.
* **Kéo dài** (`data.extend`, E6): nối thêm các bản bootstrap của S3 dịch theo
  thời gian, để label delay dài vẫn còn window để calibrate.

## Dữ liệu cấp alert (E7)

`python -m autoclose.data.prepare_alerts` dựng cùng dạng bảng với đơn vị là
alert; bộ từ vựng của rule id, rule group và nguồn được chọn trên S1, cộng thêm
mức của rule, số alert cùng rule trong một giờ trước đó và giờ trong ngày.

* **AIT-ADS** (AIT Alert Data Set, Zenodo record 8263181): alert Wazuh và
  Suricata từ tám kịch bản tấn công nhiều bước. Label lấy từ các khoảng thời
  gian tấn công: chuẩn bị một file CSV `scenario,start,end` (mỗi dòng là một
  bước tấn công) theo tài liệu của bộ dữ liệu. Mỗi kịch bản là một tenant;
  `--holdout-scenario <tên>` cho cách chia leave-one-scenario-out (các kịch bản
  khác là lịch sử, kịch bản được giữ lại chia theo thời gian thành warm-up và
  đánh giá).
* **Bộ alert công khai** dạng JSON lines: `alert-set --alerts ... --field
  time=<path> --field label=<path> --field rule_id=<path>` ánh xạ đường dẫn có
  dấu chấm sang cột.
* **SOC lab**: alert (mặc định định dạng Wazuh) được gán label bằng cách ghép
  với nhật ký thực thi tấn công (thời gian, máy, kỹ thuật) theo máy và một
  khoảng thời gian quanh mỗi kỹ thuật được thực thi (từ 1 phút trước đến 30
  phút sau).

Dữ liệu alert chỉ kéo dài vài ngày thay vì vài tuần: dùng window ngắn hơn
(`--set settings.window_hours=6`) và budget lớn hơn như trong `e7.yaml`.

## Stream tổng hợp

`autoclose.data.synthetic` sinh các stream có rủi ro biết chính xác: thời điểm
đến theo quá trình Poisson có chu kỳ ngày, tenant có khối lượng theo phân phối
Zipf và tỷ lệ dương riêng, score lấy từ phân phối Beta theo label (các preset
`good`, `medium`, `poor`), và `m` bằng posterior Bayes của mô hình trước drift.
Các loại drift: tỷ lệ dương tăng gấp đôi, detector mới (một phần incident thật
có score kém thông tin hơn) và scorer suy giảm (một phần score bị thay bằng
nhiễu), đột ngột hoặc tăng tuyến tính (`drift_ramp_hours`). Tenant chỉ xuất
hiện ở S3 (`new_tenant_fraction`) có tỷ lệ dương bị dịch chuyển. FNR và FOR
chính xác của mọi bộ threshold theo từng incident được tính từ hàm phân phối
Beta (`SyntheticRiskModel`).
