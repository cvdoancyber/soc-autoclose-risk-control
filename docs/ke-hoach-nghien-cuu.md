# Kế hoạch nghiên cứu (tóm tắt)

Luận văn chọn threshold để auto-close incident sao cho tỷ lệ bỏ sót incident
thật (FNR) không vượt β với xác suất ít nhất 1 − δ, dù label chỉ đến từ các
incident được escalate cho analyst hoặc được audit. Cách làm gồm ba phần: audit
ngẫu nhiên với xác suất phụ thuộc score, ước lượng rủi ro bằng trọng số nghịch
đảo xác suất (IPW) kèm upper confidence bound, và recalibration threshold theo
window thời gian và theo nhóm tenant. Kế hoạch kéo dài 18 tháng trên GUIDE và
một nguồn dữ liệu thứ hai, với ba cổng quyết định ở tuần 4, tháng 3 và tháng 6.

## 1. Bài toán

* **Đơn vị quyết định:** một incident của GUIDE; với nguồn thứ hai là một
  alert. Feature chỉ dùng bằng chứng có trước thời điểm quyết định.
* **Label:** Y = 1 khi IncidentGrade là TruePositive; BenignPositive và
  FalsePositive cho Y = 0 (kịch bản phụ: BenignPositive tính là 1).
* **Quyết định:** threshold τ_t áp dụng trong window t; incident có s ≤ τ_t
  bị auto-close, còn lại được escalate cho analyst.
* **Audit:** incident bị auto-close được audit với xác suất π_t(x) ≥ π_min do
  SOC rút thăm, chỉ phụ thuộc dữ liệu trước window.
* **Mục tiêu:** threshold τ̂_t lớn nhất có P(R(τ̂_t) ≤ β) ≥ 1 − δ, với
  R(τ) = P(s ≤ τ | Y = 1).

Ràng buộc FNR được viết thành dấu của một trung bình: R(τ) ≤ β khi và chỉ khi
E[Z(τ)] ≤ 0, với Z_i(τ) = u_i (1{s_i ≤ τ} − β) và u_i là ước lượng IPW của
label. Cùng cách viết áp dụng cho false-omission rate (FOR).

## 2. Giả định

| | Nội dung | Cách kiểm tra hoặc nới lỏng |
|---|---|---|
| A1 | Exchangeability trong window | So sánh nửa đầu và nửa sau window; sliding window và ACI |
| A2 | Audit theo thiết kế, π_t biết trước | Đúng theo cách dựng bộ mô phỏng; khi triển khai thật cần ghi log mỗi lần rút thăm |
| A3 | Positivity: π_t(x) ≥ π_min | Đặt trong design |
| A4 | Label đã matured không phụ thuộc Y | Chỉ dùng incident quyết định trước thời điểm calibration ít nhất L_max (phân vị 99% của độ trễ); E6 |
| A5 | Verdict là ground truth | Phân tích độ nhạy với label BenignPositive (E6) |
| A6 | Không có đối thủ thích nghi | Ngoài phạm vi thạc sĩ |

## 3. Câu hỏi nghiên cứu và giả thuyết

| Mã | Câu hỏi | Giả thuyết | Thực nghiệm | Bác bỏ nếu |
|---|---|---|---|---|
| RQ1 / H1 | Recalibration chỉ bằng label quan sát được, không trọng số, có giữ được FNR ≤ β không? | Không; B1, B2 vi phạm vượt δ rõ rệt | E1 | Kiểm định nhị thức một phía không bác bỏ được "vi phạm ≤ δ" cho cả B1 và B2 ở đa số cấu hình |
| RQ2 / H2a | IPW, upper confidence bound và fixed-sequence testing có giữ vi phạm ≤ δ không? | Có, ở mọi cấu hình thỏa A1–A4 | E2 | Cận dưới Clopper-Pearson đồng thời 95% (Bonferroni) lớn hơn δ ở bất kỳ cấu hình nào |
| RQ2 / H2b | Giữ được bao nhiêu automation? | Ít nhất 50% oracle khi β = 0,05, audit 2% | E2 | Trung vị dưới 50% (báo cáo như kết quả âm về hiệu quả) |
| RQ3 / H3 | Audit chủ động có giảm audit budget không? | Cùng automation, cần ít hơn ít nhất 30% số lần audit | E3 | Mức giảm trung vị dưới 30% hoặc khoảng tin cậy bootstrap chứa 0 |
| RQ4 / H4a | Khi có drift, biến thể nào giữ được bảo đảm trên window áp dụng? | Sliding window + ACI giữ vi phạm ≤ 2δ, P1 thì vượt | E4 | Vi phạm của P3 > 2δ ở đa số kịch bản drift |
| RQ4 / H4b | Tenant khác nhau, tenant mới: có cần calibration theo nhóm? | Mondrian giảm vi phạm ở nhóm xấu nhất | E5 | Khác biệt không có ý nghĩa (Wilcoxon, Holm, 0,05) |
| RQ4 / H4c | Label delay và label nhiễu ảnh hưởng thế nào? | Chỉ dùng label đã matured giữ được tính hợp lệ; delay dài chỉ làm giảm automation | E6 | P1 vẫn vi phạm lớn hơn δ |

Các ngưỡng 50%, 30% và 2δ là giá trị khởi điểm, chốt lại sau khi kiểm toán dữ
liệu ở tháng 2–3. Kết quả âm ở H2b hoặc H3 vẫn công bố được dưới dạng đường
biên rủi ro–khối lượng–budget.

## 4. Phương pháp

* **Ước lượng không chệch theo thiết kế:** Horvitz-Thompson và doubly robust
  (`calib/estimators.py`).
* **Upper confidence bound một phía:** Hoeffding (tham chiếu), empirical
  Bernstein (dự phòng, ablation), betting (lựa chọn chính)
  (`calib/bounds.py`). Miền giá trị của từng số hạng lấy theo audit floor của
  window mà incident thuộc về, được biết trước khi incident đến.
* **Chọn threshold bằng fixed-sequence testing** trên grid các phân vị của s
  (`calib/select.py`).
* **Audit design:** đồng đều; chủ động theo Neyman allocation
  π(x) = clip(c·√v(x), π_min, 1) (`sim/audit.py`).
* **Dịch chuyển phân phối:** sliding window; ACI trên target, chỉ thắt chặt
  (`calib/aci.py`); Mondrian theo nhóm tenant ở mức δ/G (`calib/mondrian.py`);
  density-ratio weights cho tenant mới (`calib/weighting.py`).

## 5. Phần lý thuyết

| | Phát biểu | Giả định |
|---|---|---|
| M1 | Trung bình của Z_i(τ) bằng P(Y = 1)(R(τ) − β) với mọi τ; tương tự cho DR với mọi m cố định | A1–A3 |
| M2 | Với grid cố định và kiểm định mức δ cho từng τ: P(R(τ̂) > β) ≤ δ | A1–A4 |
| M3 | Không audit trên vùng bị auto-close thì không thủ tục nào bảo đảm được | Selective labels |
| M4 | (a) Neyman allocation cho phương sai nhỏ nhất dưới budget; (b) cỡ mẫu cần thiết tỷ lệ với Var(W)/ε² | A1–A3 |
| M5 | Áp M2 trong từng nhóm ở mức δ/G cho bảo đảm đồng thời | A1–A4 theo nhóm |

`docs/method.md` (mục 8) có thêm một điều kiện cần để chứng nhận được: mỗi
incident thật có label đóng góp theo audit floor của window của nó, và tổng đóng
góp phải vượt khoảng 58 khi β = 0,05, δ = 0,1. Điều kiện này giải thích vì sao
dữ liệu có tỷ lệ dương thấp và chứng nhận theo nhóm cần budget hoặc bộ nhớ
calibration lớn hơn.

## 6. Dữ liệu

* **GUIDE:** khoảng 13 triệu bằng chứng, 1,6 triệu alert, 1 triệu incident từ
  khoảng 6.100 tổ chức. Gộp bằng chứng thành incident với thời điểm quyết định
  = alert đầu + Δ (0, 15 phút, 1 giờ); loại IncidentGrade, ActionGrouped,
  ActionGranular và mọi thống kê dùng dữ liệu tương lai. Chia S1 40% / S2 10% /
  S3 50% theo thời gian; giữ lại 20% tổ chức cho E5.
* **Replicate stream:** bootstrap theo tổ chức, giữ nguyên dòng thời gian từng
  tổ chức.
* **Drift có kiểm soát (E4):** tỷ lệ incident thật tăng gấp đôi; detector mới
  (giấu một nhóm DetectorId ở S1, đưa vào S3); scorer suy giảm (làm hỏng các
  feature quan trọng nhất).
* **Nguồn thứ hai:** AIT-ADS (chia theo kịch bản), các bộ alert công khai, SOC
  lab (Wazuh hoặc Security Onion, Sysmon, Zeek, Suricata; tấn công theo lịch
  bằng Caldera và Atomic Red Team).

## 7. Bộ mô phỏng closed loop và tham số mặc định

Mỗi lần chạy: chọn stream và seed; warm-up trên S2 với audit đồng đều q_0; với
mỗi window của S3 thì ra quyết định, rút thăm audit, sinh label delay; cuối
window lấy label đã matured và recalibrate. Label ẩn chỉ đi vào mô-đun đánh
giá.

| Tham số | Mặc định | Dải khảo sát |
|---|---|---|
| β | 0,05 | 0,01; 0,02; 0,05; 0,10 |
| δ | 0,10 | 0,05; 0,10 |
| Độ dài window | 24 giờ | 6; 12; 24 giờ |
| K (số window calibration) | 3 | 1; 3; 7 |
| Audit budget b | 2% | 0,5%; 1%; 2%; 5% |
| π_min | b/2 | 0,25b; 0,5b; 0,75b |
| q_0 | 5% | 2%; 5%; 10% |
| Delay khi escalate | log-normal, trung vị 2 giờ, σ = 0,5 | |
| Delay khi audit | log-normal, trung vị 8 giờ, σ = 0,5 | trung vị 4–48 giờ |
| L_max | phân vị 99%, khoảng 26 giờ | theo delay |
| Grid threshold | 200 phân vị | 50; 200; 1.000 |
| Số stream | 200 | 500 cho cấu hình chính |

## 8. Thực nghiệm, chỉ số và thống kê

Bảy thực nghiệm E1–E7 (xem `docs/experiments.md`) chạy trên cùng các stream và
cùng common random numbers cho mọi phương pháp. Chỉ số chính: tần suất vi phạm
trong window (đại lượng M2 bảo đảm ≤ δ), tần suất deployment violation, tỷ lệ
auto-close so với oracle, tải của analyst, chi phí audit, incident thật bị bỏ
sót trên 1.000 incident, vi phạm ở nhóm tenant xấu nhất, thời gian phục hồi sau
drift.

Thống kê: mỗi stream đóng góp một window chọn ngẫu nhiên từ trước cho các kiểm
định nhị thức và khoảng Clopper-Pearson; cluster bootstrap theo stream cho các
khoảng tin cậy khác; Wilcoxon signed-rank cho so sánh theo cặp kèm khoảng
bootstrap cho trung vị của hiệu; hiệu chỉnh Holm trong mỗi họ giả thuyết.
`python -m autoclose.eval.report` tự tính kết luận cho từng tiêu chí đã đăng ký.

## 9. Lộ trình

* **Tuần 1–4:** dựng môi trường (repo này), đọc tài liệu nền, tải GUIDE, tìm
  kiếm có hệ thống để kiểm chứng tính mới. Cổng 1 cuối tuần 4.
* **Tuần 5–12:** kiểm toán dữ liệu GUIDE, chốt tham số mặc định, huấn luyện
  scorer, kiểm thử phủ trên dữ liệu tổng hợp, tái hiện baseline conformal, chạy
  thử E1, nộp đề cương có đăng ký trước giả thuyết. Cổng 2 cuối tháng 3.
* **Tháng 4–6:** E1 và E2 đầy đủ, chứng minh M2 và M4(a). Cổng 3 ở tháng 6.
* **Tháng 7–14:** E3–E7, M4(b), viết và nộp bài.
* **Tháng 15–18:** hoàn thiện luận văn.

## 10. Ánh xạ từ kế hoạch sang mã nguồn

| Kế hoạch | Mã nguồn |
|---|---|
| Estimator, bound, fixed-sequence testing | `src/autoclose/calib/` |
| Baseline B0–B3, oracle | `calib/methods.py`, `sim/methods.py` |
| Bộ mô phỏng closed loop | `src/autoclose/sim/runner.py` |
| Audit design | `src/autoclose/sim/audit.py` |
| Tiền xử lý GUIDE, chống leakage | `src/autoclose/data/guide.py`, `scripts/prepare_guide.sh` |
| Nguồn thứ hai | `data/aitads.py`, `data/alert_sets.py`, `data/lab.py`, `data/prepare_alerts.py` |
| Dữ liệu tổng hợp có rủi ro biết trước | `data/synthetic.py` |
| Thực nghiệm E1–E7, ablation | `configs/experiments/*.yaml`, `experiments/run.py` |
| Thống kê, bảng, tiêu chí | `src/autoclose/eval/` |
| Kiểm thử tính đúng của bộ mô phỏng | `tests/` |
