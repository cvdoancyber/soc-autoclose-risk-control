# Phương pháp

Trang này phát biểu bài toán, estimator, cách chứng nhận và những gì được hay
không được bảo đảm. Các tham chiếu mã trỏ tới `src/autoclose/`.

## 1. Bài toán

Incident đến theo thời gian. Incident $i$ có feature $X_i$ biết được tại thời
điểm quyết định, score $s_i = s(X_i) \in [0, 1]$ từ một scorer được đóng băng
sau khi huấn luyện, xác suất đã calibrate $m(X_i) \approx P(Y = 1 \mid X)$, và
verdict của analyst $Y_i \in \{0, 1\}$ ($1$ = incident thật).

Trong window $t$, threshold $\tau_t$ có hiệu lực. Incident có $s_i \le \tau_t$
bị auto-close, các incident còn lại được escalate ($D_i = 1$). Mỗi incident bị
auto-close được audit với xác suất $\pi_t(X_i)$ do SOC rút thăm. Audit design
$\pi_t$ chỉ phụ thuộc dữ liệu trước window $t$. Label quan sát được khi
incident được escalate hoặc được audit, sau một độ trễ $L_i$:

$$
O_i = D_i + (1 - D_i) A_i, \qquad A_i \sim \mathrm{Bernoulli}(\pi_t(X_i)), \qquad
p_i = P(O_i = 1 \mid X_i, \mathcal F_{t-1}) = D_i + (1 - D_i)\,\pi_t(X_i).
$$

Rủi ro của một threshold là false-negative rate, tỷ lệ incident thật bị
auto-close:

$$
R(\tau) = P\big(s(X) \le \tau \mid Y = 1\big).
$$

Mục tiêu: từ các label đã lộ ra đến lúc đó, chọn $\hat\tau_t$ càng lớn càng
tốt (càng tự động hóa nhiều) sao cho $P(R(\hat\tau_t) \le \beta) \ge 1 - \delta$.

## 2. Giả định

| | Giả định | Cách kiểm tra hoặc nới lỏng |
|---|---|---|
| A1 | Exchangeability trong calibration window: các cặp $(X_i, Y_i)$ là i.i.d. | So sánh hai nửa của window; nới lỏng bằng sliding window và adaptive target (P3) |
| A2 | Audit theo thiết kế: $A_i$ do SOC rút thăm, $\pi_t$ biết trước và chỉ phụ thuộc quá khứ | Đúng theo cách dựng bộ mô phỏng; khi triển khai thật phải ghi log mọi lần rút thăm |
| A3 | Positivity: $\pi_t(x) \ge \pi_{\min} > 0$ với mọi incident bị auto-close | Đặt trong design; $\pi_{\min}$ là tham số chi phí |
| A4 | Label đã matured không phụ thuộc $Y$: chỉ dùng incident quyết định trước thời điểm calibration ít nhất $L_{\max}$ | $L_{\max}$ = phân vị 99% của độ trễ; độ trễ bị cắt tại đó (E6) |
| A5 | Verdict của analyst là ground truth | Phân tích độ nhạy với BenignPositive tính là dương (E6) |
| A6 | Không có đối thủ thích nghi: phân phối incident không phản ứng theo $\tau_t$ | Ngoài phạm vi |

## 3. Ước lượng theo thiết kế (M1)

Vì audit lottery có xác suất biết trước, $E[O_i / p_i \mid X_i, Y_i] = 1$. Từ
đó có hai proxy cho $Y_i$ (`calib/estimators.py`):

$$
u_i^{\mathrm{HT}} = \frac{O_i Y_i}{p_i}, \qquad
u_i^{\mathrm{DR}} = m(X_i) + \frac{O_i}{p_i}\big(Y_i - m(X_i)\big).
$$

Cả hai thỏa $E[u_i \mid X_i, Y_i] = Y_i$ với mọi $m$ cố định trước window;
proxy doubly robust (DR) có phương sai nhỏ hơn khi $m$ chính xác. Không cần mô
hình hóa lý do thiếu label: việc thiếu label do chính lottery của SOC tạo ra.

**Ràng buộc tuyến tính.** Với $Z_i(\tau) = u_i\,(\mathbb 1\{s_i \le \tau\} - \beta)$,

$$
E[Z_i(\tau)] = P(Y = 1)\,\big(R(\tau) - \beta\big),
$$

nên $R(\tau) \le \beta$ đúng khi và chỉ khi $E[Z(\tau)] \le 0$, và $E[Z(\tau)]$
không giảm theo $\tau$. Incident chưa có label vẫn nằm trong mẫu với
$Z_i = 0$. False-omission rate $P(Y = 1 \mid s \le \tau)$ có cùng dạng với
$Z_i = \mathbb 1\{s_i \le \tau\}(u_i - \alpha)$ (P1-FOR dùng để so với B3).

## 4. Bound

Mỗi số hạng nằm trong một miền đã biết. Nếu incident $i$ đến khi design bảo
đảm $p_i \ge f_i$ thì $u_i^{\mathrm{HT}} \in [0, 1/f_i]$ và

$$
Z_i(\tau) \in \Big[-\tfrac{\beta}{f_i},\ \tfrac{1-\beta}{f_i}\Big], \qquad
W_i = f_i Z_i + \beta \in [0, 1], \qquad E[Z_i] \le 0 \iff E[W_i] \le \beta .
$$

Floor $f_i$ là thuộc tính của design, được cố định trước khi incident đến
(`sim/audit.py`, `AuditDesign.floor`): audit rate của design đồng đều,
$\pi_{\min}$ của design chủ động, và $1$ trong window có threshold không đóng
incident nào (mọi incident đều được escalate). Cho mỗi số hạng miền giá trị theo
window của nó giữ nguyên sức nặng của bằng chứng từ warm-up và từ các window có
label đầy đủ; một floor chung cho tất cả sẽ kéo toàn bộ bằng chứng xuống mức của
design yếu nhất. Với proxy DR và với FOR, miền giá trị suy ra theo cùng cách
(`term_range`, `to_unit_interval`); khi đó ảnh $c_i$ của $0$ có thể khác nhau
giữa các số hạng.

Có ba kiểm định một phía cho $H_0: E[W] \ge c$ (`calib/bounds.py`):

* **Hoeffding** (tham chiếu): bác bỏ nếu $\bar W + \sqrt{\log(1/\delta)/(2n)} < \bar c$.
  Hợp lệ với các số hạng độc lập bị chặn; rất rộng khi miền giá trị lớn.
* **Empirical Bernstein** (Maurer và Pontil): dùng phương sai mẫu, vốn nhỏ vì
  phần lớn $Z_i$ bằng $0$. Chứng minh của nó giả định các số hạng cùng phân
  phối; trong closed loop design thay đổi giữa các window, nên nó chỉ được báo
  cáo như một ablation.
* **Testing by betting** (lựa chọn chính; Waudby-Smith và Ramdas). Vốn
  $K_t = \prod_{i \le t} \big(1 + \lambda_i (c_i - W_i)\big)$ với $\lambda_i$
  predictable thuộc $[0, 0.75/(1 - c_i)]$ là một supermartingale không âm dưới
  $H_0$. Theo bất đẳng thức Ville, $P(\sup_t K_t \ge 1/\delta) \le \delta$, nên
  $\tau$ được kết luận an toàn ngay khi vốn chạm $1/\delta$. $\lambda_i$ là
  predictable plug-in của bài báo, tính từ trung bình và phương sai chạy của
  các số hạng trước đó. Tính hợp lệ không cần các số hạng cùng phân phối hay
  design cố định, chỉ cần miền giá trị và mức cược của mỗi số hạng được cố định
  trước khi thấy số hạng đó.

## 5. Chọn threshold (M2)

Grid $\tau_1 < \dots < \tau_K$ là các phân vị của score trong calibration set
(không dùng label). Bắt đầu từ ứng viên bảo thủ nhất, mỗi
$H_k: R(\tau_k) > \beta$ được kiểm định ở mức $\delta$, và dừng ở ứng viên đầu
tiên không bác bỏ được (`calib/select.py`). Vì rủi ro đơn điệu, kết luận sai
một $\tau$ không an toàn là an toàn đòi hỏi phải bác bỏ ứng viên không an toàn
đầu tiên, việc này xảy ra với xác suất không quá $\delta$; không cần hiệu chỉnh
theo kích thước grid (RCPS; Learn then Test). Nếu ngay $\tau_1$ cũng không
được chứng nhận, window kế tiếp không auto-close gì (`NO_AUTOCLOSE`).

## 6. Closed loop

`sim/runner.py` phát lại stream theo thời gian:

1. **Warm-up (S2):** threshold lịch sử B0, audit đồng đều với tỷ lệ $q_0$.
2. **Đánh giá (S3):** các window dài $W$ giờ. Trong mỗi window, threshold hiện
   tại được áp dụng, audit được rút thăm bằng common random numbers, label
   delay được sinh (log-normal, cắt tại $L_{\max}$) và mọi thứ được ghi log.
3. **Recalibration:** cuối window, calibration set gồm mọi incident của $K$
   window gần nhất đã được quyết định cách đây ít nhất $L_{\max}$. Label của
   incident chưa quan sát được hoặc chưa matured bị che; constructor của
   `CalibrationSet` từ chối mọi label ẩn còn nhìn thấy.
4. **Chỉ để đánh giá:** label ẩn cho biết rủi ro của threshold đã chọn trên
   tổng thể calibration (sự kiện mà M2 chặn) và trên window kế tiếp
   (deployment risk). Trên stream tổng hợp các rủi ro này là chính xác.

## 7. Audit design (M4)

* **Đồng đều** (P1): $\pi_t(x) = b$.
* **Chủ động** (P2): cực tiểu phương sai của ước lượng dưới ràng buộc budget,
  $\min \sum_i v(X_i)/\pi_i$ với $\mathrm{mean}(\pi) = b$ và
  $\pi_{\min} \le \pi_i \le 1$. Lời giải là một Neyman allocation
  $\pi(x) = \mathrm{clip}\big(c \sqrt{v(x)}, \pi_{\min}, 1\big)$, với $c$ tìm bằng
  chia đôi trên các incident dự kiến bị auto-close ở window kế tiếp,
  $v = m$ cho HT và $v = m(1 - m)$ cho DR. Audit dồn về gần threshold, nơi
  incident thật bị auto-close dễ xuất hiện nhất. Mặc định
  $\pi_{\min} = b/2$ (`pi_min_ratio`).

## 8. Cần bao nhiêu incident dương để chứng nhận được

Viết vốn betting cho FNR với proxy HT là
$\log K_n = \sum_i \log(1 - \lambda_i f_i Z_i)$. Incident lành tính và incident
chưa có label không đóng góp gì. Một incident thật được escalate nằm trên
$\tau$ có $Z_i = -\beta$ và cộng thêm nhiều nhất $\lambda_i f_i \beta$; mỗi
incident thật bị auto-close mà được audit đều làm mất vốn. Vì
$\lambda_i \le 0.75/(1 - \beta)$, kể cả khi không bỏ sót incident thật nào, vốn
cũng không thể chạm $1/\delta$ trừ khi

$$
\sum_{\text{incident thật có label nằm trên } \tau} f_i \;\ge\; \frac{(1 - \beta)\log(1/\delta)}{0.75\,\beta}
\;\approx\; 58 \quad (\beta = 0.05,\ \delta = 0.10).
$$

Mỗi incident thật có label được tính theo floor của window của nó: khoảng 58
incident là đủ nếu đến từ các window không đóng gì ($f = 1$), nhưng cần khoảng
2.900 incident nếu đến từ các window được audit với $f = 0.02$. Các hệ quả dùng
trong thực nghiệm:

* chứng nhận chỉ xuất hiện khi đã có đủ incident thật matured, nên bộ nhớ
  calibration dài hơn (K lớn hơn) hoặc budget lớn hơn giúp nhiều nhất với dữ
  liệu tỷ lệ dương thấp (E7) và với từng nhóm tenant, nơi bound được áp ở mức
  $\delta/G$ (E5);
* design chủ động hạ floor của các incident nó audit ít nhất xuống
  $\pi_{\min}$; nó chỉ tiết kiệm audit khi lợi ích giảm phương sai lớn hơn mất
  mát này, và đó chính là điều E3 đo (grid đầy đủ thay đổi $\pi_{\min}/b$);
* giữ warm-up và các window có label đầy đủ ở floor riêng của chúng (mục 4) là
  điều giúp có chứng nhận sớm.

## 9. Không định danh được nếu không có audit (M3)

Nếu $\pi \equiv 0$ trên vùng bị auto-close, hai phân phối chỉ khác nhau ở
$P(Y = 1 \mid X)$ khi $s(X) \le \tau_{\text{old}}$ sinh ra dữ liệu quan sát
giống hệt nhau, nhưng chỉ một trong hai có $R(\tau) \le \beta$. Khi đó không
thủ tục dựa trên dữ liệu nào bảo đảm được rủi ro (bài toán selective labels).
Vì vậy bộ mô phỏng từ chối chứng nhận khi audit budget bằng 0 (E1 chạy P1 với
budget 0 để minh họa), và `rcps_threshold` từ chối mọi calibration set chứa
incident bị auto-close có floor bằng 0.

## 10. Drift và tenant

**Sliding window và adaptive target (P3).** Sau mỗi window, target cho lần
calibration kế tiếp dịch chuyển theo
$\beta_{t+1} = \min\{\beta, \max\{\beta_{\min}, \beta_t + \gamma(\beta - \widehat{R}_t)\}\}$,
với $\widehat R_t$ là ước lượng theo thiết kế (Hájek) của FNR của các threshold
đã triển khai trên window matured gần nhất (`calib/aci.py`). Target chỉ được
thắt chặt, nên bảo đảm trong window ở mức $\beta$ được giữ nguyên; còn
deployment risk có ở gần $\beta$ khi có drift hay không là câu hỏi thực nghiệm
(H4a). Bảo đảm dài hạn cho vòng phản hồi này còn để ngỏ.

**Nhóm tenant (P4, M5).** Tenant được chia thành $G$ nhóm theo khối lượng
incident trong lịch sử, cộng một nhóm cho các tenant chưa từng thấy. Mỗi nhóm
được chứng nhận trên dữ liệu của riêng nó ở mức $\delta/G$, cho bảo đảm đồng
thời nhờ union bound. Nhóm có ít hơn $n_{\min}$ incident thật có label dùng
$\min(\tau_g, \tau_{\text{pooled}})$, vẫn giữ chứng nhận của nhóm vì rủi ro
đơn điệu. Tenant chưa từng thấy nhận threshold bảo thủ nhất
(`calib/mondrian.py`).

**Tenant mới với density-ratio weights.** Có thể đánh trọng số dữ liệu gộp về
phía từng nhóm bằng trọng số từ một domain classifier logistic, cắt tại
$w_{\max}$; miền giá trị của các số hạng tăng theo $w_{\max}$. Khi đó bảo đảm
chỉ đúng trong chừng mực trọng số chính xác (lập luận kiểu weighted conformal).

## 11. Các mệnh đề

| | Phát biểu (không hình thức) | Giả định | Hướng chứng minh |
|---|---|---|---|
| M1 | Với $p_i \ge \pi_{\min}$ biết trước, $E[Z_i(\tau)] = P(Y=1)(R(\tau) - \beta)$ với mọi $\tau$; tương tự cho proxy DR với mọi $m$ cố định | A1–A3 | Kỳ vọng lặp với $E[O_i/p_i \mid X_i, Y_i] = 1$ (Horvitz-Thompson) |
| M2 | Với grid cố định và kiểm định mức $\delta$ cho mỗi ứng viên, $P(R(\hat\tau) > \beta) \le \delta$ | A1–A4 | Mỗi kiểm định hợp lệ nhờ M1 và bất đẳng thức Ville; rủi ro đơn điệu và fixed-sequence testing |
| M3 | Không audit trên vùng bị auto-close thì không thủ tục nào bảo đảm được $R(\tau) \le \beta$ | Selective labels | Hai phân phối giống nhau trên dữ liệu quan sát được, khác nhau về rủi ro |
| M4 | (a) Neyman allocation cực tiểu phương sai dưới budget; (b) cỡ mẫu cần để chứng nhận biên $\varepsilon = \beta - R(\tau)$ tăng như $\mathrm{Var}(W)/\varepsilon^2$ | A1–A3 | (a) Nhân tử Lagrange; (b) phương sai của $Z$ theo $\pi$ và độ rộng của bound empirical Bernstein |
| M5 | Áp M2 trong mỗi nhóm trong $G$ nhóm ở mức $\delta/G$ cho bảo đảm đồng thời mọi nhóm | A1–A4 theo nhóm | Union bound |

Các kiểm thử trong `tests/` kiểm tra M1 bằng Monte Carlo, M2 trên stream tổng
hợp có rủi ro chính xác (`-m slow`), và việc calibrator không bao giờ thấy label
ẩn.

## Tài liệu tham khảo

* S. Bates, A. N. Angelopoulos, L. Lei, J. Malik, M. I. Jordan. Distribution-free, risk-controlling prediction sets. *Journal of the ACM* 68(6), 2021.
* A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei. Learn then test: calibrating predictive algorithms to achieve risk control. *Annals of Applied Statistics*, 2025 (arXiv:2110.01052).
* I. Waudby-Smith, A. Ramdas. Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society, Series B* 86(1), 2024.
* A. Maurer, M. Pontil. Empirical Bernstein bounds and sample variance penalization. *COLT*, 2009.
* D. G. Horvitz, D. J. Thompson. A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association* 47, 1952.
* J. Neyman. On the two different aspects of the representative method. *Journal of the Royal Statistical Society* 97(4), 1934.
* H. Lakkaraju, J. Kleinberg, J. Leskovec, J. Ludwig, S. Mullainathan. The selective labels problem. *KDD*, 2017.
* I. Gibbs, E. J. Candès. Adaptive conformal inference under distribution shift. *NeurIPS*, 2021.
* R. J. Tibshirani, R. Foygel Barber, E. J. Candès, A. Ramdas. Conformal prediction under covariate shift. *NeurIPS*, 2019.
* A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan, T. Zrnic. Prediction-powered inference. *Science* 382, 2023.
* T. Zrnic, E. J. Candès. Active statistical inference. *ICML*, 2024.
* S. Freitas, J. Kalajdjieski, A. Gharib, R. McCann. AI-driven guided response for security operation centers with Microsoft Copilot for Security (GUIDE). arXiv:2407.09017, 2024.
