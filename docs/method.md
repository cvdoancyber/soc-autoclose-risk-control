# Method

This page states the problem, the estimator, the certificate and what is and
is not guaranteed. Code references point to `src/autoclose/`.

## 1. Setting

Incidents arrive over time. Incident $i$ has features $X_i$ known at its
decision time, a score $s_i = s(X_i) \in [0, 1]$ from a scorer frozen after
training, a calibrated probability $m(X_i) \approx P(Y = 1 \mid X)$, and an
analyst verdict $Y_i \in \{0, 1\}$ ($1$ = true incident).

In window $t$ a threshold $\tau_t$ is in force. Incidents with $s_i \le \tau_t$
are auto-closed, the others are escalated ($D_i = 1$). Each auto-closed
incident is audited with probability $\pi_t(X_i)$, drawn by the SOC. The
design $\pi_t$ depends only on data from before window $t$. A label is observed
when the incident is escalated or audited, after a delay $L_i$:

$$
O_i = D_i + (1 - D_i) A_i, \qquad A_i \sim \mathrm{Bernoulli}(\pi_t(X_i)), \qquad
p_i = P(O_i = 1 \mid X_i, \mathcal F_{t-1}) = D_i + (1 - D_i)\,\pi_t(X_i).
$$

The risk of a threshold is the false-negative rate, the share of true
incidents that are auto-closed:

$$
R(\tau) = P\big(s(X) \le \tau \mid Y = 1\big).
$$

Goal: from the labels revealed so far, choose $\hat\tau_t$ as large as
possible (more automation) such that $P(R(\hat\tau_t) \le \beta) \ge 1 - \delta$.

## 2. Assumptions

| | Assumption | How it is checked or relaxed |
|---|---|---|
| A1 | Exchangeability within the calibration window: the pairs $(X_i, Y_i)$ are i.i.d. | compare halves of a window; relaxed by sliding windows and the adaptive target (P3) |
| A2 | Audits by design: $A_i$ drawn by the SOC with $\pi_t$ known in advance, depending only on the past | true by construction in the simulator; in production every draw must be logged |
| A3 | Positivity: $\pi_t(x) \ge \pi_{\min} > 0$ for every auto-closed incident | set in the design; $\pi_{\min}$ is a cost parameter |
| A4 | Matured labels do not depend on $Y$: only incidents decided at least $L_{\max}$ before calibration are used | $L_{\max}$ = 99th percentile of the delay; delays are truncated there (E6) |
| A5 | Analyst verdicts are the ground truth | sensitivity with BenignPositive labelled positive (E6) |
| A6 | No adaptive adversary: the incident distribution does not react to $\tau_t$ | out of scope |

## 3. Design-based estimate (M1)

Because the audit lottery has known probabilities, $E[O_i / p_i \mid X_i, Y_i] = 1$.
Two proxies for $Y_i$ follow (`calib/estimators.py`):

$$
u_i^{\mathrm{HT}} = \frac{O_i Y_i}{p_i}, \qquad
u_i^{\mathrm{DR}} = m(X_i) + \frac{O_i}{p_i}\big(Y_i - m(X_i)\big).
$$

Both satisfy $E[u_i \mid X_i, Y_i] = Y_i$ for any $m$ fixed before the window;
the doubly robust (DR) proxy has smaller variance when $m$ is accurate. No
model of why labels are missing is needed: the missingness is created by the
SOC's own lottery.

**Linear constraint.** With $Z_i(\tau) = u_i\,(\mathbb 1\{s_i \le \tau\} - \beta)$,

$$
E[Z_i(\tau)] = P(Y = 1)\,\big(R(\tau) - \beta\big),
$$

so $R(\tau) \le \beta$ exactly when $E[Z(\tau)] \le 0$, and $E[Z(\tau)]$ is
nondecreasing in $\tau$. Unlabeled incidents stay in the sample with
$Z_i = 0$. The false-omission rate $P(Y = 1 \mid s \le \tau)$ has the same form
with $Z_i = \mathbb 1\{s_i \le \tau\}(u_i - \alpha)$ (used by P1-FOR to compare
with B3).

## 4. Bounds

Each term lies in a known range. If incident $i$ arrived while the design
guaranteed $p_i \ge f_i$, then $u_i^{\mathrm{HT}} \in [0, 1/f_i]$ and

$$
Z_i(\tau) \in \Big[-\tfrac{\beta}{f_i},\ \tfrac{1-\beta}{f_i}\Big], \qquad
W_i = f_i Z_i + \beta \in [0, 1], \qquad E[Z_i] \le 0 \iff E[W_i] \le \beta .
$$

The floor $f_i$ is a property of the design fixed before the incident arrived
(`sim/audit.py`, `AuditDesign.floor`): the audit rate of a uniform design,
$\pi_{\min}$ of an active design, and $1$ in a window whose threshold closed
nothing (every incident escalated). Giving each term the range of its own
window keeps full-strength evidence from the warm-up and from fully observed
windows; a single global floor would shrink all of it to the weakest design.
For the DR proxy and for the FOR the ranges follow in the same way
(`term_range`, `to_unit_interval`); the image $c_i$ of $0$ may then differ
between terms.

Three one-sided tests of $H_0: E[W] \ge c$ are implemented (`calib/bounds.py`):

* **Hoeffding** (reference): reject if $\bar W + \sqrt{\log(1/\delta)/(2n)} < \bar c$.
  Valid for independent bounded terms; very wide when ranges are large.
* **Empirical Bernstein** (Maurer and Pontil): uses the sample variance, which
  is small because most $Z_i$ are $0$. Its proof assumes identically
  distributed terms; in the closed loop the design changes between windows,
  so it is reported as an ablation.
* **Testing by betting** (main choice; Waudby-Smith and Ramdas). The capital
  $K_t = \prod_{i \le t} \big(1 + \lambda_i (c_i - W_i)\big)$ with predictable
  $\lambda_i \in [0, 0.75/(1 - c_i)]$ is a nonnegative supermartingale under
  $H_0$. By Ville's inequality $P(\sup_t K_t \ge 1/\delta) \le \delta$, so
  $\tau$ is declared safe once the capital reaches $1/\delta$. $\lambda_i$ is
  the predictable plug-in of the paper, from running estimates of the mean and
  variance of earlier terms only. Validity needs neither identical
  distributions nor a fixed design, only that each term's range and bet are
  fixed before the term is seen.

## 5. Threshold selection (M2)

The grid $\tau_1 < \dots < \tau_K$ is a set of quantiles of the calibration
scores (labels are not used). Starting from the most conservative candidate,
each $H_k: R(\tau_k) > \beta$ is tested at level $\delta$, and the walk stops at
the first candidate that cannot be rejected (`calib/select.py`). Because the
risk is monotone, declaring an unsafe $\tau$ safe requires rejecting the first
unsafe candidate, which happens with probability at most $\delta$; no
correction for the grid size is needed (RCPS; Learn then Test). If even
$\tau_1$ is not certified, nothing is auto-closed in the next window
(`NO_AUTOCLOSE`).

## 6. Closed loop

`sim/runner.py` replays a stream in time order:

1. **Warm-up (S2):** historical threshold B0 with uniform audits at rate $q_0$.
2. **Evaluation (S3):** windows of $W$ hours. In each window the current
   threshold is applied, audits are drawn with common random numbers, label
   delays are drawn (log-normal, truncated at $L_{\max}$) and everything is
   logged.
3. **Recalibration:** at the end of the window the calibration set is every
   incident of the last $K$ windows decided at least $L_{\max}$ ago. Labels of
   unobserved or immature incidents are masked; the `CalibrationSet`
   constructor refuses any visible hidden label.
4. **Evaluation only:** hidden labels give the risk of the chosen threshold on
   the calibration population (the event M2 bounds) and on the next window
   (deployment risk). On synthetic streams these risks are exact.

## 7. Audit designs (M4)

* **Uniform** (P1): $\pi_t(x) = b$.
* **Active** (P2): minimise the variance of the estimate under the budget,
  $\min \sum_i v(X_i)/\pi_i$ subject to $\mathrm{mean}(\pi) = b$ and
  $\pi_{\min} \le \pi_i \le 1$. The solution is a Neyman allocation
  $\pi(x) = \mathrm{clip}\big(c \sqrt{v(x)}, \pi_{\min}, 1\big)$ with $c$ found by
  bisection on the incidents expected to be closed in the next window,
  $v = m$ for HT and $v = m(1 - m)$ for DR. Audits move towards the threshold,
  where auto-closed true incidents are most likely. By default
  $\pi_{\min} = b/2$ (`pi_min_ratio`).

## 8. How many positives a certificate needs

Write the betting capital for the FNR with HT proxies as
$\log K_n = \sum_i \log(1 - \lambda_i f_i Z_i)$. Benign and unlabeled incidents
contribute nothing. An escalated true incident above $\tau$ has $Z_i = -\beta$
and adds at most $\lambda_i f_i \beta$; every audited auto-closed true incident
costs capital. Since $\lambda_i \le 0.75/(1 - \beta)$, even with no missed
true incident at all the capital cannot reach $1/\delta$ unless

$$
\sum_{\text{labeled true incidents above } \tau} f_i \;\ge\; \frac{(1 - \beta)\log(1/\delta)}{0.75\,\beta}
\;\approx\; 58 \quad (\beta = 0.05,\ \delta = 0.10).
$$

Each labeled true incident counts with the floor of its window: about 58 are
enough from windows that closed nothing ($f = 1$), but about 2,900 are needed
from windows audited at $f = 0.02$. Consequences used in the experiments:

* certificates appear only once enough true incidents have matured, so a
  longer calibration memory (larger $K$) or a larger budget helps most on
  low-prevalence data (E7) and per tenant group, where the bound is applied at
  $\delta/G$ (E5);
* an active design lowers the floor of the incidents it audits least to
  $\pi_{\min}$; it saves audits only when the variance reduction outweighs this
  loss, which is what E3 measures (the full grid varies $\pi_{\min}/b$);
* keeping the warm-up and fully observed windows at their own floors (section
  4) is what makes early certificates possible.

## 9. Non-identifiability without audits (M3)

If $\pi \equiv 0$ on the closed region, two distributions that differ only in
$P(Y = 1 \mid X)$ for $s(X) \le \tau_{\text{old}}$ produce exactly the same
observed data, yet only one of them has $R(\tau) \le \beta$. No data-driven
procedure can then guarantee the risk (the selective-labels problem). The
simulator therefore refuses to certify when the audit budget is zero (E1 runs
P1 at budget 0 to show it), and `rcps_threshold` refuses any calibration set
that contains closed incidents with a zero floor.

## 10. Drift and tenants

**Sliding window and adaptive target (P3).** After each window the target for
the next calibration moves as
$\beta_{t+1} = \min\{\beta, \max\{\beta_{\min}, \beta_t + \gamma(\beta - \widehat{R}_t)\}\}$,
where $\widehat R_t$ is the design-based (Hájek) estimate of the FNR of the
deployed thresholds on the most recent matured window (`calib/aci.py`). The
target is only ever tightened, so the within-window guarantee at $\beta$ is
kept; whether the deployment risk stays near $\beta$ under drift is an
empirical question (H4a). Long-run guarantees for this feedback are left open.

**Tenant groups (P4, M5).** Tenants are split into $G$ groups by their volume
in history, plus one group for tenants never seen before. Each group is
certified on its own data at level $\delta/G$, which gives a simultaneous
guarantee by the union bound. Groups with fewer than $n_{\min}$ labeled true
incidents use $\min(\tau_g, \tau_{\text{pooled}})$, which keeps the group's
certificate because the risk is monotone. Unseen tenants get the most
conservative threshold (`calib/mondrian.py`).

**New tenants with density-ratio weights.** Optionally the pooled data are
reweighted towards each group with weights from a logistic domain classifier,
clipped at $w_{\max}$; the term ranges grow by $w_{\max}$. The guarantee then
holds only as far as the weights are correct (weighted conformal reasoning).

## 11. Propositions

| | Statement (informal) | Assumptions | Proof idea |
|---|---|---|---|
| M1 | With known $p_i \ge \pi_{\min}$, $E[Z_i(\tau)] = P(Y=1)(R(\tau) - \beta)$ for every $\tau$; the same for the DR proxy with any fixed $m$ | A1-A3 | iterated expectation with $E[O_i/p_i \mid X_i, Y_i] = 1$ (Horvitz-Thompson) |
| M2 | With a fixed grid and a level-$\delta$ test per candidate, $P(R(\hat\tau) > \beta) \le \delta$ | A1-A4 | each test is valid by M1 and Ville's inequality; monotone risk and fixed-sequence testing |
| M3 | Without audits on the closed region no procedure can guarantee $R(\tau) \le \beta$ | selective labels | two distributions identical on observed data, different risk |
| M4 | (a) the Neyman allocation minimises the variance under the budget; (b) the sample size needed to certify a margin $\varepsilon = \beta - R(\tau)$ grows like $\mathrm{Var}(W)/\varepsilon^2$ | A1-A3 | (a) Lagrange multipliers; (b) variance of $Z$ as a function of $\pi$ and the width of the empirical Bernstein bound |
| M5 | Applying M2 in each of $G$ groups at $\delta/G$ guarantees every group simultaneously | A1-A4 per group | union bound |

Tests in `tests/` check M1 by Monte Carlo, M2 on synthetic streams with exact
risk (`-m slow`), and that the calibrator never sees hidden labels.

## References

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
