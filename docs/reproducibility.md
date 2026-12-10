# Tái lập kết quả

## Môi trường

* Python 3.10 trở lên; Docker image dùng Python 3.11.
* Thư viện chạy: numpy, scipy, pandas, scikit-learn, PyYAML, matplotlib,
  joblib. Tùy chọn: LightGBM (scorer gradient boosting; nếu không có thì dùng
  histogram gradient boosting của scikit-learn) và pyarrow (Parquet; nếu không
  có thì dùng CSV nén gzip).
* Mọi thứ chạy trên CPU. Bộ mô phỏng nhẹ; bước nặng duy nhất là chuẩn bị GUIDE
  một lần (vài GB CSV), vừa với một máy trạm 32–64 GB RAM.

```bash
python -m pip install -e ".[all]"      # hoặc ".[dev]" nếu không cần LightGBM và pyarrow
```

Docker:

```bash
docker build -t soc-autoclose-risk-control .
docker run --rm -v "$PWD/results:/work/results" soc-autoclose-risk-control           # profile quick
docker run --rm -v "$PWD/results:/work/results" -v "$PWD/data:/work/data" \
    soc-autoclose-risk-control make guide-runs PROFILE=full JOBS=16
```

## Những gì được ghi lại

Mỗi thư mục kết quả có `config.json` chứa tên thực nghiệm, profile, số stream,
seed, mọi cấu hình đã resolve (thiết lập, tùy chọn dữ liệu, tùy chọn phương
pháp, giá trị các yếu tố), thời gian chạy, phiên bản các thư viện và git commit
(kèm cờ báo khi thư mục làm việc còn thay đổi chưa commit). `runs.parquet` giữ
một dòng cho mỗi (cấu hình, phương pháp, stream, window), nên mọi bảng và hình
đều dựng lại được từ đó bằng `make report`.

## Tính ngẫu nhiên

* Seed gốc là `run.seed` trong `configs/default.yaml` (2026), ghi đè được bằng
  `--seed`.
* Stream tổng hợp thứ `k` dùng seed `seed + k`; stream từ bảng dữ liệu dùng bộ
  sinh `default_rng([seed, k])` cho tenant bootstrap và việc đưa drift vào.
* Trong một stream, audit lottery và label delay lấy từ common random numbers
  (`u_audit`, `z_delay`) dùng chung cho mọi phương pháp và cấu hình, nên khác
  biệt giữa các phương pháp là theo cặp.
* Window dùng cho các phép đếm vi phạm độc lập được rút từ
  `default_rng([seed, stream])`, trước khi xem bất kỳ kết quả nào.
* Hai lần chạy cùng seed cho kết quả giống hệt nhau; đây là một kiểm thử
  (`tests/test_sim.py`).

## Các kiểm tra chạy cùng bộ kiểm thử

* Khi mọi label đều quan sát được ($p_i = 1$), ước lượng có trọng số trùng với
  ước lượng thông thường trên label đầy đủ.
* Monte Carlo: trung bình của $Z_i(\tau)$ qua nhiều lần audit lottery bằng
  $P(Y=1)(R(\tau) - \beta)$ với proxy HT và DR, kể cả khi mô hình sai.
* Trên stream tổng hợp có rủi ro biết trước, tần suất vi phạm của P1 ở dưới
  $\delta$ (`pytest -m slow`).
* Calibrator không bao giờ nhận label chưa quan sát được hoặc chưa matured
  (constructor của `CalibrationSet` từ chối, và có một kiểm thử theo dõi bộ mô
  phỏng).
* Cùng seed, cùng kết quả.

## Thời gian chạy

Đo trên một lõi: một lần chạy closed loop của P1 trên stream tổng hợp hai tuần
(khoảng 170.000 incident, grid 200 điểm) mất khoảng 0,6 giây, P4 khoảng 1,2
giây, các baseline không chứng nhận khoảng 0,15 giây. Profile `full` của mọi
thực nghiệm tốn khoảng 20 giờ CPU và chạy song song theo stream (`--jobs`),
nên mất vài giờ trên máy trạm 16 lõi. Profile `quick` của mọi thực nghiệm chỉ
mất vài phút.

## Dựng lại mọi bảng và hình

```bash
make full JOBS=16          # stream tổng hợp, grid đầy đủ, rồi sinh báo cáo
make main JOBS=16          # cấu hình chính với 500 stream
make guide                 # tải và chuẩn bị GUIDE (một lần)
make guide-runs PROFILE=full JOBS=16
make report                # results/README.md liệt kê mọi report.md
```

## Nguồn gốc dữ liệu

GUIDE và các bộ dữ liệu alert không được phát hành lại; `scripts/` tải hoặc đọc
chúng và dựng lại mọi bảng, và `<table>_meta.json` ghi lại cách mỗi bảng được
tạo. Dữ liệu thô, dữ liệu đã xử lý và kết quả đều được git bỏ qua.
