# soc-autoclose-risk-control

Tự động đóng cảnh báo an ninh có chứng nhận rủi ro khi nhãn bị chọn lọc.

SOC thường tự động đóng các sự cố có điểm dưới một ngưỡng và chuyển phần còn
lại cho analyst. Chọn ngưỡng từ các verdict trong quá khứ khó hơn vẻ ngoài: sự
cố đã bị tự động đóng thì không bao giờ có verdict, nên chính những sự cố thật
bị ngưỡng bỏ sót lại không để lại dấu vết trong dữ liệu. Hiệu chỉnh lại ngưỡng
chỉ bằng các nhãn tình cờ quan sát được vì thế đánh giá thấp tỷ lệ bỏ sót, và
ngưỡng trôi dần lên theo thời gian.

Repo này hiện thực và đánh giá một cách chọn ngưỡng có bảo đảm với mẫu hữu
hạn, đúng cả khi thiếu nhãn:

> Trong mỗi cửa sổ hiệu chỉnh, ngưỡng được chọn `tau` thỏa
> `P( FNR(tau) <= beta ) >= 1 - delta`, với FNR là tỷ lệ sự cố thật bị tự
> động đóng.

Đây là mã nguồn của luận văn thạc sĩ về kiểm soát rủi ro hiệu chỉnh bằng kiểm
toán cho triage cảnh báo. Repo có đủ phương pháp, bộ mô phỏng vòng kín, đường
ống dữ liệu cho GUIDE và các bộ cảnh báo, bảy thực nghiệm E1-E7 có tiêu chí
đăng ký trước cùng phần thống kê, và bộ kiểm thử.

## Cách hoạt động

1. **Rút thăm kiểm toán.** Mỗi sự cố bị tự động đóng vẫn được gửi analyst với
   xác suất biết trước `pi(x) >= pi_min` (đồng đều, hoặc dồn về gần ngưỡng
   theo phân bổ Neyman). Sự cố được chuyển lên luôn có nhãn, nên mỗi sự cố `i`
   có nhãn với xác suất `p_i` đã biết.
2. **Ước lượng theo thiết kế.** Nhãn được nhân trọng số `1 / p_i`
   (Horvitz-Thompson) hoặc kết hợp với xác suất mô hình `m(x)` (doubly robust).
   Cả hai không chệch mà không cần mô hình hóa lý do thiếu nhãn.
3. **Ràng buộc tuyến tính.** `FNR(tau) <= beta` đúng khi và chỉ khi trung bình
   của `Z_i(tau) = u_i (1{s_i <= tau} - beta)` không dương, nên mỗi ngưỡng chỉ
   cần một cận trên cho trung bình của biến bị chặn.
4. **Kiểm định bằng betting.** Martingale betting (Waudby-Smith và Ramdas)
   kiểm định `E[Z(tau)] > 0`; cận Hoeffding và Empirical Bernstein được giữ để
   so sánh. Miền giá trị của từng số hạng lấy theo sàn kiểm toán của cửa sổ mà
   sự cố đó thuộc về.
5. **Kiểm định tuần tự cố định.** Đi từ ngưỡng bảo thủ nhất lên và dừng ở lần
   đầu không chứng nhận được (RCPS, Learn then Test); không cần chia `delta`
   cho lưới vì FNR tăng theo `tau`.
6. **Vòng kín.** Cuối mỗi cửa sổ, ngưỡng được hiệu chỉnh lại trên `K` cửa sổ
   gần nhất có nhãn đã chín (quyết định cách đây ít nhất `L_max` giờ, để độ trễ
   nhãn không gây chệch).

Mở rộng: ước lượng doubly robust, kiểm toán chủ động, mục tiêu thích nghi khi
trôi (ACI, chỉ thắt chặt), chứng nhận theo nhóm tenant (Mondrian) và trọng số
tỷ số mật độ cho tenant mới. Toán học ở [docs/method.md](docs/method.md); kế
hoạch nghiên cứu tóm tắt bằng tiếng Việt ở
[docs/vi/ke-hoach-nghien-cuu.md](docs/vi/ke-hoach-nghien-cuu.md).

## Phương pháp so sánh

| Mã | Phương pháp | Nhãn dùng | Bảo đảm |
|---|---|---|---|
| B0 | Ngưỡng cố định chọn trên lịch sử có nhãn đầy đủ | Chỉ lịch sử | Không |
| B1 | Hiệu chỉnh lại theo cửa sổ trên nhãn quan sát được, không trọng số | Chuyển lên + kiểm toán | Không (chệch) |
| B2 | Conformal hai ngưỡng trên nhãn quan sát được | Chuyển lên + kiểm toán | Chỉ khi nhãn đầy đủ, hoán đổi được |
| B3 | Chứng nhận FOR chỉ từ mẫu kiểm toán (tỷ lệ hằng, test martingale) | Chỉ kiểm toán | FOR |
| P1 | IPW + cận betting + kiểm định tuần tự, kiểm toán đồng đều | Tất cả, có trọng số | FNR trong cửa sổ (A1-A4) |
| P1-FOR | P1 với ràng buộc FOR, để so với B3 | Tất cả, có trọng số | FOR |
| P2 / P2-DR | P1 với kiểm toán chủ động / với ước lượng doubly robust | Tất cả, có trọng số | FNR |
| P3 | P1 với cửa sổ trượt và mục tiêu thích nghi | Tất cả, có trọng số | Kiểm chứng bằng thực nghiệm khi trôi |
| P4 | P1 theo nhóm tenant (Mondrian, `delta / G`), có thể thêm trọng số | Tất cả, có trọng số | Theo nhóm |
| Oracle | Ngưỡng lớn nhất có FNR <= beta trên nhãn ẩn của cửa sổ | Nhãn ẩn | Mốc so sánh tự động hóa |

## Cài đặt và chạy nhanh

```bash
git clone https://github.com/cvdoancyber/soc-autoclose-risk-control.git
cd soc-autoclose-risk-control
python -m pip install -e ".[dev]"
make test                                                    # kiểm thử nhanh
python -m autoclose.experiments.run --exp e1 --profile quick  # E1 trên dữ liệu tổng hợp
python -m autoclose.eval.report                               # sinh results/*/*/report.md
make quick                                                    # mọi thực nghiệm, cấu hình nhanh
```

Profile `quick` chỉ để kiểm tra chạy được (luồng nhỏ, 10 lần lặp). Kết quả
dùng cho luận văn lấy từ `--profile full` (lưới đầy đủ, 200 luồng) và
`--profile main` (cấu hình chính, 500 luồng).

## Dữ liệu thật

GUIDE không được phát hành lại trong repo. Khi đã cấu hình Kaggle CLI:

```bash
make guide                     # tải và dựng bảng incident, huấn luyện scorer
make guide-runs PROFILE=full   # E1-E6 trên bảng GUIDE
```

Quy tắc chống rò rỉ, cách chia S1/S2/S3, tenant giữ lại và dữ liệu cấp cảnh
báo (AIT-ADS, bộ cảnh báo công khai, SOC lab) ở [docs/data.md](docs/data.md).

## Thực nghiệm

| | Câu hỏi | Phương pháp | Tiêu chí bác bỏ (đăng ký trước) |
|---|---|---|---|
| E1 | Hiệu chỉnh ngây thơ có vi phạm không? (H1) | B0, B1, B2, P1 | Kiểm định nhị thức không cho thấy vi phạm của cả B1 và B2 ở đa số cấu hình |
| E2 | Tính hợp lệ và hiệu quả (H2a, H2b) | B3, P1, P1-FOR | Cận dưới Clopper-Pearson đồng thời > delta ở bất kỳ cấu hình nào; trung vị tự động hóa < 50% oracle ở beta = 0,05, kiểm toán 2% |
| E3 | Kiểm toán chủ động có tiết kiệm nhãn không? (H3) | P1, P2, P2-DR | Mức tiết kiệm trung vị ở cùng tự động hóa < 30%, hoặc khoảng tin cậy chứa 0 |
| E4 | Trôi theo thời gian (H4a) | P1, P3 | Vi phạm khi triển khai của P3 > 2 delta ở đa số kịch bản |
| E5 | Tenant khác nhau và tenant mới (H4b) | P1, P4 | Khác biệt ở nhóm xấu nhất không có ý nghĩa (Wilcoxon, Holm) |
| E6 | Độ trễ và nhiễu nhãn (H4c) | P1, P2 | Vi phạm > delta dù chỉ dùng nhãn đã chín |
| E7 | Tính tổng quát trên dữ liệu cảnh báo | B1, B2, B3, P1, P2 | Kết luận của E1-E3 đổi chiều |

Chi tiết giao thức, chỉ số và phân tích thống kê ở
[docs/experiments.md](docs/experiments.md); tái lập ở
[docs/reproducibility.md](docs/reproducibility.md).

## Giấy phép

MIT, xem [LICENSE](LICENSE). Các bộ dữ liệu giữ giấy phép riêng.
