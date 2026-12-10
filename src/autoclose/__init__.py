"""Auto-close alert trong Security Operations Center có kiểm soát rủi ro.

Package chọn auto-close threshold của một triage scorer sao cho false negative
rate (tỷ lệ incident thật bị đóng mà không có analyst xem) không vượt target
``beta`` với xác suất ít nhất ``1 - delta``, dù label chỉ quan sát được với các
incident được escalate và các incident bị đóng được audit ngẫu nhiên theo thiết
kế.

Các subpackage
--------------
calib        estimator, confidence bound, chọn threshold, ACI, Mondrian
sim          bộ mô phỏng closed loop (stream, policy, audit, label delay, capacity)
data         loader cho GUIDE, AIT-ADS, bộ alert, SOC lab và bộ sinh dữ liệu tổng hợp
features     feature có ràng buộc thời gian
scorers      scorer logistic, gradient boosting và rule-based kèm calibration
eval         chỉ số, kiểm định thống kê và hình
experiments  danh mục thực nghiệm (E1-E7) và lệnh chạy
"""

__version__ = "0.1.0"
