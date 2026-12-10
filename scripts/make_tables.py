"""Ghi report.md (bảng và kiểm định giả thuyết) cho mọi kết quả trong results/.

Cách dùng: python scripts/make_tables.py [--results results] [--config-dir configs]
"""

import sys

from autoclose.eval.report import main

if __name__ == "__main__":
    main(sys.argv[1:])
