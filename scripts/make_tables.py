"""Write report.md (tables and hypothesis tests) for every result in results/.

Usage: python scripts/make_tables.py [--results results] [--config-dir configs]
"""

import sys

from autoclose.eval.report import main

if __name__ == "__main__":
    main(sys.argv[1:])
