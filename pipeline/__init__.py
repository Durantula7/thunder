"""B 负责的数据工程与模型流水线（M1 / M2 汇总 / M3）。

本包只依赖 Python 标准库与 numpy / pandas / pyarrow / duckdb / polars / torch / scikit-learn。
入口脚本位于 ``scripts/``，对外交接产物写入 ``artifacts/<version>/``。
"""

__all__ = ["config"]
