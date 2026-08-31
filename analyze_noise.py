#!/usr/bin/env python3
"""
IBM Quantum noise_profile.csv 分析工具

用法:
    pip install pandas numpy
    python3 analyze_noise.py noise_profile.csv

輸出:
    1. 每個 job 的寬表 (qubit x metric, edge x metric)
    2. 誤差預算 (error budget) 拆解
    3. 離群資源清單 (依 z-score 與絕對貢獻度)
    4. 資料完整性警告 (NaN / not_available 欄位)
"""

import sys
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

QUBIT_METRICS = ["T1", "T2", "sx_error", "sx_duration",
                 "readout_error", "measurement_duration"]
EDGE_METRICS = ["cz_error", "cz_duration", "cz_count"]


def load(path: str) -> pd.DataFrame:
    # utf-8-sig: IBM 匯出的檔帶 BOM,不指定會讓第一個欄名變成 '\ufeffjob_label'
    return pd.read_csv(path, encoding="utf-8-sig")


def to_wide(df: pd.DataFrame, job: str):
    """把 long format 攤平成 qubit 表與 edge 表。"""
    g = df[df.job_label == job]
    q = (g[g.resource_type == "qubit"]
         .pivot_table(index="resource", columns="metric", values="value", aggfunc="first")
         .reindex(columns=QUBIT_METRICS))
    e = (g[g.resource_type == "directed_cz_edge"]
         .pivot_table(index="resource", columns="metric", values="value", aggfunc="first")
         .reindex(columns=EDGE_METRICS))
    return q, e


def error_budget(q: pd.DataFrame, e: pd.DataFrame) -> dict:
    """一階誤差預算。假設各誤差源獨立、且以 average gate error 近似。"""
    cz = float((e.cz_error * e.cz_count).sum())
    ro = float(q.readout_error.sum())          # 假設所有列出的 qubit 都被測量
    serial_ns = float((e.cz_duration * e.cz_count).sum())
    # 純 T2 dephasing 的粗估:以 CZ 串接總時長當作 idle 時間上界
    t_us = serial_ns / 1000.0
    deph = float(np.sum(1.0 - np.exp(-t_us / q.T2)))
    survival = float(np.exp(-cz) * np.prod(1.0 - q.readout_error))
    return {"CZ": cz, "readout": ro, "dephasing(upper)": deph,
            "serial_cz_time_ns": serial_ns, "naive_survival": survival}


def outliers(s: pd.Series, k: float = 2.0, high_is_bad: bool = True) -> pd.Series:
    """以 median / MAD 找離群值,比 mean/std 對長尾更穩健。"""
    med = s.median()
    mad = (s - med).abs().median() or 1e-12
    z = 0.6745 * (s - med) / mad
    return s[z > k] if high_is_bad else s[z < -k]


def report(df: pd.DataFrame, job: str) -> None:
    backend = df[df.job_label == job].backend.iloc[0]
    q, e = to_wide(df, job)
    print("=" * 78)
    print(f"{job}  |  backend={backend}  |  {len(q)} qubits, {len(e)} directed CZ edges")
    print("=" * 78)

    print("\n[1] qubit 指標分佈")
    print(q.describe().loc[["min", "25%", "50%", "75%", "max"]].round(4).to_string())

    print("\n[2] CZ edge 指標分佈")
    print(e.describe().loc[["min", "50%", "max"]].round(5).to_string())

    print("\n[3] 誤差預算 (一階,獨立假設)")
    for k, v in error_budget(q, e).items():
        print(f"    {k:<20} {v:.5f}")

    print("\n[4] 貢獻度排序 —— sum(cz_error x cz_count) 前 5 名")
    print((e.cz_error * e.cz_count).sort_values(ascending=False).head(5).round(5).to_string())

    print("\n[5] 離群資源 (median/MAD, |z|>2)")
    for col, bad_high in [("readout_error", True), ("sx_error", True),
                          ("cz_error", True), ("T1", False), ("T2", False)]:
        src = q if col in q.columns else e
        if col not in src.columns:
            continue
        o = outliers(src[col].dropna(), high_is_bad=bad_high)
        if len(o):
            tag = "偏高" if bad_high else "偏低"
            print(f"    {col} {tag}: " + ", ".join(f"{i}={v:.5g}" for i, v in o.items()))

    print("\n[6] 相干時間 vs 單次量測時長 (mid-circuit measurement 可行性)")
    md = q.measurement_duration.dropna().iloc[0]
    ratio = (q.T2 / md).sort_values()
    print(f"    measurement_duration = {md} us;  T2/meas 最小 3 名:")
    print("    " + ", ".join(f"{i}={v:.1f}x" for i, v in ratio.head(3).items()))

    print("\n[7] 資料完整性")
    na = df[(df.job_label == job) & (df.value.isna())][["metric", "unit", "interpretation"]]
    if len(na):
        print(na.to_string(index=False))
    print()


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "noise_profile.csv"
    df = load(path)
    print(f"載入 {path}: {df.shape[0]} 列 x {df.shape[1]} 欄, "
          f"{df.job_label.nunique()} 個 job\n")
    for job in df.job_label.unique():
        report(df, job)


if __name__ == "__main__":
    main()
