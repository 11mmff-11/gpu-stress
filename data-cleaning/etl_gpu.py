"""
GPU 加速数据清洗压测脚本
使用 cuDF (RAPIDS) 在多 GPU 上进行 ETL 操作
镜像: nvcr.io/nvidia/rapidsai/base:24.04-cuda12.2-py3.11
"""

import cudf
import cupy as cp
import dask_cudf
import numpy as np
import time
import os
import json
import signal
import sys
from datetime import datetime
from dask.distributed import Client
from dask_cuda import LocalCUDACluster

NUM_GPUS = int(os.environ.get("NUM_GPUS", "4"))
ROWS_PER_BATCH = int(os.environ.get("ROWS_PER_BATCH", "10000000"))  # 1000万行
LOG_INTERVAL = int(os.environ.get("LOG_INTERVAL", "10"))
LOG_FILE = os.environ.get("LOG_FILE", "/workspace/logs/etl.jsonl")

running = True


def signal_handler(sig, frame):
    global running
    print(f"\n[{datetime.now()}] Received signal {sig}, shutting down...")
    running = False


signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)


def generate_dirty_data(n_rows):
    """生成模拟脏数据"""
    np.random.seed(int(time.time()) % 2**32)

    data = {
        "user_id": np.random.randint(1, 1000000, size=n_rows),
        "timestamp": np.random.randint(
            int(datetime(2023, 1, 1).timestamp()),
            int(datetime(2024, 12, 31).timestamp()),
            size=n_rows,
        ),
        "amount": np.random.exponential(100, size=n_rows).astype(np.float32),
        "category": np.random.choice(
            ["food", "transport", "entertainment", "shopping", "health", None],
            size=n_rows,
        ),
        "city": np.random.choice(
            ["Beijing", "Shanghai", "Shenzhen", "Guangzhou", "Hangzhou", "Chengdu", "", None],
            size=n_rows,
        ),
        "score": np.random.normal(60, 20, size=n_rows).astype(np.float32),
        "is_valid": np.random.choice([True, False, None], size=n_rows, p=[0.7, 0.2, 0.1]),
    }

    # 注入异常值
    anomaly_idx = np.random.choice(n_rows, size=n_rows // 100, replace=False)
    data["amount"][anomaly_idx] = np.random.uniform(-1000, 100000, size=len(anomaly_idx))
    data["score"][anomaly_idx] = np.random.uniform(-100, 200, size=len(anomaly_idx))

    return cudf.DataFrame(data)


def etl_pipeline(df):
    """完整 ETL 流水线"""

    # 1. 去重
    original_rows = len(df)
    df = df.drop_duplicates(subset=["user_id", "timestamp"])
    dedup_rows = len(df)

    # 2. 空值处理
    df["category"] = df["category"].fillna("unknown")
    df["city"] = df["city"].fillna("unknown")
    df["city"] = df["city"].replace("", "unknown")

    # 3. 异常值过滤
    df = df[(df["amount"] >= 0) & (df["amount"] <= 50000)]
    df = df[(df["score"] >= 0) & (df["score"] <= 100)]
    filtered_rows = len(df)

    # 4. 特征工程
    df["amount_log"] = cudf.Series(cp.log1p(df["amount"].values))
    df["score_normalized"] = (df["score"] - df["score"].mean()) / df["score"].std()
    df["hour"] = (df["timestamp"] % 86400) // 3600

    # 5. 聚合统计
    agg_result = df.groupby(["category", "city"]).agg({
        "amount": ["mean", "sum", "count"],
        "score": ["mean", "std"],
        "user_id": "nunique",
    })

    # 6. 排序
    df = df.sort_values(["user_id", "timestamp"])

    stats = {
        "original_rows": original_rows,
        "after_dedup": dedup_rows,
        "after_filter": filtered_rows,
        "dedup_removed": original_rows - dedup_rows,
        "filter_removed": dedup_rows - filtered_rows,
        "agg_groups": len(agg_result),
    }

    return df, stats


def run_etl_loop_single_gpu():
    """单 GPU 模式的 ETL 循环（不依赖 dask）"""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    total_iterations = 0
    total_rows_processed = 0
    start_time = time.time()

    print(f"[{datetime.now()}] Starting ETL loop (single-GPU mode) | rows_per_batch={ROWS_PER_BATCH}")

    while running:
        iter_start = time.time()

        df = generate_dirty_data(ROWS_PER_BATCH)
        cleaned_df, stats = etl_pipeline(df)

        total_iterations += 1
        total_rows_processed += stats["original_rows"]
        iter_time = time.time() - iter_start

        if total_iterations % LOG_INTERVAL == 0:
            elapsed = time.time() - start_time
            throughput = total_rows_processed / elapsed

            mem_info = cp.cuda.Device(0).mem_info
            free_mem = mem_info[0] / 1024**3
            total_mem = mem_info[1] / 1024**3
            used_mem = total_mem - free_mem

            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "iterations": total_iterations,
                "total_rows": total_rows_processed,
                "throughput_rows_per_sec": round(throughput, 0),
                "iter_time_sec": round(iter_time, 3),
                "gpu_mem_used_gb": round(used_mem, 3),
                "gpu_mem_total_gb": round(total_mem, 3),
                "stats": stats,
            }

            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            print(
                f"[{datetime.now()}] iter={total_iterations} | "
                f"rows={total_rows_processed/1e6:.1f}M | "
                f"throughput={throughput/1e6:.2f}M rows/s | "
                f"iter_time={iter_time:.2f}s | "
                f"gpu_mem={used_mem:.2f}/{total_mem:.2f}GB"
            )

        del df, cleaned_df
        cp.get_default_memory_pool().free_all_blocks()

    elapsed = time.time() - start_time
    print(f"\n[{datetime.now()}] ETL loop finished")
    print(f"  Total iterations: {total_iterations}")
    print(f"  Total rows processed: {total_rows_processed/1e6:.1f}M")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Avg throughput: {total_rows_processed/elapsed/1e6:.2f}M rows/s")


def run_etl_loop_multi_gpu():
    """多 GPU 模式的 ETL 循环（使用 dask-cudf）"""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    print(f"[{datetime.now()}] Initializing Dask CUDA cluster with {NUM_GPUS} GPUs...")
    cluster = LocalCUDACluster(
        n_workers=NUM_GPUS,
        CUDA_VISIBLE_DEVICES=list(range(NUM_GPUS)),
    )
    client = Client(cluster)
    print(f"[{datetime.now()}] Dask cluster ready: {client.dashboard_link}")

    total_iterations = 0
    total_rows_processed = 0
    start_time = time.time()

    print(f"[{datetime.now()}] Starting ETL loop (multi-GPU) | rows_per_batch={ROWS_PER_BATCH} | gpus={NUM_GPUS}")

    while running:
        iter_start = time.time()

        df = generate_dirty_data(ROWS_PER_BATCH)
        ddf = dask_cudf.from_cudf(df, npartitions=NUM_GPUS)

        # 分布式 ETL
        ddf = ddf.drop_duplicates(subset=["user_id", "timestamp"])
        ddf["category"] = ddf["category"].fillna("unknown")
        ddf["city"] = ddf["city"].fillna("unknown")
        ddf = ddf[(ddf["amount"] >= 0) & (ddf["amount"] <= 50000)]
        ddf = ddf[(ddf["score"] >= 0) & (ddf["score"] <= 100)]

        agg = ddf.groupby("category").agg({"amount": "mean", "user_id": "count"}).compute()
        result = ddf.compute()

        total_iterations += 1
        total_rows_processed += ROWS_PER_BATCH
        iter_time = time.time() - iter_start

        if total_iterations % LOG_INTERVAL == 0:
            elapsed = time.time() - start_time
            throughput = total_rows_processed / elapsed

            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "iterations": total_iterations,
                "total_rows": total_rows_processed,
                "throughput_rows_per_sec": round(throughput, 0),
                "iter_time_sec": round(iter_time, 3),
                "mode": "multi-gpu",
                "num_gpus": NUM_GPUS,
            }

            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            print(
                f"[{datetime.now()}] iter={total_iterations} | "
                f"rows={total_rows_processed/1e6:.1f}M | "
                f"throughput={throughput/1e6:.2f}M rows/s | "
                f"iter_time={iter_time:.2f}s"
            )

        del df, ddf, result, agg
        cp.get_default_memory_pool().free_all_blocks()

    client.close()
    cluster.close()

    elapsed = time.time() - start_time
    print(f"\n[{datetime.now()}] ETL loop finished")
    print(f"  Total rows processed: {total_rows_processed/1e6:.1f}M")
    print(f"  Avg throughput: {total_rows_processed/elapsed/1e6:.2f}M rows/s")


if __name__ == "__main__":
    print("=" * 60)
    print("GPU-Accelerated ETL Stress Test (RAPIDS/cuDF)")
    print("=" * 60)

    mode = os.environ.get("ETL_MODE", "single")

    if mode == "multi":
        run_etl_loop_multi_gpu()
    else:
        run_etl_loop_single_gpu()
