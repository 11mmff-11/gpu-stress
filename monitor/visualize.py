"""
GPU 监控日志可视化分析工具
读取 gpu_metrics.jsonl，生成：
1. GPU 利用率趋势图
2. 显存使用趋势图（检测泄漏）
3. 温度/功耗趋势图
4. 错误统计汇总
5. 降频事件分析
"""

import json
import sys
import os
from datetime import datetime
from collections import defaultdict

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    np = None
    print("WARNING: matplotlib/numpy not found, will output text-only analysis")


def load_metrics(filepath):
    metrics = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return metrics


def load_alerts(filepath):
    alerts = []
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            for line in f:
                alerts.append(line.strip())
    return alerts


def analyze_errors(metrics):
    """统计各类错误/异常"""
    stats = {
        "total_samples": len(metrics),
        "ecc_corrected_total": 0,
        "ecc_uncorrected_total": 0,
        "high_temp_events": 0,
        "throttle_events": 0,
        "gpu_error_distribution": defaultdict(lambda: defaultdict(int)),
    }

    for m in metrics:
        gpu = m.get("gpu", 0)

        ecc_c = m.get("ecc_corrected", 0)
        ecc_u = m.get("ecc_uncorrected", 0)
        if isinstance(ecc_c, (int, float)) and ecc_c > 0:
            stats["ecc_corrected_total"] += ecc_c
            stats["gpu_error_distribution"][gpu]["ecc_corrected"] += 1

        if isinstance(ecc_u, (int, float)) and ecc_u > 0:
            stats["ecc_uncorrected_total"] += ecc_u
            stats["gpu_error_distribution"][gpu]["ecc_uncorrected"] += 1

        temp = m.get("temp_c", 0)
        if isinstance(temp, (int, float)) and temp > 85:
            stats["high_temp_events"] += 1
            stats["gpu_error_distribution"][gpu]["high_temp"] += 1

        sm = m.get("sm_clock_mhz", 0)
        sm_max = m.get("sm_max_mhz", 0)
        if isinstance(sm, (int, float)) and isinstance(sm_max, (int, float)):
            if sm_max > 0 and sm < sm_max * 0.8:
                stats["throttle_events"] += 1
                stats["gpu_error_distribution"][gpu]["throttle"] += 1

    return stats


def detect_memory_leak(metrics, gpu_id=0):
    """检测显存泄漏趋势"""
    mem_readings = []
    for m in metrics:
        if m.get("gpu") == gpu_id:
            mem_readings.append(m.get("mem_used_mb", 0))

    if len(mem_readings) < 10:
        return None

    window = len(mem_readings) // 5
    first_avg = sum(mem_readings[:window]) / window
    last_avg = sum(mem_readings[-window:]) / window
    growth_mb = last_avg - first_avg

    return {
        "gpu": gpu_id,
        "first_avg_mb": round(first_avg, 1),
        "last_avg_mb": round(last_avg, 1),
        "growth_mb": round(growth_mb, 1),
        "leak_suspected": growth_mb > 500,
    }


def plot_metrics(metrics, output_dir):
    """生成可视化图表"""
    if not HAS_MATPLOTLIB:
        return

    gpus = sorted(set(m.get("gpu", 0) for m in metrics))
    gpu_data = {g: [] for g in gpus}

    for m in metrics:
        gpu_data[m.get("gpu", 0)].append(m)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("GPU Monitoring Dashboard", fontsize=14, fontweight="bold")

    # 1. GPU 利用率
    ax = axes[0][0]
    for gpu in gpus:
        data = gpu_data[gpu]
        timestamps = range(len(data))
        utils = [d.get("gpu_util_pct", 0) for d in data]
        ax.plot(timestamps, utils, label=f"GPU {gpu}", alpha=0.8)
    ax.set_title("GPU Utilization (%)")
    ax.set_xlabel("Sample")
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. 显存使用
    ax = axes[0][1]
    for gpu in gpus:
        data = gpu_data[gpu]
        timestamps = range(len(data))
        mem = [d.get("mem_used_mb", 0) for d in data]
        ax.plot(timestamps, mem, label=f"GPU {gpu}", alpha=0.8)
    ax.set_title("Memory Usage (MB)")
    ax.set_xlabel("Sample")
    ax.set_ylabel("MB")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. 温度
    ax = axes[1][0]
    for gpu in gpus:
        data = gpu_data[gpu]
        timestamps = range(len(data))
        temps = [d.get("temp_c", 0) for d in data]
        ax.plot(timestamps, temps, label=f"GPU {gpu}", alpha=0.8)
    ax.axhline(y=85, color="r", linestyle="--", label="Threshold (85°C)")
    ax.set_title("Temperature (°C)")
    ax.set_xlabel("Sample")
    ax.set_ylabel("°C")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. 错误统计柱状图
    ax = axes[1][1]
    error_stats = analyze_errors(metrics)
    categories = ["ECC\nCorrected", "ECC\nUncorrected", "High Temp\n(>85°C)", "Throttle\nEvents"]
    values = [
        error_stats["ecc_corrected_total"],
        error_stats["ecc_uncorrected_total"],
        error_stats["high_temp_events"],
        error_stats["throttle_events"],
    ]
    colors = ["#2196F3", "#F44336", "#FF9800", "#9C27B0"]
    bars = ax.bar(categories, values, color=colors)
    ax.set_title("Error/Event Summary")
    ax.set_ylabel("Count")
    for bar, val in zip(bars, values):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                    str(int(val)), ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    output_path = os.path.join(output_dir, "gpu_dashboard.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Dashboard saved to: {output_path}")

    # 额外：显存趋势图（专门看泄漏）
    fig, ax = plt.subplots(figsize=(12, 5))
    for gpu in gpus:
        data = gpu_data[gpu]
        mem = [d.get("mem_used_mb", 0) for d in data]
        ax.plot(range(len(mem)), mem, label=f"GPU {gpu}", alpha=0.8)

        # 添加趋势线
        if len(mem) > 10 and np is not None:
            z = np.polyfit(range(len(mem)), mem, 1)
            trend = np.polyval(z, range(len(mem)))
            ax.plot(range(len(mem)), trend, "--", alpha=0.5, label=f"GPU {gpu} trend ({z[0]:.2f} MB/sample)")
    ax.set_title("Memory Usage Trend (Leak Detection)")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Memory Used (MB)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    output_path = os.path.join(output_dir, "memory_trend.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Memory trend saved to: {output_path}")


def print_report(metrics, alerts):
    """打印文本报告"""
    print("\n" + "=" * 60)
    print("GPU MONITORING ANALYSIS REPORT")
    print("=" * 60)

    if not metrics:
        print("No metrics data found!")
        return

    first_ts = metrics[0].get("timestamp", "unknown")
    last_ts = metrics[-1].get("timestamp", "unknown")
    print(f"\nTime range: {first_ts} → {last_ts}")
    print(f"Total samples: {len(metrics)}")

    gpus = sorted(set(m.get("gpu", 0) for m in metrics))
    print(f"GPUs monitored: {gpus}")

    # 错误统计
    stats = analyze_errors(metrics)
    print(f"\n{'─' * 40}")
    print("ERROR SUMMARY")
    print(f"{'─' * 40}")
    print(f"  ECC Corrected:    {stats['ecc_corrected_total']}")
    print(f"  ECC Uncorrected:  {stats['ecc_uncorrected_total']}")
    print(f"  High Temp (>85°C): {stats['high_temp_events']}")
    print(f"  Throttle Events:  {stats['throttle_events']}")

    if stats["gpu_error_distribution"]:
        print(f"\n  Per-GPU breakdown:")
        for gpu in sorted(stats["gpu_error_distribution"].keys()):
            errors = stats["gpu_error_distribution"][gpu]
            print(f"    GPU {gpu}: {dict(errors)}")

    # 显存泄漏检测
    print(f"\n{'─' * 40}")
    print("MEMORY LEAK ANALYSIS")
    print(f"{'─' * 40}")
    for gpu in gpus:
        result = detect_memory_leak(metrics, gpu)
        if result:
            status = "⚠️  LEAK SUSPECTED" if result["leak_suspected"] else "✓ OK"
            print(f"  GPU {gpu}: {result['first_avg_mb']:.0f}MB → {result['last_avg_mb']:.0f}MB "
                  f"(growth: {result['growth_mb']:.0f}MB) [{status}]")

    # 告警汇总
    if alerts:
        print(f"\n{'─' * 40}")
        print(f"ALERTS ({len(alerts)} total)")
        print(f"{'─' * 40}")
        alert_types = defaultdict(int)
        for a in alerts:
            if "CRITICAL" in a:
                alert_types["CRITICAL"] += 1
            elif "WARNING" in a:
                alert_types["WARNING"] += 1
        for t, c in sorted(alert_types.items()):
            print(f"  {t}: {c}")
        print(f"\n  Last 5 alerts:")
        for a in alerts[-5:]:
            print(f"    {a}")

    print(f"\n{'=' * 60}")


if __name__ == "__main__":
    log_dir = sys.argv[1] if len(sys.argv) > 1 else "/workspace/logs"

    metrics_file = os.path.join(log_dir, "gpu_metrics.jsonl")
    alerts_file = os.path.join(log_dir, "alerts.log")

    if not os.path.exists(metrics_file):
        print(f"ERROR: Metrics file not found: {metrics_file}")
        print(f"Usage: python visualize.py [log_directory]")
        sys.exit(1)

    print(f"Loading metrics from: {metrics_file}")
    metrics = load_metrics(metrics_file)
    alerts = load_alerts(alerts_file)

    print_report(metrics, alerts)

    if HAS_MATPLOTLIB:
        plot_metrics(metrics, log_dir)
    else:
        print("\nInstall matplotlib for graphical output: pip install matplotlib")
