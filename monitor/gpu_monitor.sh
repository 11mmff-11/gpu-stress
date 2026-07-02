#!/bin/bash
# GPU 监控脚本
# 每隔 N 秒采集 nvidia-smi 数据，写入 JSON 日志
# 同时监控 ECC 错误，发现 uncorrectable 立即告警

INTERVAL=${MONITOR_INTERVAL:-10}
LOG_DIR=${LOG_DIR:-"/workspace/logs"}
JSON_LOG="${LOG_DIR}/gpu_metrics.jsonl"
ECC_LOG="${LOG_DIR}/ecc_errors.jsonl"
ALERT_LOG="${LOG_DIR}/alerts.log"
RAW_LOG="${LOG_DIR}/nvidia_smi_raw.log"

mkdir -p "$LOG_DIR"

echo "[$(date)] GPU Monitor started | interval=${INTERVAL}s | log_dir=${LOG_DIR}"
echo "Press Ctrl+C to stop"

cleanup() {
    echo "[$(date)] GPU Monitor stopped"
    exit 0
}
trap cleanup SIGTERM SIGINT

iteration=0

while true; do
    iteration=$((iteration + 1))
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

    # 采集 GPU 指标（CSV 格式，方便解析）
    raw=$(nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,memory.free,power.draw,power.limit,clocks.current.sm,clocks.max.sm,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,fan.speed --format=csv,noheader,nounits 2>/dev/null)

    if [ $? -ne 0 ]; then
        echo "[${ts}] ERROR: nvidia-smi failed!" | tee -a "$ALERT_LOG"
        sleep "$INTERVAL"
        continue
    fi

    # 保存原始输出（每100次保存一次完整输出）
    if [ $((iteration % 100)) -eq 0 ]; then
        echo "=== ${ts} ===" >> "$RAW_LOG"
        nvidia-smi >> "$RAW_LOG" 2>&1
    fi

    # 解析每张 GPU 的数据
    while IFS=',' read -r idx name temp gpu_util mem_util mem_used mem_total mem_free power_draw power_limit sm_clock sm_max ecc_corrected ecc_uncorrected fan_speed; do
        # 去除空格
        idx=$(echo "$idx" | xargs)
        name=$(echo "$name" | xargs)
        temp=$(echo "$temp" | xargs)
        gpu_util=$(echo "$gpu_util" | xargs)
        mem_util=$(echo "$mem_util" | xargs)
        mem_used=$(echo "$mem_used" | xargs)
        mem_total=$(echo "$mem_total" | xargs)
        mem_free=$(echo "$mem_free" | xargs)
        power_draw=$(echo "$power_draw" | xargs)
        power_limit=$(echo "$power_limit" | xargs)
        sm_clock=$(echo "$sm_clock" | xargs)
        sm_max=$(echo "$sm_max" | xargs)
        ecc_corrected=$(echo "$ecc_corrected" | xargs)
        ecc_uncorrected=$(echo "$ecc_uncorrected" | xargs)
        fan_speed=$(echo "$fan_speed" | xargs)

        # 写入 JSON 日志
        echo "{\"timestamp\":\"${ts}\",\"gpu\":${idx},\"name\":\"${name}\",\"temp_c\":${temp:-0},\"gpu_util_pct\":${gpu_util:-0},\"mem_util_pct\":${mem_util:-0},\"mem_used_mb\":${mem_used:-0},\"mem_total_mb\":${mem_total:-0},\"mem_free_mb\":${mem_free:-0},\"power_w\":${power_draw:-0},\"power_limit_w\":${power_limit:-0},\"sm_clock_mhz\":${sm_clock:-0},\"sm_max_mhz\":${sm_max:-0},\"ecc_corrected\":${ecc_corrected:-0},\"ecc_uncorrected\":${ecc_uncorrected:-0},\"fan_speed_pct\":${fan_speed:-0}}" >> "$JSON_LOG"

        # ECC 告警
        if [ "${ecc_uncorrected:-0}" != "0" ] && [ "${ecc_uncorrected}" != "N/A" ] && [ "${ecc_uncorrected}" != "[N/A]" ]; then
            alert_msg="[${ts}] CRITICAL: GPU ${idx} has ${ecc_uncorrected} uncorrectable ECC errors!"
            echo "$alert_msg" | tee -a "$ALERT_LOG"
            echo "{\"timestamp\":\"${ts}\",\"gpu\":${idx},\"type\":\"ecc_uncorrectable\",\"count\":${ecc_uncorrected}}" >> "$ECC_LOG"
        fi

        # 温度告警
        if [ "${temp:-0}" -gt 85 ] 2>/dev/null; then
            alert_msg="[${ts}] WARNING: GPU ${idx} temperature ${temp}°C exceeds 85°C threshold"
            echo "$alert_msg" | tee -a "$ALERT_LOG"
        fi

        # 降频检测
        if [ "${sm_clock:-0}" != "0" ] && [ "${sm_max:-0}" != "0" ] && [ "${sm_clock}" != "N/A" ] && [ "${sm_max}" != "N/A" ]; then
            if [ "$sm_clock" -lt "$((sm_max * 80 / 100))" ] 2>/dev/null; then
                alert_msg="[${ts}] WARNING: GPU ${idx} throttled: ${sm_clock}/${sm_max} MHz"
                echo "$alert_msg" | tee -a "$ALERT_LOG"
            fi
        fi

    done <<< "$raw"

    # 每次循环打印摘要
    if [ $((iteration % 30)) -eq 0 ]; then
        echo "[${ts}] Collected ${iteration} samples | log size: $(du -sh "$JSON_LOG" 2>/dev/null | cut -f1)"
    fi

    sleep "$INTERVAL"
done
