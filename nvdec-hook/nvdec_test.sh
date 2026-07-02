#!/bin/bash
# NVDEC 容器解码测试脚本
# 验证 GPU 硬件解码器在容器环境中是否正常工作
# 适用于 5090 等新显卡的 NVDEC 功能验证
#
# 测试流程：
# 1. 检测 GPU 信息和 NVDEC 支持
# 2. 生成测试视频（ffmpeg 软编码）
# 3. 使用 NVDEC 硬件解码（cuvid）
# 4. 对比软解 vs 硬解性能
# 5. 输出 JSON 结构化报告

set -euo pipefail

LOG_DIR=${LOG_DIR:-"/workspace/logs"}
REPORT_FILE="${LOG_DIR}/nvdec_test_report.json"
DURATION=${TEST_DURATION:-30}
RESOLUTION=${TEST_RESOLUTION:-"1920x1080"}

mkdir -p "$LOG_DIR"

echo "=============================================="
echo "  NVDEC Container Decode Test"
echo "=============================================="

# 1. 检测 GPU
echo "[1/5] Detecting GPU..."
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | xargs)
driver_ver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | xargs)
cuda_ver=$(nvidia-smi --query-gpu=cuda_version --format=csv,noheader 2>/dev/null | head -1 | xargs || echo "unknown")
echo "  GPU: ${gpu_name}"
echo "  Driver: ${driver_ver}"
echo "  CUDA: ${cuda_ver}"

# 检查 ffmpeg 是否有 NVDEC 支持
echo ""
echo "[2/5] Checking ffmpeg NVDEC support..."
if ffmpeg -hwaccels 2>/dev/null | grep -q cuda; then
    echo "  ffmpeg CUDA hwaccel: supported"
    has_cuda_hwaccel=true
else
    echo "  ffmpeg CUDA hwaccel: NOT found"
    echo "  Trying cuvid decoder directly..."
    has_cuda_hwaccel=false
fi

# 列出可用的 cuvid 解码器
cuvid_decoders=$(ffmpeg -decoders 2>/dev/null | grep cuvid | awk '{print $2}' || true)
if [ -n "$cuvid_decoders" ]; then
    echo "  Available cuvid decoders: ${cuvid_decoders}"
else
    echo "  WARNING: No cuvid decoders found. NVDEC test will use cuda hwaccel only."
fi

# 2. 生成测试视频
echo ""
echo "[3/5] Generating test video (${RESOLUTION}, ${DURATION}s)..."
test_video="/tmp/test_${RESOLUTION}.mp4"

if [ ! -f "$test_video" ]; then
    ffmpeg -y -f lavfi -i "testsrc=size=${RESOLUTION}:rate=30:duration=${DURATION}" \
        -c:v libx264 -preset fast -pix_fmt yuv420p \
        "$test_video" 2>/dev/null
    echo "  Generated: ${test_video} ($(du -h "$test_video" | cut -f1))"
else
    echo "  Using existing: ${test_video}"
fi

# 3. 软件解码基准
echo ""
echo "[4/5] Running decode benchmarks..."
echo "  --- Software decode (CPU) ---"
sw_start=$(date +%s%N)
sw_output=$(ffmpeg -y -i "$test_video" -f null - 2>&1)
sw_end=$(date +%s%N)
sw_time=$(echo "scale=3; ($sw_end - $sw_start) / 1000000000" | bc)
sw_fps=$(echo "$sw_output" | grep -oP 'fps=\s*\K[0-9.]+' | tail -1 || echo "0")
echo "  Time: ${sw_time}s | FPS: ${sw_fps}"

# 4. 硬件解码 (NVDEC)
echo ""
echo "  --- Hardware decode (NVDEC) ---"
hw_success=false
hw_time="0"
hw_fps="0"
hw_error=""

# 尝试 h264_cuvid
if echo "$cuvid_decoders" | grep -q h264_cuvid; then
    echo "  Using h264_cuvid decoder..."
    hw_start=$(date +%s%N)
    hw_output=$(ffmpeg -y -c:v h264_cuvid -i "$test_video" -f null - 2>&1) && hw_success=true || hw_error="h264_cuvid failed"
    hw_end=$(date +%s%N)
    hw_time=$(echo "scale=3; ($hw_end - $hw_start) / 1000000000" | bc)
    hw_fps=$(echo "$hw_output" | grep -oP 'fps=\s*\K[0-9.]+' | tail -1 || echo "0")
elif [ "$has_cuda_hwaccel" = true ]; then
    echo "  Using cuda hwaccel..."
    hw_start=$(date +%s%N)
    hw_output=$(ffmpeg -y -hwaccel cuda -i "$test_video" -f null - 2>&1) && hw_success=true || hw_error="cuda hwaccel failed"
    hw_end=$(date +%s%N)
    hw_time=$(echo "scale=3; ($hw_end - $hw_start) / 1000000000" | bc)
    hw_fps=$(echo "$hw_output" | grep -oP 'fps=\s*\K[0-9.]+' | tail -1 || echo "0")
else
    hw_error="No NVDEC support available in this ffmpeg build"
fi

if [ "$hw_success" = true ]; then
    echo "  Time: ${hw_time}s | FPS: ${hw_fps}"
    if [ "$(echo "$sw_time > 0" | bc)" -eq 1 ] && [ "$(echo "$hw_time > 0" | bc)" -eq 1 ]; then
        speedup=$(echo "scale=2; $sw_time / $hw_time" | bc)
        echo "  Speedup: ${speedup}x vs software decode"
    fi
else
    echo "  FAILED: ${hw_error}"
fi

# 5. 输出报告
echo ""
echo "[5/5] Writing report..."

cat > "$REPORT_FILE" << EOJSON
{
  "test": "nvdec_container_decode",
  "timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "gpu": {
    "name": "${gpu_name}",
    "driver_version": "${driver_ver}",
    "cuda_version": "${cuda_ver}"
  },
  "test_params": {
    "resolution": "${RESOLUTION}",
    "duration_sec": ${DURATION},
    "codec": "h264"
  },
  "software_decode": {
    "time_sec": ${sw_time},
    "fps": ${sw_fps:-0}
  },
  "hardware_decode": {
    "success": ${hw_success},
    "time_sec": ${hw_time},
    "fps": ${hw_fps:-0},
    "error": "${hw_error}"
  },
  "verdict": "$([ "$hw_success" = true ] && echo "PASS" || echo "FAIL")"
}
EOJSON

echo "  Report saved to: ${REPORT_FILE}"
echo ""
echo "=============================================="
if [ "$hw_success" = true ]; then
    echo "  RESULT: PASS — NVDEC hardware decode working"
else
    echo "  RESULT: FAIL — ${hw_error}"
fi
echo "=============================================="
