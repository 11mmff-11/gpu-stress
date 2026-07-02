# GPU 稳定性与可靠性长周期压测

## 架构

```
┌────────────────────────────────────────────────────────────┐
│                     8 GPU 节点 (K8s)                        │
├─────────────────────────┬──────────────────────────────────┤
│  inference-stress Pod    │  etl-stress Pod                  │
│  GPU 0-3 (4卡)          │  GPU 4-7 (4卡)                   │
│  PyTorch ResNet50       │  RAPIDS cuDF ETL                 │
│  持续推理               │  持续清洗                         │
├─────────────────────────┴──────────────────────────────────┤
│  gpu-monitor Pod (host 级监控，不占 GPU 算力)                │
│  ├─ nvidia-smi 每 10s 采集                                 │
│  ├─ ECC 错误实时告警                                       │
│  ├─ 温度/降频检测                                          │
│  └─ JSON 结构化日志                                        │
├────────────────────────────────────────────────────────────┤
│  visualize (按需 kubectl exec 运行)                         │
│  └─ 生成 dashboard 图表 + 文本分析报告                      │
└────────────────────────────────────────────────────────────┘
```

## 前置条件

- K8s 集群已安装 NVIDIA GPU Operator 或 nvidia-device-plugin
- 节点有 8 张 GPU（`nvidia.com/gpu` 资源可调度）
- 集群有支持 ReadWriteMany 的 StorageClass（用于共享日志 PVC）

## 快速启动

```bash
# 1. 部署全部资源（namespace + PVC + ConfigMap + Pod）
kubectl apply -f k8s-deploy.yaml

# 2. 查看 Pod 状态
kubectl get pods -n gpu-stress-test

# 3. 查看推理日志
kubectl logs -f inference-stress -n gpu-stress-test

# 4. 查看 ETL 日志
kubectl logs -f etl-stress -n gpu-stress-test

# 5. 查看监控日志
kubectl logs -f gpu-monitor -n gpu-stress-test

# 6. 查看告警文件
kubectl exec -n gpu-stress-test gpu-monitor -- cat /workspace/logs/alerts.log

# 7. 运行可视化分析（进入 monitor Pod 执行）
kubectl exec -it -n gpu-stress-test gpu-monitor -- bash
# 在 Pod 内：pip install matplotlib && python /workspace/scripts/visualize.py /workspace/logs

# 8. 拷贝日志到本地分析
kubectl cp gpu-stress-test/gpu-monitor:/workspace/logs ./logs

# 9. 停止并清理
kubectl delete -f k8s-deploy.yaml
```

## 如果只有 4 张卡

修改 k8s-deploy.yaml 中两个 workload Pod 的 GPU 资源：
- inference-stress: `nvidia.com/gpu: "2"` + env `NUM_GPUS=2`
- etl-stress: `nvidia.com/gpu: "2"` + env `NUM_GPUS=2`

## 环境变量说明

| 变量 | 默认值 | 说明 |
|------|--------|------|
| NUM_GPUS | 4 | 每个任务使用的 GPU 数量 |
| BATCH_SIZE | 32 | 推理批次大小 |
| ROWS_PER_BATCH | 10000000 | 每轮清洗的数据行数 |
| MONITOR_INTERVAL | 10 | 监控采集间隔（秒）|
| ETL_MODE | single | single 或 multi（multi 需要 dask-cuda）|

## 镜像列表

| 用途 | 镜像 |
|------|------|
| 推理压测 | `nvcr.io/nvidia/pytorch:24.05-py3` |
| 数据清洗 | `nvcr.io/nvidia/rapidsai/base:24.04-cuda12.2-py3.11` |
| GPU 监控 | `nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04` |

## 日志文件

运行后 PVC 内 `/workspace/logs/` 会生成：
- `inference.jsonl` — 推理性能指标（吞吐量、显存占用）
- `etl.jsonl` — ETL 性能指标（行处理速度、显存占用）
- `gpu_metrics.jsonl` — GPU 硬件指标（温度/显存/利用率/ECC/频率）
- `alerts.log` — 告警记录（ECC 错误、过温、降频）
- `gpu_dashboard.png` — 可视化图表（运行 visualize 后生成）
- `memory_trend.png` — 显存趋势图（泄漏检测）

## 验证要点

1. **7×24 连续运行**：观察是否有 OOM、Pod CrashLoopBackOff、性能下降
2. **显存泄漏**：memory_trend.png 应平稳，不应持续上升
3. **ECC 错误**：alerts.log 中不应出现 uncorrectable 错误
4. **降频**：如出现降频告警，检查散热和功耗配置
5. **故障恢复**：手动 `kubectl delete pod` 后，Pod 应被 restartPolicy: Always 自动拉起
6. **故障注入**：`kubectl exec` 进入 Pod kill 主进程，验证容器自动重启
