"""
GPU 推理压测脚本
在 4 张 GPU 上持续跑 ResNet50 推理，模拟真实推理服务负载
镜像: nvcr.io/nvidia/pytorch:24.05-py3
"""

import torch
import torch.nn as nn
import torchvision.models as models
import time
import os
import json
import signal
import sys
from datetime import datetime
from torch.nn.parallel import DataParallel

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
NUM_GPUS = int(os.environ.get("NUM_GPUS", "4"))
LOG_INTERVAL = int(os.environ.get("LOG_INTERVAL", "100"))
LOG_FILE = os.environ.get("LOG_FILE", "/workspace/logs/inference.jsonl")

running = True


def signal_handler(sig, frame):
    global running
    print(f"\n[{datetime.now()}] Received signal {sig}, shutting down gracefully...")
    running = False


signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)


def setup_model():
    device_ids = list(range(NUM_GPUS))
    print(f"[{datetime.now()}] Loading ResNet50 on GPUs: {device_ids}")

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model = model.cuda()
    model = DataParallel(model, device_ids=device_ids)
    model.eval()

    print(f"[{datetime.now()}] Model loaded successfully")
    return model


def run_inference_loop(model):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    total_iterations = 0
    total_images = 0
    start_time = time.time()

    print(f"[{datetime.now()}] Starting inference loop | batch_size={BATCH_SIZE} | gpus={NUM_GPUS}")

    with torch.no_grad():
        while running:
            dummy_input = torch.randn(BATCH_SIZE, 3, 224, 224).cuda()

            output = model(dummy_input)
            _ = output.cpu()

            total_iterations += 1
            total_images += BATCH_SIZE

            if total_iterations % LOG_INTERVAL == 0:
                elapsed = time.time() - start_time
                throughput = total_images / elapsed

                mem_stats = []
                for i in range(NUM_GPUS):
                    allocated = torch.cuda.memory_allocated(i) / 1024**3
                    reserved = torch.cuda.memory_reserved(i) / 1024**3
                    peak = torch.cuda.max_memory_allocated(i) / 1024**3
                    mem_stats.append({
                        "gpu": i,
                        "allocated_gb": round(allocated, 3),
                        "reserved_gb": round(reserved, 3),
                        "peak_gb": round(peak, 3),
                    })

                log_entry = {
                    "timestamp": datetime.now().isoformat(),
                    "iterations": total_iterations,
                    "total_images": total_images,
                    "throughput_img_per_sec": round(throughput, 2),
                    "elapsed_sec": round(elapsed, 2),
                    "memory": mem_stats,
                }

                with open(LOG_FILE, "a") as f:
                    f.write(json.dumps(log_entry) + "\n")

                print(
                    f"[{datetime.now()}] iter={total_iterations} | "
                    f"images={total_images} | "
                    f"throughput={throughput:.1f} img/s | "
                    f"gpu0_mem={mem_stats[0]['allocated_gb']:.2f}GB"
                )

    elapsed = time.time() - start_time
    print(f"\n[{datetime.now()}] Inference loop finished")
    print(f"  Total iterations: {total_iterations}")
    print(f"  Total images: {total_images}")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Avg throughput: {total_images / elapsed:.1f} img/s")


def check_memory_leak(threshold_gb=0.5):
    """Run a short burst and check if memory keeps growing"""
    print(f"\n[{datetime.now()}] Running memory leak check...")
    readings = []
    model = setup_model()

    with torch.no_grad():
        for i in range(5):
            for _ in range(200):
                dummy = torch.randn(BATCH_SIZE, 3, 224, 224).cuda()
                _ = model(dummy).cpu()

            mem = torch.cuda.memory_allocated(0) / 1024**3
            readings.append(mem)
            print(f"  Round {i+1}/5: GPU0 memory = {mem:.3f} GB")

    growth = readings[-1] - readings[0]
    if growth > threshold_gb:
        print(f"  WARNING: Memory grew by {growth:.3f} GB — possible leak!")
    else:
        print(f"  OK: Memory growth {growth:.3f} GB within threshold")

    return model


if __name__ == "__main__":
    print("=" * 60)
    print("GPU Inference Stress Test")
    print("=" * 60)

    available_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {available_gpus}")

    if available_gpus < NUM_GPUS:
        print(f"ERROR: Requested {NUM_GPUS} GPUs but only {available_gpus} available")
        sys.exit(1)

    for i in range(NUM_GPUS):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} | {props.total_mem / 1024**3:.1f} GB")

    print()
    model = check_memory_leak()
    print()
    run_inference_loop(model)
