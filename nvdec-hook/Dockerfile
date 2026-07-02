FROM nvidia/cuda:12.0.0-runtime-ubuntu20.04

RUN apt-get update && apt-get install -y gcc ffmpeg && rm -rf /var/lib/apt/lists/*

COPY gpu_redirect.c /opt/gpu_redirect.c
RUN gcc -shared -fPIC -o /opt/gpu_redirect.so /opt/gpu_redirect.c -ldl

CMD ["sleep", "infinity"]
