#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sys/ioctl.h>

static int (*real_open)(const char *, int, ...) = NULL;
static int (*real_open64)(const char *, int, ...) = NULL;
static int (*real_openat)(int, const char *, int, ...) = NULL;

static char real_gpu[32] = {0};

__attribute__((constructor))
static void init() {
    real_open = dlsym(RTLD_NEXT, "open");
    real_open64 = dlsym(RTLD_NEXT, "open64");
    real_openat = dlsym(RTLD_NEXT, "openat");

    // auto-detect: find which /dev/nvidia<N> actually exists in this container
    for (int i = 0; i < 16; i++) {
        char path[32];
        snprintf(path, sizeof(path), "/dev/nvidia%d", i);
        struct stat st;
        if (stat(path, &st) == 0 && S_ISCHR(st.st_mode)) {
            strncpy(real_gpu, path, sizeof(real_gpu) - 1);
            fprintf(stderr, "[gpu-hook] real GPU device: %s\n", real_gpu);
            return;
        }
    }
    fprintf(stderr, "[gpu-hook] WARNING: no /dev/nvidia<N> found\n");
}

// if pathname is /dev/nvidia<N> and doesn't exist, redirect to real GPU
static const char *maybe_redirect(const char *pathname) {
    if (!pathname || !real_gpu[0]) return pathname;
    if (strncmp(pathname, "/dev/nvidia", 11) != 0) return pathname;

    const char *suffix = pathname + 11;

    // only redirect /dev/nvidia<digit>, not nvidiactl / nvidia-uvm etc.
    if (suffix[0] < '0' || suffix[0] > '9') return pathname;

    // if this exact path already exists, don't redirect
    if (access(pathname, F_OK) == 0) return pathname;

    // redirect non-existent /dev/nvidia<N> to our real GPU
    fprintf(stderr, "[gpu-hook] redirect %s -> %s\n", pathname, real_gpu);
    return real_gpu;
}

int open(const char *pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = va_arg(ap, mode_t);
        va_end(ap);
    }
    return real_open(maybe_redirect(pathname), flags, mode);
}

int open64(const char *pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = va_arg(ap, mode_t);
        va_end(ap);
    }
    return real_open64(maybe_redirect(pathname), flags, mode);
}

int openat(int dirfd, const char *pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = va_arg(ap, mode_t);
        va_end(ap);
    }
    return real_openat(dirfd, maybe_redirect(pathname), flags, mode);
}
