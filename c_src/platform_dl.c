#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <intrin.h>
#define BASALT_HAS_CPUID 1
#endif
#else
#include <dlfcn.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

uint64_t basalt_dl_open(const char *path) {
    if (!path) {
        return 0u;
    }
#ifdef _WIN32
    HMODULE mod = LoadLibraryA(path);
    return (uint64_t)(uintptr_t)mod;
#else
    void *mod = dlopen(path, RTLD_LAZY);
    return (uint64_t)(uintptr_t)mod;
#endif
}

uint64_t basalt_dl_sym(uint64_t handle, const char *symbol) {
    if (!handle || !symbol) {
        return 0u;
    }
#ifdef _WIN32
    FARPROC proc = GetProcAddress((HMODULE)(uintptr_t)handle, symbol);
    return (uint64_t)(uintptr_t)proc;
#else
    void *proc = dlsym((void *)(uintptr_t)handle, symbol);
    return (uint64_t)(uintptr_t)proc;
#endif
}

int32_t basalt_dl_close(uint64_t handle) {
    if (!handle) {
        return 0;
    }
#ifdef _WIN32
    return FreeLibrary((HMODULE)(uintptr_t)handle) ? 0 : -1;
#else
    return dlclose((void *)(uintptr_t)handle);
#endif
}

// Returns current process working set (RSS) in bytes (0 on failure).
// Uses K32GetProcessMemoryInfo from kernel32.dll so no extra psapi.lib link is needed.
uint64_t basalt_dl_rss_bytes(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    pmc.cb = sizeof(pmc);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (uint64_t)pmc.WorkingSetSize;
    }
    return 0u;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return (uint64_t)ru.ru_maxrss;
#else
        return (uint64_t)ru.ru_maxrss * 1024u;
#endif
    }
    return 0u;
#endif
}

// Sets Windows DLL search directory (for cublas64_13.dll / cublasLt64_13.dll beside basalt_capi.dll).
int32_t basalt_dl_add_dll_dir(const char *dir) {
    if (!dir) {
        return -1;
    }
#ifdef _WIN32
    return SetDllDirectoryA(dir) ? 0 : -1;
#else
    (void)dir;
    return 0;
#endif
}

typedef struct BasaltHwSample {
    uint32_t gpu_ok;
    uint32_t gpu_index;
    uint32_t gpu_util;
    uint32_t gpu_temp;
    uint32_t gpu_power_mw;
    uint32_t gpu_power_lim_mw;
    uint32_t gpu_sm_clock;
    uint32_t gpu_mem_clock;
    uint32_t pcie_gen;
    uint32_t pcie_gen_max;
    uint32_t pcie_width;
    uint32_t pcie_rx_kb;
    uint32_t pcie_tx_kb;
    uint32_t cuda_ver_raw;
    uint64_t gpu_mem_used;
    uint64_t gpu_mem_total;
    uint64_t ram_used;
    uint64_t ram_total;
    uint32_t cpu_pct_x10;
    uint32_t cpu_threads;
    char gpu_name[96];
    char gpu_bus[32];
    char driver_ver[64];
    char cpu_name[96];
} BasaltHwSample;

#ifdef _WIN32
typedef struct NvmlUtil {
    unsigned int gpu;
    unsigned int memory;
} NvmlUtil;

typedef struct NvmlMem {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} NvmlMem;

typedef struct NvmlMemV2 {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
} NvmlMemV2;

typedef struct NvmlPci {
    char bus_id_legacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pci_device_id;
    unsigned int pci_subsystem_id;
    char bus_id[32];
} NvmlPci;

typedef int (*fn_nvml_init_t)(void);
typedef int (*fn_nvml_get_handle_t)(unsigned int, void **);
typedef int (*fn_nvml_get_name_t)(void *, char *, unsigned int);
typedef int (*fn_nvml_get_str_t)(char *, unsigned int);
typedef int (*fn_nvml_get_int_t)(int *);
typedef int (*fn_nvml_get_pci_t)(void *, NvmlPci *);
typedef int (*fn_nvml_get_util_t)(void *, NvmlUtil *);
typedef int (*fn_nvml_get_mem_t)(void *, NvmlMem *);
typedef int (*fn_nvml_get_mem_v2_t)(void *, NvmlMemV2 *);
typedef int (*fn_nvml_get_temp_t)(void *, unsigned int, unsigned int *);
typedef int (*fn_nvml_get_uint_t)(void *, unsigned int *);
typedef int (*fn_nvml_get_uarg_uint_t)(void *, unsigned int, unsigned int *);

typedef struct NvmlState {
    int inited;
    int ok;
    void *dev;
    fn_nvml_get_util_t get_util;
    fn_nvml_get_mem_t get_mem;
    fn_nvml_get_mem_v2_t get_mem_v2;
    fn_nvml_get_temp_t get_temp;
    fn_nvml_get_uint_t get_power;
    fn_nvml_get_uint_t get_power_lim;
    fn_nvml_get_uint_t get_pcie_gen;
    fn_nvml_get_uint_t get_pcie_gen_max;
    fn_nvml_get_uint_t get_pcie_width;
    fn_nvml_get_uarg_uint_t get_pcie_tput;
    fn_nvml_get_uarg_uint_t get_clock;
    uint32_t cuda_ver_raw;
    char gpu_name[96];
    char gpu_bus[32];
    char driver_ver[64];
    char cpu_name[96];
    uint32_t cpu_threads;
    uint64_t prev_idle;
    uint64_t prev_total;
    int has_cpu_prev;
} NvmlState;

static NvmlState g_hw;

static void trim_leading_spaces(char *dst, size_t cap, const char *src) {
    while (*src == ' ' || *src == '\t') {
        src++;
    }
    size_t n = strlen(src);
    while (n > 0 && (src[n - 1] == ' ' || src[n - 1] == '\t' || src[n - 1] == '\r' || src[n - 1] == '\n')) {
        n--;
    }
    if (n >= cap) {
        n = cap - 1;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static void init_cpu_static(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    g_hw.cpu_threads = (uint32_t)si.dwNumberOfProcessors;
#ifdef BASALT_HAS_CPUID
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, (int)0x80000000u);
    unsigned int max_ext = (unsigned int)regs[0];
    if (max_ext >= 0x80000004u) {
        char brand[64];
        memset(brand, 0, sizeof(brand));
        for (unsigned int i = 0; i < 3; ++i) {
            int b[4] = {0, 0, 0, 0};
            __cpuid(b, (int)(0x80000002u + i));
            memcpy(brand + i * 16, b, 16);
        }
        brand[48] = '\0';
        trim_leading_spaces(g_hw.cpu_name, sizeof(g_hw.cpu_name), brand);
    }
#endif
}

static void init_nvml_once(void) {
    if (g_hw.inited) {
        return;
    }
    g_hw.inited = 1;
    init_cpu_static();

    char sys_nvml[MAX_PATH];
    HMODULE mod = NULL;
    UINT wlen = GetWindowsDirectoryA(sys_nvml, MAX_PATH - 20);
    if (wlen > 0 && wlen < MAX_PATH - 20) {
        snprintf(sys_nvml + wlen, sizeof(sys_nvml) - wlen, "\\System32\\nvml.dll");
        mod = LoadLibraryA(sys_nvml);
    }
    if (!mod) {
        mod = LoadLibraryA("nvml.dll");
    }
    if (!mod) {
        return;
    }

    fn_nvml_init_t init_fn = (fn_nvml_init_t)(uintptr_t)GetProcAddress(mod, "nvmlInit_v2");
    if (!init_fn) {
        init_fn = (fn_nvml_init_t)(uintptr_t)GetProcAddress(mod, "nvmlInit");
    }
    if (!init_fn || init_fn() != 0) {
        return;
    }

    fn_nvml_get_handle_t get_handle = (fn_nvml_get_handle_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetHandleByIndex_v2");
    if (!get_handle) {
        get_handle = (fn_nvml_get_handle_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetHandleByIndex");
    }
    if (!get_handle || get_handle(0u, &g_hw.dev) != 0 || !g_hw.dev) {
        return;
    }

    fn_nvml_get_name_t get_name = (fn_nvml_get_name_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetName");
    if (get_name) {
        char buf[96];
        memset(buf, 0, sizeof(buf));
        if (get_name(g_hw.dev, buf, (unsigned int)sizeof(buf)) == 0) {
            trim_leading_spaces(g_hw.gpu_name, sizeof(g_hw.gpu_name), buf);
        }
    }

    fn_nvml_get_str_t get_drv = (fn_nvml_get_str_t)(uintptr_t)GetProcAddress(mod, "nvmlSystemGetDriverVersion");
    if (get_drv) {
        char buf[64];
        memset(buf, 0, sizeof(buf));
        if (get_drv(buf, (unsigned int)sizeof(buf)) == 0) {
            trim_leading_spaces(g_hw.driver_ver, sizeof(g_hw.driver_ver), buf);
        }
    }

    fn_nvml_get_int_t get_cuda = (fn_nvml_get_int_t)(uintptr_t)GetProcAddress(mod, "nvmlSystemGetCudaDriverVersion_v2");
    if (!get_cuda) {
        get_cuda = (fn_nvml_get_int_t)(uintptr_t)GetProcAddress(mod, "nvmlSystemGetCudaDriverVersion");
    }
    if (get_cuda) {
        int cv = 0;
        if (get_cuda(&cv) == 0 && cv > 0) {
            g_hw.cuda_ver_raw = (uint32_t)cv;
        }
    }

    fn_nvml_get_pci_t get_pci = (fn_nvml_get_pci_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetPciInfo_v3");
    if (!get_pci) {
        get_pci = (fn_nvml_get_pci_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetPciInfo");
    }
    if (get_pci) {
        NvmlPci pci;
        memset(&pci, 0, sizeof(pci));
        if (get_pci(g_hw.dev, &pci) == 0) {
            snprintf(g_hw.gpu_bus, sizeof(g_hw.gpu_bus), "%04x:%02x:%02x.0", pci.domain, pci.bus, pci.device);
        }
    }

    g_hw.get_util = (fn_nvml_get_util_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetUtilizationRates");
    g_hw.get_mem_v2 = (fn_nvml_get_mem_v2_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetMemoryInfo_v2");
    g_hw.get_mem = (fn_nvml_get_mem_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetMemoryInfo");
    g_hw.get_temp = (fn_nvml_get_temp_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetTemperature");
    g_hw.get_power = (fn_nvml_get_uint_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetPowerUsage");
    g_hw.get_power_lim = (fn_nvml_get_uint_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetEnforcedPowerLimit");
    g_hw.get_pcie_gen = (fn_nvml_get_uint_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetCurrPcieLinkGeneration");
    g_hw.get_pcie_gen_max = (fn_nvml_get_uint_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetMaxPcieLinkGeneration");
    g_hw.get_pcie_width = (fn_nvml_get_uint_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetCurrPcieLinkWidth");
    g_hw.get_pcie_tput = (fn_nvml_get_uarg_uint_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetPcieThroughput");
    g_hw.get_clock = (fn_nvml_get_uarg_uint_t)(uintptr_t)GetProcAddress(mod, "nvmlDeviceGetClockInfo");
    g_hw.ok = 1;
}

static uint64_t ft_to_u64(FILETIME ft) {
    return ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
}
#endif

// Samples live GPU (NVML) and host (RAM, CPU) telemetry with zero Python and zero allocations.
int32_t basalt_dl_hw_sample(BasaltHwSample *out) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
#ifdef _WIN32
    init_nvml_once();
    out->cpu_threads = g_hw.cpu_threads;
    memcpy(out->cpu_name, g_hw.cpu_name, sizeof(out->cpu_name));

    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out->ram_total = (uint64_t)ms.ullTotalPhys;
        out->ram_used = ms.ullTotalPhys >= ms.ullAvailPhys ? (uint64_t)(ms.ullTotalPhys - ms.ullAvailPhys) : 0u;
    }

    FILETIME ft_idle, ft_kern, ft_user;
    if (GetSystemTimes(&ft_idle, &ft_kern, &ft_user)) {
        uint64_t idle = ft_to_u64(ft_idle);
        uint64_t total = ft_to_u64(ft_kern) + ft_to_u64(ft_user);
        if (g_hw.has_cpu_prev && total > g_hw.prev_total) {
            uint64_t dt = total - g_hw.prev_total;
            uint64_t di = idle >= g_hw.prev_idle ? (idle - g_hw.prev_idle) : 0u;
            uint64_t busy = dt > di ? (dt - di) : 0u;
            uint64_t pct_x10 = (busy * 1000u) / dt;
            if (pct_x10 > 1000u) pct_x10 = 1000u;
            out->cpu_pct_x10 = (uint32_t)pct_x10;
        }
        g_hw.prev_idle = idle;
        g_hw.prev_total = total;
        g_hw.has_cpu_prev = 1;
    }

    if (g_hw.ok && g_hw.dev) {
        out->gpu_ok = 1u;
        out->gpu_index = 0u;
        out->cuda_ver_raw = g_hw.cuda_ver_raw;
        memcpy(out->gpu_name, g_hw.gpu_name, sizeof(out->gpu_name));
        memcpy(out->gpu_bus, g_hw.gpu_bus, sizeof(out->gpu_bus));
        memcpy(out->driver_ver, g_hw.driver_ver, sizeof(out->driver_ver));

        if (g_hw.get_util) {
            NvmlUtil u;
            memset(&u, 0, sizeof(u));
            if (g_hw.get_util(g_hw.dev, &u) == 0) {
                out->gpu_util = (uint32_t)u.gpu;
            }
        }
        int mem_ok = 0;
        if (g_hw.get_mem_v2) {
            NvmlMemV2 m2;
            memset(&m2, 0, sizeof(m2));
            m2.version = (unsigned int)sizeof(NvmlMemV2) | (2u << 24);
            if (g_hw.get_mem_v2(g_hw.dev, &m2) == 0) {
                out->gpu_mem_used = (uint64_t)m2.used;
                out->gpu_mem_total = (uint64_t)m2.total;
                mem_ok = 1;
            }
        }
        if (!mem_ok && g_hw.get_mem) {
            NvmlMem m;
            memset(&m, 0, sizeof(m));
            if (g_hw.get_mem(g_hw.dev, &m) == 0) {
                out->gpu_mem_used = (uint64_t)m.used;
                out->gpu_mem_total = (uint64_t)m.total;
            }
        }
        unsigned int v = 0u;
        if (g_hw.get_temp && g_hw.get_temp(g_hw.dev, 0u, &v) == 0) {
            out->gpu_temp = (uint32_t)v;
        }
        if (g_hw.get_power && g_hw.get_power(g_hw.dev, &v) == 0) {
            out->gpu_power_mw = (uint32_t)v;
        }
        if (g_hw.get_power_lim && g_hw.get_power_lim(g_hw.dev, &v) == 0) {
            out->gpu_power_lim_mw = (uint32_t)v;
        }
        if (g_hw.get_pcie_gen && g_hw.get_pcie_gen(g_hw.dev, &v) == 0) {
            out->pcie_gen = (uint32_t)v;
        }
        if (g_hw.get_pcie_gen_max && g_hw.get_pcie_gen_max(g_hw.dev, &v) == 0) {
            out->pcie_gen_max = (uint32_t)v;
        }
        if (g_hw.get_pcie_width && g_hw.get_pcie_width(g_hw.dev, &v) == 0) {
            out->pcie_width = (uint32_t)v;
        }
        if (g_hw.get_pcie_tput && g_hw.get_pcie_tput(g_hw.dev, 1u, &v) == 0) {
            out->pcie_rx_kb = (uint32_t)v;
        }
        if (g_hw.get_pcie_tput && g_hw.get_pcie_tput(g_hw.dev, 0u, &v) == 0) {
            out->pcie_tx_kb = (uint32_t)v;
        }
        if (g_hw.get_clock && g_hw.get_clock(g_hw.dev, 1u, &v) == 0) {
            out->gpu_sm_clock = (uint32_t)v;
        }
        if (g_hw.get_clock && g_hw.get_clock(g_hw.dev, 2u, &v) == 0) {
            out->gpu_mem_clock = (uint32_t)v;
        }
    }
    return 0;
#else
    return 0;
#endif
}
