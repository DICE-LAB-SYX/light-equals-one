from enum import IntEnum

class LaunchArrayAccessMode(IntEnum):
    RELAXED = 0
    CHECKED = 1
    STRICT = 2

class DeterministicMode(IntEnum):
    NOT_GUARANTEED = 0
    RUN_TO_RUN = 1
    GPU_TO_GPU = 2

version: str
launch_array_access_mode: LaunchArrayAccessMode
verify_fp: bool
verify_cuda: bool
print_launches: bool
mode: str
optimization_level: int | None
verbose_warnings: bool
log_level: int
# older releases read it; 1.20 takes it and does nothing with it (log_level is what counts)
quiet: bool
cache_kernels: bool
kernel_cache_dir: str | None
cuda_output: str | None
lineinfo: bool
enable_backward: bool
enable_mempools_at_init: bool
track_memory: bool
max_unroll: int
deterministic: DeterministicMode
