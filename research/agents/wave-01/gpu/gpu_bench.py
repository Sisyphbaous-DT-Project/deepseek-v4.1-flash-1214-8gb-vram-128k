import ctypes as C
import json
import os
import random
import sys
import threading
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

MiB = 1 << 20
BUF = 24 * MiB
SIZES = (4096, 65536, MiB, 8 * MiB, 16 * MiB, BUF)
MODES = (
    'h2d_page_sync', 'h2d_pin_sync', 'h2d_pin_async',
    'd2h_page_sync', 'd2h_pin_sync', 'd2h_pin_async', 'd2d_async',
)
SAMPLES = 5
SOFT_S = 11.0
HARD_S = 17.0
HOST_TRIP_BYTES = 384 * MiB
VRAM_TRIP_DELTA_BYTES = 384 * MiB
SEED = 71326

U = C.c_uint
U64 = C.c_uint64
I = C.c_int
P = C.c_void_p
Z = C.c_size_t
F = C.c_float
Q = C.POINTER


def batch_reps(mode, size):
    return min(128, 256 * MiB // size) if mode == 'd2d_async' else min(64, BUF // size)


def traffic_bytes(mode, size, calls):
    n = size * calls
    return (n, 0, 2 * n) if mode == 'd2d_async' else (n, n, n)


def guard_reason(temp, baseline, elapsed, host, free):
    if not 0 < temp < 125 or temp >= 75 or temp - baseline >= 10:
        return 'temperature_limit'
    if elapsed >= SOFT_S:
        return 'soft_time_limit'
    if host >= HOST_TRIP_BYTES:
        return 'host_limit'
    if free < 768 * MiB:
        return 'device_pressure'
    return None


def windows_build():
    return '.'.join(map(str, sys.getwindowsversion().platform_version))


def dll(name, loader):
    return loader(str(Path(os.environ['SystemRoot']) / 'System32' / name))


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def checked(lib, name, *args):
    fn = bind(lib, name, I, *args)

    def call(*values):
        rc = fn(*values)
        if rc:
            raise RuntimeError(f'{name} returned {rc}')

    return call


class NvMem(C.Structure):
    _fields_ = [(k, U64) for k in ('total', 'free', 'used')]


class ProcessMem(C.Structure):
    _fields_ = [('cb', U), ('faults', U)] + [(k, Z) for k in (
        'peak_ws', 'ws', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged',
        'commit', 'peak_commit', 'private',
    )]


class RunStop(RuntimeError):
    pass


def main():
    if os.name != 'nt' or C.sizeof(P) != 8:
        raise SystemExit('64-bit Windows Python is required')
    started = datetime.now().astimezone()
    path = Path(__file__).resolve().with_name(f'raw_{started:%Y%m%d_%H%M%S_%f}.jsonl')
    cuda = dll('nvcuda.dll', C.WinDLL)
    nvml = dll('nvml.dll', C.CDLL)
    k32 = dll('kernel32.dll', C.WinDLL)
    psapi = dll('psapi.dll', C.WinDLL)
    proc = bind(k32, 'GetCurrentProcess', P)()
    process_memory = bind(psapi, 'GetProcessMemoryInfo', I, P, Q(ProcessMem), U)
    pm = ProcessMem()
    pm.cb = C.sizeof(pm)

    def host_mem():
        if not process_memory(proc, C.byref(pm), pm.cb):
            raise RuntimeError('GetProcessMemoryInfo failed')
        return {'host_ws_bytes': pm.ws, 'host_peak_ws_bytes': pm.peak_ws,
                'host_private_bytes': pm.private, 'host_peak_commit_bytes': pm.peak_commit}

    def cu(name, *args):
        return checked(cuda, 'cu' + name, *args)

    cu('Init', U)(0)
    dev = I()
    cu('DeviceGet', Q(I), I)(C.byref(dev), 0)
    uid_raw = (C.c_ubyte * 16)()
    cu('DeviceGetUuid_v2', Q(type(uid_raw)), I)(C.byref(uid_raw), dev)
    uid = 'GPU-' + str(uuid.UUID(bytes=bytes(uid_raw)))
    name, ver = C.create_string_buffer(128), I()
    cu('DeviceGetName', P, I, I)(name, len(name), dev)
    cu('DriverGetVersion', Q(I))(C.byref(ver))
    ctx_create, ctx_destroy, ctx_sync = cu('CtxCreate_v2', Q(P), U, I), cu('CtxDestroy_v2', P), cu('CtxSynchronize')
    alloc, free = cu('MemAlloc_v2', Q(U64), Z), cu('MemFree_v2', U64)
    alloc_host, free_host = cu('MemAllocHost_v2', Q(P), Z), cu('MemFreeHost', P)
    h2d, d2h = cu('MemcpyHtoD_v2', U64, P, Z), cu('MemcpyDtoH_v2', P, U64, Z)
    h2da, d2ha = cu('MemcpyHtoDAsync_v2', U64, P, Z, P), cu('MemcpyDtoHAsync_v2', P, U64, Z, P)
    d2da = cu('MemcpyDtoDAsync_v2', U64, U64, Z, P)
    memset_d = cu('MemsetD8_v2', U64, C.c_ubyte, Z)
    stream_create, stream_destroy = cu('StreamCreate', Q(P), U), cu('StreamDestroy_v2', P)
    stream_sync = cu('StreamSynchronize', P)
    event_create, event_destroy = cu('EventCreate', Q(P), U), cu('EventDestroy_v2', P)
    event_record, event_elapsed = cu('EventRecord', P, P), cu('EventElapsedTime', Q(F), P, P)

    nv_init, nv_shutdown = checked(nvml, 'nvmlInit_v2'), checked(nvml, 'nvmlShutdown')
    nv_handle = checked(nvml, 'nvmlDeviceGetHandleByUUID', C.c_char_p, Q(P))
    nv_temp = checked(nvml, 'nvmlDeviceGetTemperature', P, U, Q(U))
    nv_mem = checked(nvml, 'nvmlDeviceGetMemoryInfo', P, Q(NvMem))
    nvmeasures = {}
    for key, api in {
        'power_mw': 'PowerUsage', 'pstate': 'PerformanceState',
        'pcie_gen': 'CurrPcieLinkGeneration', 'pcie_width': 'CurrPcieLinkWidth',
        'pcie_max_gen': 'MaxPcieLinkGeneration', 'pcie_max_width': 'MaxPcieLinkWidth',
    }.items():
        try:
            nvmeasures[key] = bind(nvml, 'nvmlDeviceGet' + api, I, P, Q(U))
        except AttributeError:
            pass
    nv = P()
    t = U()
    vm = NvMem()
    optional_value = U()

    def telemetry():
        nv_temp(nv, 0, C.byref(t))
        nv_mem(nv, C.byref(vm))
        out = {'temp_c': t.value, 'gpu_total_bytes': vm.total, 'gpu_used_bytes': vm.used,
               'gpu_free_bytes': vm.free, **host_mem()}
        for k, fn in nvmeasures.items():
            out[k] = optional_value.value if fn(nv, C.byref(optional_value)) == 0 else None
        return out

    with ExitStack() as life:
        nv_init()
        life.callback(nv_shutdown)
        nv_handle(uid.encode('ascii'), C.byref(nv))
        vers = C.create_string_buffer(96)
        checked(nvml, 'nvmlSystemGetDriverVersion', P, U)(vers, len(vers))
        f = life.enter_context(path.open('x', encoding='utf-8', newline='\n'))
        base = telemetry()

        def line(kind, **values):
            print(json.dumps({'type': kind, **values}, separators=(',', ':')), file=f, flush=True)

        line('meta', schema=1, started=started.isoformat(), gpu_name=name.value.decode('utf-8'),
             uuid=uid, cuda_driver_api=ver.value, nvidia_driver=vers.value.decode('ascii'),
             windows=windows_build(), python='.'.join(map(str, sys.version_info[:3])),
             sizes_bytes=SIZES, modes=MODES, sample_batches=SAMPLES, warmup_batches=1, seed=SEED,
             explicit_vram_bytes=2 * BUF, explicit_host_buffer_bytes=2 * BUF,
             peak_host_guard_bytes=HOST_TRIP_BYTES, gpu_global_delta_guard_bytes=VRAM_TRIP_DELTA_BYTES,
             min_gpu_free_bytes=768 * MiB, soft_seconds=SOFT_S, watchdog_seconds=HARD_S,
             temp_abs_stop_c=75, temp_rise_stop_c=10, baseline=base)
        print(path, flush=True)
        wall_sum_ns = 0
        event_sum_ms = 0.0
        batches = valid_cases = 0
        t0 = time.perf_counter()
        watchdog = threading.Timer(HARD_S, os._exit, args=(124,))
        watchdog.daemon = True
        watchdog.start()
        status = 'ok'
        detail = None
        max_temp_seen = base['temp_c']
        max_gpu_used_seen = base['gpu_used_bytes']
        max_host_seen = max(base['host_peak_commit_bytes'], base['host_peak_ws_bytes'])

        def guard():
            nonlocal max_temp_seen, max_gpu_used_seen, max_host_seen
            data = telemetry()
            elapsed = time.perf_counter() - t0
            host = max(data['host_peak_commit_bytes'], data['host_peak_ws_bytes'])
            max_temp_seen = max(max_temp_seen, data['temp_c'])
            max_gpu_used_seen = max(max_gpu_used_seen, data['gpu_used_bytes'])
            max_host_seen = max(max_host_seen, host)
            reason = guard_reason(data['temp_c'], base['temp_c'], elapsed, host, data['gpu_free_bytes'])
            if reason is None and data['gpu_used_bytes'] - base['gpu_used_bytes'] >= VRAM_TRIP_DELTA_BYTES:
                reason = 'gpu_global_delta_limit'
            if reason:
                line('guard_trip', reason=reason, elapsed_s=elapsed, **data)
                raise RunStop(reason)
            return data, elapsed

        try:
            guard()
            with ExitStack() as resources:
                ctx, stream, pin = P(), P(), P()
                src, dst = U64(), U64()
                ev_start, ev_end = P(), P()
                ctx_create(C.byref(ctx), 0, dev)
                resources.callback(ctx_destroy, ctx)
                guard()
                for ptr in (src, dst):
                    alloc(C.byref(ptr), BUF)
                    resources.callback(free, ptr)
                    guard()
                alloc_host(C.byref(pin), BUF)
                resources.callback(free_host, pin)
                guard()
                page = C.create_string_buffer(BUF)
                page_addr = C.addressof(page)
                guard()
                rng = random.Random(SEED)
                for offset in range(0, BUF, MiB):
                    block = rng.randbytes(MiB)
                    C.memmove(page_addr + offset, block, MiB)
                    C.memmove(pin.value + offset, block, MiB)
                del block
                guard()
                h2d(src, pin, BUF)
                ctx_sync()
                stream_create(C.byref(stream), 1)
                resources.callback(stream_destroy, stream)
                for ev in (ev_start, ev_end):
                    event_create(C.byref(ev), 0)
                    resources.callback(event_destroy, ev)
                probe = C.create_string_buffer(32)
                ems = F()
                mode_rng = random.Random(SEED + 1)
                for size in SIZES:
                    ordered = list(MODES)
                    mode_rng.shuffle(ordered)
                    for mode in ordered:
                        guard()
                        direction, kind, api = mode.split('_') if mode != 'd2d_async' else ('d2d', 'device', 'async')
                        addr = page_addr if kind == 'page' else pin.value
                        probes = (0, size // 2, size - len(probe))
                        expected = [C.string_at(page_addr + off, len(probe)) for off in probes]
                        if direction == 'd2h':
                            for off in probes:
                                C.memset(addr + off, 0, len(probe))
                        else:
                            for off in probes:
                                memset_d(dst.value + off, 0, len(probe))
                            ctx_sync()
                        if direction == 'h2d':
                            fn, args = (h2da, (dst, addr, size, stream)) if api == 'async' else (h2d, (dst, addr, size))
                        elif direction == 'd2h':
                            fn, args = (d2ha, (addr, src, size, stream)) if api == 'async' else (d2h, (addr, src, size))
                        else:
                            fn, args = d2da, (dst, src, size, stream)
                        reps = batch_reps(mode, size)
                        payload, pci, dev_traffic = traffic_bytes(mode, size, reps)
                        for trial in range(SAMPLES + 1):
                            pre, elapsed = guard()
                            wait = time.perf_counter_ns()
                            if api == 'async':
                                event_record(ev_start, stream)
                            issued = 0
                            for _ in range(reps):
                                if time.perf_counter() - t0 >= SOFT_S:
                                    break
                                fn(*args)
                                issued += 1
                            if api == 'async':
                                event_record(ev_end, stream)
                                stream_sync(stream)
                            else:
                                ctx_sync()
                            wall_ns = time.perf_counter_ns() - wait
                            if issued != reps:
                                line('partial_batch', mode=mode, size_bytes=size, copies=issued, wall_ns=wall_ns)
                                raise RunStop('soft_time_limit_mid_batch')
                            event_ms = None
                            if api == 'async':
                                event_elapsed(C.byref(ems), ev_start, ev_end)
                                event_ms = ems.value
                                event_sum_ms += event_ms
                            wall_sum_ns += wall_ns
                            batches += 1
                            line('batch', mode=mode, direction=direction, host_memory=kind, api=api,
                                 phase='warmup' if trial == 0 else 'sample', trial=trial, size_bytes=size,
                                 copies=reps, payload_bytes=payload, pcie_payload_bytes=pci,
                                 vram_logical_rw_bytes=dev_traffic, wall_ns=wall_ns, event_ms=event_ms,
                                 elapsed_before_s=elapsed, telemetry_before=pre)
                        guard()
                        for off, want in zip(probes, expected):
                            if direction == 'd2h':
                                actual = C.string_at(addr + off, len(probe))
                            else:
                                d2h(probe, dst.value + off, len(probe))
                                actual = probe.raw
                            if want != actual:
                                raise RuntimeError(f'copy check mismatch: {mode} size={size} offset={off}')
                        valid_cases += 1
                        line('case_check', mode=mode, size_bytes=size, checked_offsets=probes,
                             bytes_per_probe=len(probe), passed=True)
                guard()
        except RunStop as exc:
            status, detail = 'stopped', str(exc)
        except Exception as exc:
            status, detail = 'error', repr(exc)
        finally:
            elapsed = time.perf_counter() - t0
            watchdog.cancel()
            try:
                after = telemetry()
                max_temp_seen = max(max_temp_seen, after['temp_c'])
                max_gpu_used_seen = max(max_gpu_used_seen, after['gpu_used_bytes'])
                max_host_seen = max(max_host_seen, after['host_peak_commit_bytes'], after['host_peak_ws_bytes'])
                if status == 'ok':
                    reason = guard_reason(after['temp_c'], base['temp_c'], elapsed, max_host_seen, after['gpu_free_bytes'])
                    if reason:
                        status, detail = 'stopped', reason
            except Exception as exc:
                after = {'error': repr(exc)}
                if status == 'ok':
                    status, detail = 'error', 'post-run telemetry unavailable'
            line('end', status=status, detail=detail, guarded_window_s=elapsed, completed_batches=batches,
                 checked_cases=valid_cases, batch_wall_sum_ns=wall_sum_ns, batch_event_sum_ms=event_sum_ms,
                 max_temp_c=max_temp_seen, max_observed_gpu_used_bytes=max_gpu_used_seen,
                 max_observed_host_peak_bytes=max_host_seen, telemetry_after=after)
            print(f'{status}: {detail or "complete"}; {valid_cases} cases, {batches} batches; '
                  f'guarded window {elapsed:.3f}s; peak {max_temp_seen} C', flush=True)
    return 0 if status == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
