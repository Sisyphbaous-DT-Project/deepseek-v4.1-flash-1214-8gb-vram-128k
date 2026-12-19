import ctypes as C
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

MIB = 1 << 20
CASES = ((5120, 2304), (2304, 5120))  # (K, N)
ROWS = (1, 8, 64, 512)
SOFT_S = 9.0
HARD_S = 12.0
PEAK_DELTA_GUARD = 384 * MIB
TEMP_CEILING = 75
TEMP_RISE = 10
SAMPLES = 7
SEED = 772018

U, I, P, F, Z, D = C.c_uint, C.c_int, C.c_void_p, C.c_float, C.c_size_t, C.c_uint64
Q = C.POINTER


def layout(m, k, n):
    assert min(m, k, n) > 0 and k % 16 == n % 16 == 0
    mp = (m + 15) // 16 * 16
    return mp, (n + 63) // 64, mp // 16, 2 * m * k * n, 2 * mp * k * n


def batch_reps(ms):
    return max(1, min(20, int(15.0 / max(ms, 0.001))))


def system_dll(name, loader):
    return loader(str(Path(os.environ['SystemRoot']) / 'System32' / name))


def bind(lib, name, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = I, args
    return fn


def checked(lib, name, *args):
    fn = bind(lib, name, *args)

    def call(*args):
        rc = fn(*args)
        if rc != 0:
            raise RuntimeError(f'{name}: {rc}')

    return call


class Memory(C.Structure):
    _fields_ = [(x, D) for x in ('total', 'free', 'used')]


class Stopped(RuntimeError):
    pass


def main():
    if os.name != 'nt' or C.sizeof(P) != 8:
        raise SystemExit('Needs 64-bit Windows Python')
    os.environ['CUDA_CACHE_DISABLE'] = '1'
    import numpy as np

    src = Path(__file__).resolve().with_name('wmma_gemm.ptx').read_bytes()
    ptx = C.create_string_buffer(src)
    stamp = datetime.now().astimezone()
    path = Path(__file__).resolve().with_name(f'raw_{stamp:%Y%m%d_%H%M%S_%f}.jsonl')
    driver = system_dll('nvcuda.dll', C.WinDLL)
    nvml = system_dll('nvml.dll', C.CDLL)
    cu = lambda name, *args: checked(driver, 'cu' + name, *args)
    nv = lambda name, *args: checked(nvml, 'nvml' + name, *args)
    cu('Init', U)(0)
    dev = I()
    cu('DeviceGet', Q(I), I)(C.byref(dev), 0)
    dev_name, driver_ver = C.create_string_buffer(128), I()
    cu('DeviceGetName', P, I, I)(dev_name, len(dev_name), dev)
    cu('DriverGetVersion', Q(I))(C.byref(driver_ver))
    attr = cu('DeviceGetAttribute', Q(I), I, I)

    def attribute(num):
        value = I()
        attr(C.byref(value), num, dev)
        return value.value

    cc = [attribute(75), attribute(76)]
    uid_buf = (C.c_ubyte * 16)()
    cu('DeviceGetUuid_v2', P, I)(C.byref(uid_buf), dev)
    uid = 'GPU-' + str(uuid.UUID(bytes=bytes(uid_buf)))
    ctx_create, ctx_destroy = cu('CtxCreate_v2', Q(P), U, I), cu('CtxDestroy_v2', P)
    ctx_sync = cu('CtxSynchronize')
    mem_alloc, mem_free = cu('MemAlloc_v2', Q(D), Z), cu('MemFree_v2', D)
    h2d, d2h = cu('MemcpyHtoD_v2', D, P, Z), cu('MemcpyDtoH_v2', P, D, Z)
    memset = cu('MemsetD32_v2', D, U, Z)
    mod_load = bind(driver, 'cuModuleLoadDataEx', Q(P), P, U, Q(I), Q(P))
    mod_unload = cu('ModuleUnload', P)
    mod_function = cu('ModuleGetFunction', Q(P), P, C.c_char_p)
    func_attr = cu('FuncGetAttribute', Q(I), I, P)
    kernel = cu('LaunchKernel', P, U, U, U, U, U, U, U, P, Q(P), Q(P))
    stream_init, stream_destroy = cu('StreamCreate', Q(P), U), cu('StreamDestroy_v2', P)
    stream_sync = cu('StreamSynchronize', P)
    ev_make, ev_drop, ev_record = cu('EventCreate', Q(P), U), cu('EventDestroy_v2', P), cu('EventRecord', P, P)
    ev_time = cu('EventElapsedTime', Q(F), P, P)

    temp_call = nv('DeviceGetTemperature', P, U, Q(U))
    mem_call = nv('DeviceGetMemoryInfo', P, Q(Memory))
    power_call = bind(nvml, 'nvmlDeviceGetPowerUsage', P, Q(U))
    clock_call = bind(nvml, 'nvmlDeviceGetClockInfo', P, U, Q(U))
    handle, measure, memory = P(), U(), Memory()

    def telemetry():
        temp_call(handle, 0, C.byref(measure))
        temp = measure.value
        mem_call(handle, C.byref(memory))
        mw = measure.value if power_call(handle, C.byref(measure)) == 0 else None
        clk = measure.value if clock_call(handle, 1, C.byref(measure)) == 0 else None
        return {'temp_c': temp, 'gpu_total_bytes': memory.total, 'gpu_used_bytes': memory.used,
                'gpu_free_bytes': memory.free, 'power_mw': mw, 'sm_clock_mhz': clk}

    buffers = [max(m * k * 2 for m in ROWS for k, n in CASES),
               max(k * n * 2 for k, n in CASES), max(m * n * 4 for m in ROWS for k, n in CASES)]
    assert sum(buffers) < 512 * MIB
    with ExitStack() as life:
        nv('Init_v2')()
        life.callback(nv('Shutdown'))
        nv('DeviceGetHandleByUUID', C.c_char_p, Q(P))(uid.encode(), C.byref(handle))
        package_ver = C.create_string_buffer(96)
        nv('SystemGetDriverVersion', P, U)(package_ver, len(package_ver))
        f = life.enter_context(path.open('x', encoding='utf-8', newline='\n'))

        def log(kind, **kw):
            print(json.dumps({'type': kind, **kw}, separators=(',', ':')), file=f, flush=True)

        baseline = telemetry()
        log('meta', schema=1, start=stamp.isoformat(), gpu=dev_name.value.decode(), uuid=uid,
            windows_build='.'.join(map(str, sys.getwindowsversion().platform_version)),
            python='.'.join(map(str, sys.version_info[:3])), numpy=np.__version__, cc=cc,
            driver=package_ver.value.decode(), cuda_driver_api=driver_ver.value,
            kernel='warp_wmma_fp16_fp32', ptx_sha256=hashlib.sha256(src).hexdigest(),
            matrix_layout='A[M,K] row-major, B[K,N] column-major, C[M,N] row-major',
            cases_kn=CASES, rows=ROWS, buffers_abc_bytes=buffers,
            samples=SAMPLES, warmup_launches=2, seed=SEED, baseline=baseline,
            soft_s=SOFT_S, watchdog_s=HARD_S, gpu_delta_guard_bytes=PEAK_DELTA_GUARD,
            thermal_stop_c=TEMP_CEILING, thermal_rise_c=TEMP_RISE)
        print(path, flush=True)
        peak_temp, peak_used = baseline['temp_c'], baseline['gpu_used_bytes']
        done = launches = 0
        event_ms_total = wall_ns_total = 0
        begin = time.perf_counter()
        watchdog = threading.Timer(HARD_S, os._exit, args=(124,))
        watchdog.daemon = True
        watchdog.start()

        def guard(stage):
            nonlocal peak_used, peak_temp
            t = telemetry()
            elapsed = time.perf_counter() - begin
            peak_used = max(peak_used, t['gpu_used_bytes'])
            peak_temp = max(peak_temp, t['temp_c'])
            reason = None
            if not (0 < t['temp_c'] < TEMP_CEILING) or t['temp_c'] - baseline['temp_c'] >= TEMP_RISE:
                reason = 'temperature_limit'
            elif elapsed >= SOFT_S:
                reason = 'time_limit'
            elif t['gpu_used_bytes'] - baseline['gpu_used_bytes'] >= PEAK_DELTA_GUARD or t['gpu_free_bytes'] < 768 * MIB:
                reason = 'device_memory_pressure'
            if reason:
                log('guard', stage=stage, reason=reason, telemetry=t, elapsed_s=elapsed)
                raise Stopped(reason)
            return t

        status, detail = 'ok', None
        try:
            guard('before_context')
            with ExitStack() as allocations:
                ctx, mod, fn, stream, start_ev, stop_ev = (P() for _ in range(6))
                ctx_create(C.byref(ctx), 0, dev)
                allocations.callback(ctx_destroy, ctx)
                guard('after_context')
                err = C.create_string_buffer(4096)
                jit_start = time.perf_counter()
                rc = mod_load(C.byref(mod), ptx, 2, (I * 2)(5, 6), (P * 2)(C.addressof(err), len(err)))
                log('jit', rc=rc, wall_s=time.perf_counter() - jit_start, error=err.value.decode(errors='replace'))
                if rc:
                    raise RuntimeError(f'cuModuleLoadDataEx: {rc}: {err.value!r}')
                allocations.callback(mod_unload, mod)
                mod_function(C.byref(fn), mod, b'gemm')
                reg_count = I()
                func_attr(C.byref(reg_count), 4, fn)
                log('kernel', registers_per_thread=reg_count.value, block_threads=128, wmma_tile=[16, 16, 16])
                ptr = []
                for sz in buffers:
                    v = D()
                    mem_alloc(C.byref(v), sz)
                    ptr.append(v)
                    allocations.callback(mem_free, v)
                    guard('allocated_buffer')
                stream_init(C.byref(stream), 1)
                allocations.callback(stream_destroy, stream)
                for ev in (start_ev, stop_ev):
                    ev_make(C.byref(ev), 0)
                    allocations.callback(ev_drop, ev)
                ev_ms = F()
                rng = np.random.default_rng(SEED)
                scale = np.float16(0.125)
                for k, n in CASES:
                    b = rng.integers(-4, 5, size=(n, k), dtype=np.int8).astype(np.float16)
                    b *= scale
                    h2d(ptr[1], b.ctypes.data, b.nbytes)
                    ctx_sync()
                    for m in ROWS:
                        guard('before_case')
                        mp, gx, gy, useful, issued = layout(m, k, n)
                        case = {'m': m, 'k': k, 'n': n, 'm_padded': mp, 'grid': [gx, gy],
                                'useful_flops_per_launch': useful, 'padded_flops_per_launch': issued}
                        a = np.zeros((mp, k), dtype=np.float16)
                        a[:m] = rng.integers(-4, 5, size=(m, k), dtype=np.int8).astype(np.float16) * scale
                        c = np.empty((mp, n), dtype=np.float32)
                        h2d(ptr[0], a.ctypes.data, a.nbytes)
                        memset(ptr[2], 0x7fc00000, c.size)
                        ctx_sync()
                        ak, an = U(k), U(n)
                        params = (P * 5)(*(C.addressof(x) for x in (*ptr, ak, an)))

                        def measure_batch(phase, index, wanted):
                            nonlocal event_ms_total, wall_ns_total, launches
                            tpre = guard(phase)
                            start_ns = time.perf_counter_ns()
                            ev_record(start_ev, stream)
                            sent = 0
                            for _ in range(wanted):
                                if time.perf_counter() - begin >= SOFT_S:
                                    break
                                kernel(fn, gx, gy, 1, 128, 1, 1, 0, stream, params, None)
                                sent += 1
                            ev_record(stop_ev, stream)
                            stream_sync(stream)
                            ns = time.perf_counter_ns() - start_ns
                            ev_time(C.byref(ev_ms), start_ev, stop_ev)
                            ms = ev_ms.value
                            launches += sent
                            event_ms_total += ms
                            wall_ns_total += ns
                            log('batch', **case, phase=phase, index=index, launches=sent,
                                wall_ns=ns, event_ms=ms, telemetry_before=tpre)
                            guard('after_' + phase)
                            if sent != wanted:
                                raise Stopped('time_limit_in_batch')
                            if ms <= 0:
                                raise RuntimeError('Invalid event duration')
                            return ms

                        measure_batch('warmup', 0, 2)
                        pilot = measure_batch('pilot', 0, 1)
                        repeats = batch_reps(pilot)
                        for i in range(1, SAMPLES + 1):
                            measure_batch('sample', i, repeats)
                        d2h(c.ctypes.data, ptr[2], c.nbytes)
                        coords = {(0, 0), (m - 1, n - 1), (m - 1, 0), (0, n - 1), (m // 2, n // 2)}
                        while len(coords) < 32:
                            coords.add((int(rng.integers(m)), int(rng.integers(n))))
                        points = []
                        for i, j in sorted(coords):
                            expect = float(np.sum(a[i].astype(np.float32) * b[j].astype(np.float32), dtype=np.float32))
                            got = float(c[i, j])
                            points.append([i, j, expect, got if np.isfinite(got) else None])
                        padded_zero = bool(np.all(c[m:] == 0))
                        finite = bool(np.isfinite(c).all())
                        ok = padded_zero and finite and all(x[2] == x[3] for x in points)
                        log('check', **case, points_ij_expected_actual=points, finite=finite,
                            padding_zero=padded_zero, passed=ok)
                        if not ok:
                            raise RuntimeError(f'Wrong results for m={m} k={k} n={n}')
                        done += 1
                    del b
            guard('after_cleanup')
        except Stopped as exc:
            status, detail = 'stopped', str(exc)
        except Exception as exc:
            status, detail = 'error', repr(exc)
        finally:
            elapsed = time.perf_counter() - begin
            watchdog.cancel()
            log('end', status=status, detail=detail, completed_cases=done, launches=launches,
                event_ms_total=event_ms_total, wall_ns_total=wall_ns_total,
                guarded_window_s=elapsed, peak_temp_c=peak_temp, peak_global_gpu_used_bytes=peak_used)
            print(f'{status}: {detail or "complete"}; {done} shapes / {launches} launches; '
                  f'{elapsed:.3f} s total; peak {peak_temp} C', flush=True)
    return 0 if status == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
