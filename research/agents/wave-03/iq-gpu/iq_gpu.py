import ctypes as C
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
HEADER = HERE.parents[1] / 'wave-01/deploy/source/engine/ggml/src/ggml-common.h'
N, K, EXPERTS = 5120, 2304, 32
NB, BLOCK = K // 256, 50
EXPERT_BYTES = N * NB * BLOCK
MIB = 1 << 20
SOFT, HARD = 8.5, 11.5
SAMPLES = 7
SEED = 7643382

I, U, P, Z, D, F = C.c_int, C.c_uint, C.c_void_p, C.c_size_t, C.c_uint64, C.c_float
Q = C.POINTER


def physical_bytes(elems):
    return elems * BLOCK / 256


def read_grid():
    raw = HEADER.read_bytes()
    table = re.search(rb'GGML_TABLE_BEGIN\(uint64_t, iq1s_grid, NGRID_IQ1S\)(.*?)GGML_TABLE_END\(\)', raw, re.S).group(1)
    words = [int(x, 16) for x in re.findall(rb'0x[0-9a-fA-F]+', table)]
    assert len(words) == 2048
    grid = np.array(words, dtype='<u8').view(np.int8).reshape(2048, 8)
    assert set(grid.flat) == {-1, 0, 1}
    return grid, hashlib.sha256(raw).hexdigest()


def weights(expert):
    rng = np.random.default_rng(SEED + expert)
    w = rng.integers(0, 256, (N, NB, BLOCK), dtype=np.uint8)
    scale = rng.integers(1, 9, (N, NB), dtype=np.uint8).astype('<f2')
    scale *= np.float16(1 / 64)
    w[..., :2] = scale.view(np.uint8).reshape(N, NB, 2)
    return w


def reference(w, x, grid):
    nr, nb, _ = w.shape
    d = np.ascontiguousarray(w[..., :2]).view('<f2').reshape(nr, nb, 1).astype(np.float64)
    qh = np.ascontiguousarray(w[..., 34:]).view('<u2').reshape(nr, nb, 8)
    qs = w[..., 2:34].reshape(nr, nb, 8, 4).astype(np.uint16)
    idx = qs | (((qh[..., None] >> np.array([0, 3, 6, 9], dtype=np.uint16)) & 7) << 8)
    odd = 2 * ((qh >> 12) & 7) + 1
    delta = np.where(qh & 0x8000, -0.125, 0.125)
    dense = ((d * odd)[..., None, None] * (grid[idx] + delta[..., None, None])).reshape(nr, -1)
    return np.sum(x[:, None, :] * dense[None, :, :], axis=-1, dtype=np.float64)


def ptx_source():
    prefix = '.version 7.0\n.target sm_80\n.address_size 64\n'
    body = '''
.visible .entry dot_M(.param .u64 W, .param .u64 A, .param .u64 G, .param .u64 Y)
.maxntid 128, 1, 1
{
    .reg .b64 %w, %a, %g, %y, %pqs, %pqh, %pa, %pg, %tmp;
    .reg .u32 %thread, %lane, %row, %expert, %s, %t, %j, %q, %h, %idx, %i, %out;
    .reg .b32 %g0, %g1, %a0, %a1, %v;
    .reg .s32 %sum;
    .reg .b16 %d;
    .reg .f32 %scale, %f, %mul, %other, %acc<M>;
    .reg .pred %pred;
    ld.param.u64 %w, [W];
    ld.param.u64 %a, [A];
    ld.param.u64 %g, [G];
    ld.param.u64 %y, [Y];
    mov.u32 %thread, %tid.x;
    and.b32 %lane, %thread, 31;
    shr.u32 %row, %thread, 5;
    mov.u32 %t, %ctaid.x;
    mad.lo.u32 %row, %t, 4, %row;
    mov.u32 %expert, %ctaid.y;
    mul.lo.u32 %t, %expert, 2304000;
    mad.lo.u32 %t, %row, 450, %t;
    cvt.u64.u32 %tmp, %t;
    add.u64 %w, %w, %tmp;
    add.u64 %pqs, %w, 2;
    cvt.u64.u32 %tmp, %lane;
    add.u64 %pqs, %pqs, %tmp;
    shr.u32 %t, %lane, 2;
    shl.b32 %t, %t, 1;
    cvt.u64.u32 %tmp, %t;
    add.u64 %pqh, %w, 34;
    add.u64 %pqh, %pqh, %tmp;
    and.b32 %s, %lane, 3;
    mul.lo.u32 %s, %s, 3;
    shl.b32 %t, %lane, 3;
    cvt.u64.u32 %tmp, %t;
    add.u64 %pa, %a, %tmp;
    mov.u32 %j, 0;
INIT
LOOP:
    ld.global.ca.u8 %q, [%pqs];
    ld.global.ca.u16 %h, [%pqh];
    ld.global.ca.b16 %d, [%w];
    bfe.u32 %idx, %h, %s, 3;
    shl.b32 %idx, %idx, 8;
    or.b32 %idx, %idx, %q;
    and.b32 %t, %h, 32768;
    shr.u32 %t, %t, 4;
    or.b32 %idx, %idx, %t;
    mul.wide.u32 %tmp, %idx, 8;
    add.u64 %pg, %g, %tmp;
    ld.global.ca.v2.b32 {%g0, %g1}, [%pg];
    bfe.u32 %i, %h, 12, 3;
    mad.lo.u32 %i, %i, 2, 1;
    cvt.rn.f32.u32 %f, %i;
    cvt.f32.f16 %scale, %d;
    mul.f32 %scale, %scale, %f;
    mul.f32 %scale, %scale, 0f3e000000;
INNER
    add.u64 %w, %w, 50;
    add.u64 %pqs, %pqs, 50;
    add.u64 %pqh, %pqh, 50;
    add.u64 %pa, %pa, 256;
    add.u32 %j, %j, 1;
    setp.lt.u32 %pred, %j, 9;
    @%pred bra LOOP;
REDUCE
    setp.ne.u32 %pred, %lane, 0;
    @%pred bra FINISH;
    mad.lo.u32 %out, %expert, OUTSTRIDE, %row;
    mul.wide.u32 %tmp, %out, 4;
    add.u64 %y, %y, %tmp;
STORE
FINISH:
    ret;
}
'''
    for m in (1, 8):
        init = '\n'.join(f'    mov.f32 %acc{i}, 0f00000000;' for i in range(m))
        inner = '\n'.join(f'''    ld.global.ca.v2.b32 {{%a0, %a1}}, [%pa+{i*K}];
    dp4a.s32.s32 %sum, %g0, %a0, 0;
    dp4a.s32.s32 %sum, %g1, %a1, %sum;
    cvt.rn.f32.s32 %mul, %sum;
    fma.rn.f32 %acc{i}, %mul, %scale, %acc{i};''' for i in range(m))
        reduce = '\n'.join(f'''    mov.b32 %v, %acc{i};
    shfl.sync.bfly.b32 %v, %v, {step}, 31, -1;
    mov.b32 %other, %v;
    add.f32 %acc{i}, %acc{i}, %other;''' for step in (16, 8, 4, 2, 1) for i in range(m))
        store = '\n'.join(f'    st.global.f32 [%y+{4*i*N}], %acc{i};' for i in range(m))
        prefix += (body.replace('dot_M', f'dot_{m}').replace('<M>', f'<{m}>')
                   .replace('INIT', init).replace('INNER', inner).replace('REDUCE', reduce)
                   .replace('STORE', store).replace('OUTSTRIDE', str(m*N)))
    return prefix


def bind(lib, name, *args, result=I):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f


def checked(lib, name, *args):
    f = bind(lib, name, *args)

    def call(*values):
        rc = f(*values)
        if rc:
            raise RuntimeError(f'{name}: {rc}')

    return call


class DevMem(C.Structure):
    _fields_ = [(k, D) for k in ('total', 'free', 'used')]


class ProcMem(C.Structure):
    _fields_ = [('cb', U), ('faults', U)] + [(k, Z) for k in (
        'peak_ws', 'ws', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged',
        'commit', 'peak_commit', 'private')]


def cpu_probe(system_times):
    x = D(), D(), D()
    if not system_times(*(C.byref(v) for v in x)):
        raise RuntimeError('GetSystemTimes failed')
    return [v.value for v in x]


def busy(a, b):
    idle, kernel, user = (x - y for x, y in zip(b, a))
    return 1 - idle / (kernel + user) if kernel + user else None


def cpu_quiet(root, system_times):
    code = r'''
    $ErrorActionPreference = 'Stop'
    $before = @{}; Get-Process | ForEach-Object { $before[$_.Id] = $_.CPU }
    $w = [Diagnostics.Stopwatch]::StartNew(); Start-Sleep -Milliseconds 1250
    $cs = @(Get-Process | ForEach-Object {
        if ($before.ContainsKey($_.Id) -and $_.CPU -ne $null -and $before[$_.Id] -ne $null) {
            $delta = [double]($_.CPU - $before[$_.Id]); if ($delta -gt 0) {
                [pscustomobject]@{name=$_.ProcessName;pid=$_.Id;core_s=$delta}
            }
        }
    } | Sort-Object -Property core_s -Descending | Select-Object -First 12)
    $elapsed = $w.Elapsed.TotalSeconds
    $names = '^(prime95|y-cruncher|linpack|stress-ng|cpustres|occt|diskspd|llama-bench|cpu-bench)(\.exe)?$'
    $markers = '(?i)(cpu[-_]?bench[^ ]*\.(py|exe)|llama-bench\.exe|test[-_]cpu[^ ]*\.py|stress-ng|linpack\.exe|gemm_bench\.py)'
    $tests = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match $names -or (($_.Name -match '^(python|py|cmd|bash|llama)[^\\]*\.exe$') -and $_.CommandLine -match $markers)
    } | Select-Object ProcessId,Name)
    [pscustomobject]@{elapsed_s=$elapsed;top=$cs;benchmark_markers=$tests} | ConvertTo-Json -Compress -Depth 4
'''
    start = cpu_probe(system_times)
    result = subprocess.run([str(root / 'WindowsPowerShell/v1.0/powershell.exe'), '-NoProfile', '-NonInteractive', '-Command', code],
                            check=True, capture_output=True, timeout=8, cwd=HERE)
    out = json.loads(result.stdout)
    out['busy_fraction'] = busy(start, cpu_probe(system_times))
    out['foreign_active_python'] = [x for x in out['top'] if x['pid'] != os.getpid() and x['name'].lower().startswith(('python', 'pypy'))
                                    and x['core_s'] > 0.20 * out['elapsed_s']]
    out['quiet'] = not out['benchmark_markers'] and not out['foreign_active_python'] and out['busy_fraction'] < 0.25
    return out


def main():
    if os.name != 'nt' or C.sizeof(P) != 8:
        raise SystemExit('Needs 64-bit Windows Python')
    os.environ['CUDA_CACHE_DISABLE'] = '1'
    grid, header_sha = read_grid()
    table = np.concatenate((8 * grid + 1, 8 * grid - 1))
    ptx_bytes = ptx_source().encode('ascii')
    ptx_path = HERE / 'iq1s_dp4a.ptx'
    if ptx_path.exists():
        if ptx_path.read_bytes() != ptx_bytes:
            raise RuntimeError('PTX does not match generator')
    else:
        with ptx_path.open('xb') as f:
            f.write(ptx_bytes)
    ptx = C.create_string_buffer(ptx_bytes)
    root = Path(os.environ['SystemRoot']) / 'System32'
    kern, psapi = (C.WinDLL(str(root / name)) for name in ('kernel32.dll', 'psapi.dll'))
    get_process = bind(kern, 'GetCurrentProcess', result=P)
    system_times = bind(kern, 'GetSystemTimes', Q(D), Q(D), Q(D))
    get_mem = bind(psapi, 'GetProcessMemoryInfo', P, Q(ProcMem), U)
    pm = ProcMem()
    pm.cb = C.sizeof(pm)
    process = get_process()
    stamp = datetime.now().astimezone()
    path = HERE / f'raw_{stamp:%Y%m%d_%H%M%S_%f}.jsonl'
    print(path, flush=True)
    with path.open('x', encoding='utf-8', newline='\n') as f, ExitStack() as life:
        def log(kind, **kw):
            print(json.dumps({'type': kind, **kw}, separators=(',', ':')), file=f, flush=True)

        for attempt in range(1, 5):
            cpu = cpu_quiet(root, system_times)
            log('cpu_preflight', attempt=attempt, **cpu)
            if cpu['quiet']:
                break
            if attempt < 4:
                time.sleep(1.5)
        if not cpu['quiet']:
            log('end', status='stopped', detail='cpu_overlap_preflight', guarded_s=0)
            print('Stopped: CPU preflight not quiet', flush=True)
            return 2
        driver, nvml = C.WinDLL(str(root / 'nvcuda.dll')), C.CDLL(str(root / 'nvml.dll'))
        cu = lambda name, *args: checked(driver, 'cu' + name, *args)
        nv = lambda name, *args: checked(nvml, 'nvml' + name, *args)
        nv('Init_v2')()
        life.callback(nv('Shutdown'))
        cu('Init', U)(0)
        dev, drv = I(), I()
        uid, gpu, version = (C.c_ubyte * 16)(), C.create_string_buffer(120), C.create_string_buffer(96)
        cu('DeviceGet', Q(I), I)(C.byref(dev), 0)
        cu('DeviceGetUuid_v2', P, I)(C.byref(uid), dev)
        cu('DeviceGetName', P, I, I)(gpu, len(gpu), dev)
        cu('DriverGetVersion', Q(I))(C.byref(drv))
        nv('SystemGetDriverVersion', P, U)(version, len(version))
        gpu_uuid = 'GPU-' + str(uuid.UUID(bytes=bytes(uid)))
        handle, u, dm = P(), U(), DevMem()
        nv('DeviceGetHandleByUUID', C.c_char_p, Q(P))(gpu_uuid.encode(), C.byref(handle))
        temperature = nv('DeviceGetTemperature', P, U, Q(U))
        gpu_mem = nv('DeviceGetMemoryInfo', P, Q(DevMem))
        power = bind(nvml, 'nvmlDeviceGetPowerUsage', P, Q(U))

        def sense():
            temperature(handle, 0, C.byref(u))
            t = u.value
            gpu_mem(handle, C.byref(dm))
            if not get_mem(process, C.byref(pm), pm.cb):
                raise RuntimeError('Process memory measurement failed')
            mw = u.value if power(handle, C.byref(u)) == 0 else None
            return {'temp_c': t, 'used_bytes': dm.used, 'free_bytes': dm.free, 'power_mw': mw,
                    'host_peak_commit_bytes': pm.peak_commit, 'host_peak_ws_bytes': pm.peak_ws}

        base = sense()
        sizes = (EXPERT_BYTES * EXPERTS, K * 8, table.nbytes, EXPERTS * 8 * N * 4)
        assert sum(sizes) < 512 * MIB
        log('meta', schema=1, start=stamp.isoformat(), windows_build=os.sys.getwindowsversion().build,
            gpu=gpu.value.decode(), uuid=gpu_uuid, nvidia_driver=version.value.decode(), cuda_api=drv.value,
            n=N, k=K, experts=EXPERTS, seed=SEED, block_bytes=BLOCK, block_elems=256,
            header_sha256=header_sha, grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
            ptx_sha256=hashlib.sha256(ptx_bytes).hexdigest(),
            explicit_allocs_bytes=sizes, min_req_gelem_s=15, soft_s=SOFT, watchdog_s=HARD,
            stop_temp_c=75, stop_temp_rise_c=10, host_guard_bytes=424*MIB, gpu_delta_guard_bytes=400*MIB,
            sample_batches=SAMPLES, baseline=base)
        cpu_start = cpu_probe(system_times)
        t0 = time.perf_counter()
        watcher = threading.Timer(HARD, os._exit, args=(124,))
        watcher.daemon = True
        watcher.start()
        peak = dict(base)
        count = batches = launches = 0
        sum_event = sum_wall = 0

        def guard(stage):
            s = sense()
            for key in ('temp_c', 'used_bytes', 'host_peak_commit_bytes', 'host_peak_ws_bytes'):
                peak[key] = max(peak[key], s[key])
            elapsed = time.perf_counter() - t0
            reason = None
            if not 0 < s['temp_c'] < 75 or s['temp_c'] - base['temp_c'] >= 10:
                reason = 'temperature'
            elif elapsed >= SOFT:
                reason = 'time'
            elif s['used_bytes'] - base['used_bytes'] >= 400*MIB or s['free_bytes'] < 768*MIB:
                reason = 'gpu_memory'
            elif max(s['host_peak_commit_bytes'], s['host_peak_ws_bytes']) >= 424*MIB:
                reason = 'host_memory'
            if reason:
                log('guard', stage=stage, reason=reason, elapsed_s=elapsed, telemetry=s)
                raise InterruptedError(reason)
            return s

        status, detail = 'ok', None
        try:
            guard('initial')
            with ExitStack() as gpu_life:
                ctx, module, stream, ev1, ev2 = (P() for _ in range(5))
                cu('CtxCreate_v2', Q(P), U, I)(C.byref(ctx), 0, dev)
                gpu_life.callback(cu('CtxDestroy_v2', P), ctx)
                guard('context')
                compile_ptx = bind(driver, 'cuModuleLoadDataEx', Q(P), P, U, Q(I), Q(P))
                err = C.create_string_buffer(4096)
                tt = time.perf_counter()
                rc = compile_ptx(C.byref(module), ptx, 2, (I*2)(5, 6), (P*2)(C.addressof(err), len(err)))
                log('jit', rc=rc, wall_s=time.perf_counter()-tt, error=err.value.decode(errors='replace'))
                if rc:
                    raise RuntimeError(f'cuModuleLoadDataEx {rc}: {err.value!r}')
                gpu_life.callback(cu('ModuleUnload', P), module)
                fun = {}
                for m in (1, 8):
                    fun[m], regs = P(), I()
                    cu('ModuleGetFunction', Q(P), P, C.c_char_p)(C.byref(fun[m]), module, f'dot_{m}'.encode())
                    cu('FuncGetAttribute', Q(I), I, P)(C.byref(regs), 4, fun[m])
                    log('kernel', m=m, registers_per_thread=regs.value, block_threads=128, rows_per_block=4)
                alloc = cu('MemAlloc_v2', Q(D), Z)
                free = cu('MemFree_v2', D)
                bufs = [D() for _ in sizes]
                for b, sz in zip(bufs, sizes):
                    alloc(C.byref(b), sz)
                    gpu_life.callback(free, b)
                    guard('allocated')
                wdev, adev, gdev, ydev = bufs
                h2d, d2h = cu('MemcpyHtoD_v2', D, P, Z), cu('MemcpyDtoH_v2', P, D, Z)
                sync = cu('CtxSynchronize')
                cu('StreamCreate', Q(P), U)(C.byref(stream), 1)
                gpu_life.callback(cu('StreamDestroy_v2', P), stream)
                ssync = cu('StreamSynchronize', P)
                erec = cu('EventRecord', P, P)
                etime = cu('EventElapsedTime', Q(F), P, P)
                for ev in (ev1, ev2):
                    cu('EventCreate', Q(P), U)(C.byref(ev), 0)
                    gpu_life.callback(cu('EventDestroy_v2', P), ev)
                launch = cu('LaunchKernel', P, U, U, U, U, U, U, U, P, Q(P), Q(P))
                poison = cu('MemsetD32_v2', D, U, Z)
                rng = np.random.default_rng(SEED - 1)
                a = rng.integers(-8, 9, (8, K), dtype=np.int8)
                w0 = weights(0)
                h2d(adev, a.ctypes.data, a.nbytes)
                h2d(gdev, table.ctypes.data, table.nbytes)
                for e in range(EXPERTS):
                    guard('before_upload')
                    w = w0 if e == 0 else weights(e)
                    h2d(wdev.value + e * EXPERT_BYTES, w.ctypes.data, w.nbytes)
                    sync()
                del w
                params = (P*4)(*(C.addressof(x) for x in bufs))
                rows = np.sort(np.unique(np.r_[0, N-1, rng.choice(np.arange(1, N-1), 14, replace=False)]))
                for mode, experts in (('hot', 1), ('wide', EXPERTS), ('h2d_plus_kernel', 1)):
                    for m in (1, 8):
                        elems = experts * N * K
                        spec = {'mode': mode, 'm': m, 'experts': experts,
                                'unique_elements_per_launch': elems, 'dot_elements_per_launch': elems*m,
                                'packed_weight_bytes_per_launch': experts*EXPERT_BYTES}
                        poison(ydev, 0x7fc00000, experts*m*N)
                        sync()
                        ms = F()

                        def batch(phase, trial, reps):
                            nonlocal batches, launches, sum_event, sum_wall
                            tele = guard('batch_before')
                            t = time.perf_counter_ns()
                            sent = 0
                            if mode == 'h2d_plus_kernel':
                                assert reps == 1
                                h2d(wdev, w0.ctypes.data, w0.nbytes)
                                sync()
                            erec(ev1, stream)
                            for _ in range(reps):
                                if time.perf_counter() - t0 >= SOFT:
                                    break
                                launch(fun[m], N//4, experts, 1, 128, 1, 1, 0, stream, params, None)
                                sent += 1
                            erec(ev2, stream)
                            ssync(stream)
                            ns = time.perf_counter_ns() - t
                            etime(C.byref(ms), ev1, ev2)
                            log('batch', **spec, phase=phase, trial=trial, launches=sent,
                                wall_ns=ns, event_ms=ms.value, telemetry_before=tele)
                            batches += 1
                            launches += sent
                            sum_event += ms.value
                            sum_wall += ns
                            if sent != reps:
                                raise InterruptedError('time_in_batch')
                            guard('batch_after')
                            return ms.value

                        batch('warmup', 0, 1)
                        pilot = batch('pilot', 0, 1)
                        reps = 1 if mode == 'h2d_plus_kernel' else max(1, min(24, int(10 / max(0.001, pilot))))
                        for trial in range(1, SAMPLES+1):
                            batch('sample', trial, reps)
                        y = np.empty((experts, m, N), dtype=np.float32)
                        d2h(y.ctypes.data, ydev, y.nbytes)
                        checks = []
                        for e in ((0,) if experts == 1 else (0, 15, EXPERTS-1)):
                            w = w0 if e == 0 else weights(e)
                            ref, got = reference(w[rows], a[:m], grid), y[e][:, rows]
                            checks.append({'expert': e, 'rows': rows.tolist(),
                                           'expected': ref.tolist(), 'actual': got.tolist()})
                        finite = bool(np.isfinite(y).all())
                        ok = finite and all(x['expected'] == x['actual'] for x in checks)
                        log('check', **spec, passed=ok, finite=finite, checks=checks)
                        if not ok:
                            raise RuntimeError(f'reference mismatch in {mode}, M={m}')
                        count += 1
                        del y, w
                guard('last_context')
            guard('cleanup')
        except InterruptedError as exc:
            status, detail = 'stopped', str(exc)
        except Exception as exc:
            status, detail = 'error', repr(exc)
        finally:
            elapsed = time.perf_counter() - t0
            watcher.cancel()
            cpu_fraction = busy(cpu_start, cpu_probe(system_times))
            log('end', status=status, detail=detail, guarded_s=elapsed, cases=count,
                launches=launches, batches=batches, batch_event_total_ms=sum_event,
                batch_wall_total_ns=sum_wall, peak_temp_c=peak['temp_c'],
                peak_gpu_used_bytes=peak['used_bytes'], peak_host_commit_bytes=peak['host_peak_commit_bytes'],
                peak_host_ws_bytes=peak['host_peak_ws_bytes'], cpu_busy_fraction=cpu_fraction)
        print(f'{status}: {detail or "complete"}; {count} cases / {launches} launches; {elapsed:.3f} s; '
              f'peak {peak["temp_c"]} C; host {peak["host_peak_commit_bytes"]/MIB:.1f} MiB', flush=True)
        return 0 if status == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
