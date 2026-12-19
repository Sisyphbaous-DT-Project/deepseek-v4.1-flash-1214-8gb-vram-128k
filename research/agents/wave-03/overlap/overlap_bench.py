import ctypes as C
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / 'iq-gpu'))
import iq_gpu as iq

P, I, U, D, Z, F, Q = iq.P, iq.I, iq.U, iq.D, iq.Z, iq.F, iq.Q
PAGE = 4096
READ_BYTES = 2306048
MAX_READ = 6_000_000_000
PAIRS = 36
SOFT, HARD = 6.5, 8.5
ORDERS = (('read', 'cuda', 'parallel', 'serial'), ('cuda', 'serial', 'read', 'parallel'),
          ('serial', 'parallel', 'cuda', 'read'), ('parallel', 'read', 'serial', 'cuda'))
SEED = 520819
clock = time.perf_counter_ns


def overlap_ratio(read, cuda, parallel):
    return (read + cuda - parallel) / min(read, cuda)


class Ovl(C.Structure):
    _fields_ = [('internal', Z), ('internal_high', Z), ('offset', U), ('offset_high', U), ('event', P)]


class Stopped(RuntimeError):
    pass


def load_dll(root, name, loader=C.WinDLL, **kw):
    return loader(str(root / name), **kw)


def winok(val):
    if not val:
        raise C.WinError(C.get_last_error())
    return val


def disk_identity(root, drive):
    assert len(drive) == 1 and drive.isalpha()
    cmd = (f"Get-Partition -DriveLetter '{drive}' | Get-Disk | "
           "Select-Object Number,FriendlyName,BusType,LogicalSectorSize,PhysicalSectorSize | ConvertTo-Json -Compress")
    out = subprocess.run([str(root / 'WindowsPowerShell/v1.0/powershell.exe'), '-NoProfile', '-NonInteractive', '-Command', cmd],
                         capture_output=True, check=True, timeout=8, cwd=HERE)
    disk = json.loads(out.stdout)
    assert disk['LogicalSectorSize'] <= PAGE and PAGE % disk['LogicalSectorSize'] == 0
    assert disk['PhysicalSectorSize'] <= PAGE and PAGE % disk['PhysicalSectorSize'] == 0
    return disk


class Storage:
    def __init__(self, kernel, root, disk, life, rng):
        bind = lambda name, *a, **k: iq.bind(kernel, name, *a, **k)
        self.create = bind('CreateFileW', C.c_wchar_p, U, U, P, U, U, P, result=P)
        self.close = bind('CloseHandle', P)
        self.read = bind('ReadFile', P, P, U, Q(U), Q(Ovl))
        self.get = bind('GetOverlappedResultEx', P, Q(Ovl), Q(U), U, I)
        self.cancel = bind('CancelIoEx', P, Q(Ovl))
        self.ioctl = bind('DeviceIoControl', P, U, P, U, P, U, Q(U), P)
        allocate = bind('VirtualAlloc', P, Z, U, U, result=P)
        release = bind('VirtualFree', P, Z, U)
        make_event = bind('CreateEventW', P, I, I, C.c_wchar_p, result=P)
        self.reset = bind('ResetEvent', P)
        self.mem = winok(allocate(None, READ_BYTES, 0x3000, 4))
        life.callback(release, self.mem, 0, 0x8000)
        assert self.mem % PAGE == 0
        self.event = winok(make_event(None, 1, 0, None))
        life.callback(self.close, self.event)
        self.pending = None
        self.requests = self.completed = 0
        diskpath = '\\\\.\\PhysicalDrive' + str(disk['Number'])
        self.disk = self.open(diskpath, 0, 0)
        life.callback(self.close, self.disk)
        self.query = C.create_string_buffer(struct.pack('<III', 52, 0, 0))
        self.info = C.create_string_buffer(1024)
        self.files, seen = [], set()
        self.order = []
        manifest = json.loads((ROOT / 'benchmarks/windows.json').read_text(encoding='utf-8-sig'))
        system32 = root.resolve()
        for x in manifest['TestFiles']:
            p = Path(x['FullName']).resolve()
            if p.suffix.lower() != '.dll' or not p.is_relative_to(system32):
                continue
            try:
                st = p.stat()
                fid = (st.st_dev, st.st_ino)
                if fid in seen or st.st_size < 3 * READ_BYTES:
                    continue
                h = self.open(str(p), 0x80000000, 0x60000000)
            except OSError:
                continue
            seen.add(fid)
            life.callback(self.close, h)
            slots = [j * READ_BYTES for j in range(st.st_size // READ_BYTES)]
            rng.shuffle(slots)
            self.files.append((h, slots, {'path_under_system32': str(p.relative_to(system32)), 'length': st.st_size}))
        if sum(len(x[1]) // 3 for x in self.files) < 2 * (PAIRS + 1):
            raise RuntimeError('Insufficient disjoint system-DLL extents')
        life.callback(self.drain)

    def open(self, path, access, flags):
        h = self.create(path, access, 7, None, 3, flags, None)
        if h in (None, P(-1).value):
            raise C.WinError(C.get_last_error())
        return h

    def temperatures(self):
        n = U()
        winok(self.ioctl(self.disk, 0x2D1400, self.query, len(self.query), self.info, len(self.info), C.byref(n), None))
        count = struct.unpack_from('<H', self.info, 12)[0]
        if count == 0 or 24 + 16*count > n.value:
            raise RuntimeError('Invalid NVMe thermal descriptor')
        vals = [struct.unpack_from('<Hh', self.info, 24 + 16*i) for i in range(count)]
        vals = {str(ix): t for ix, t in vals if 0 < t < 125}
        if not vals:
            raise RuntimeError('No valid SSD temperature')
        return vals

    def extents(self, rng):
        candidates = [i for i, x in enumerate(self.files) if len(x[1]) >= 3]
        idx = rng.choices(candidates, weights=[len(self.files[j][1])//3 for j in candidates])[0]
        slots = self.files[idx][1]
        return idx, {mode: slots.pop() for mode in ('read', 'parallel', 'serial')}

    def start(self, file_idx, offset):
        assert self.pending is None and offset % PAGE == 0
        if self.requests + READ_BYTES > MAX_READ:
            raise Stopped('max_read_bytes')
        h = self.files[file_idx][0]
        o = Ovl(offset=offset & 0xffffffff, offset_high=offset >> 32, event=self.event)
        winok(self.reset(self.event))
        self.requests += READ_BYTES
        ok = self.read(h, self.mem, READ_BYTES, None, C.byref(o))
        if not ok and C.get_last_error() != 997:
            raise C.WinError(C.get_last_error())
        self.pending = h, o
        return bool(ok)

    def finish(self):
        h, o = self.pending
        got = U()
        winok(self.get(h, C.byref(o), C.byref(got), 1500, 0))
        self.pending = None
        if got.value != READ_BYTES:
            raise RuntimeError(f'short SSD read: {got.value}')
        self.completed += got.value

    def drain(self):
        if self.pending is not None:
            h, o = self.pending
            self.cancel(h, C.byref(o))
            got = U()
            self.get(h, C.byref(o), C.byref(got), 1500, 0)
            self.pending = None


class Compute:
    def __init__(self, root, life, guard):
        self.driver = load_dll(root, 'nvcuda.dll')
        self.nvml = load_dll(root, 'nvml.dll', C.CDLL)
        self.cu = cu = lambda name, *a: iq.checked(self.driver, 'cu' + name, *a)
        self.nv = nv = lambda name, *a: iq.checked(self.nvml, 'nvml' + name, *a)
        nv('Init_v2')()
        life.callback(nv('Shutdown'))
        cu('Init', U)(0)
        self.dev, self.handle, self.temperature, self.vmem = I(), P(), U(), iq.DevMem()
        cu('DeviceGet', Q(I), I)(C.byref(self.dev), 0)
        buf = (C.c_ubyte * 16)()
        cu('DeviceGetUuid_v2', P, I)(C.byref(buf), self.dev)
        self.uuid = 'GPU-' + str(uuid.UUID(bytes=bytes(buf)))
        nv('DeviceGetHandleByUUID', C.c_char_p, Q(P))(self.uuid.encode(), C.byref(self.handle))
        self.temp_query = nv('DeviceGetTemperature', P, U, Q(U))
        self.mem_query = nv('DeviceGetMemoryInfo', P, Q(iq.DevMem))
        self.name = C.create_string_buffer(120)
        cu('DeviceGetName', P, I, I)(self.name, len(self.name), self.dev)
        self.guard = guard

    def sense(self):
        self.temp_query(self.handle, 0, C.byref(self.temperature))
        self.mem_query(self.handle, C.byref(self.vmem))
        return self.temperature.value, self.vmem.used, self.vmem.free

    def setup(self, life):
        cu = self.cu
        context, module, self.stream, self.aev, self.bev, self.cev = (P() for _ in range(6))
        cu('CtxCreate_v2', Q(P), U, I)(C.byref(context), 0, self.dev)
        life.callback(cu('CtxDestroy_v2', P), context)
        self.guard('context')
        src = (HERE.parent / 'iq-gpu/iq1s_dp4a.ptx').read_bytes()
        self.ptx_hash = hashlib.sha256(src).hexdigest()
        if self.ptx_hash != '1e8efd0bc967798d07d29a2364425ac25b938a19b9498f994c5e90725ed9b129':
            raise RuntimeError('Expected validated PTX identity')
        error = C.create_string_buffer(4096)
        jit = iq.bind(self.driver, 'cuModuleLoadDataEx', Q(P), P, U, Q(I), Q(P))
        rc = jit(C.byref(module), C.create_string_buffer(src), 2, (I*2)(5, 6), (P*2)(C.addressof(error), len(error)))
        if rc:
            raise RuntimeError(f'PTX JIT {rc}: {error.value!r}')
        life.callback(cu('ModuleUnload', P), module)
        self.fun = {1: P(), 8: P()}
        for m, f in self.fun.items():
            cu('ModuleGetFunction', Q(P), P, C.c_char_p)(C.byref(f), module, f'dot_{m}'.encode())
        self.grid, self.header_hash = iq.read_grid()
        tab = iq.np.concatenate((8*self.grid+1, 8*self.grid-1))
        rng = iq.np.random.default_rng(SEED)
        self.activations = rng.integers(-8, 9, (8, iq.K), dtype=iq.np.int8)
        self.w = iq.weights(0)
        self.sizes = [self.w.nbytes, self.activations.nbytes, tab.nbytes, 8*iq.N*4]
        self.bufs = [D() for _ in self.sizes]
        for v, size in zip(self.bufs, self.sizes):
            cu('MemAlloc_v2', Q(D), Z)(C.byref(v), size)
            life.callback(cu('MemFree_v2', D), v)
            self.guard('gpu_alloc')
        self.pin = P()
        cu('MemAllocHost_v2', Q(P), Z)(C.byref(self.pin), self.w.nbytes)
        life.callback(cu('MemFreeHost', P), self.pin)
        C.memmove(self.pin, self.w.ctypes.data, self.w.nbytes)
        h2d = cu('MemcpyHtoD_v2', D, P, Z)
        for v, data in zip(self.bufs[1:3], (self.activations, tab)):
            h2d(v, data.ctypes.data, data.nbytes)
        cu('CtxSynchronize')()
        cu('StreamCreate', Q(P), U)(C.byref(self.stream), 1)
        life.callback(cu('StreamDestroy_v2', P), self.stream)
        for ev in (self.aev, self.bev, self.cev):
            cu('EventCreate', Q(P), U)(C.byref(ev), 0)
            life.callback(cu('EventDestroy_v2', P), ev)
        self.params = (P*4)(*(C.addressof(x) for x in self.bufs))
        self.record = cu('EventRecord', P, P)
        self.h2d = cu('MemcpyHtoDAsync_v2', D, P, Z, P)
        self.launch = cu('LaunchKernel', P, U, U, U, U, U, U, U, P, Q(P), Q(P))
        self.sync = cu('StreamSynchronize', P)
        self.etime = cu('EventElapsedTime', Q(F), P, P)
        life.callback(self.sync, self.stream)

    def start(self, m):
        self.record(self.aev, self.stream)
        self.h2d(self.bufs[0], self.pin, self.w.nbytes, self.stream)
        self.record(self.bev, self.stream)
        self.launch(self.fun[m], iq.N//4, 1, 1, 128, 1, 1, 0, self.stream, self.params, None)
        self.record(self.cev, self.stream)

    def finish(self):
        self.sync(self.stream)

    def events(self):
        z = F()
        self.etime(C.byref(z), self.aev, self.bev)
        h2d = z.value
        self.etime(C.byref(z), self.bev, self.cev)
        compute = z.value
        self.etime(C.byref(z), self.aev, self.cev)
        return dict(h2d_event_ms=h2d, kernel_event_ms=compute, combined_event_ms=z.value)

    def verify(self, m):
        self.guard('verification')
        self.cu('MemsetD32_v2', D, U, Z)(self.bufs[3], 0x7fc00000, m*iq.N)
        self.cu('CtxSynchronize')()
        self.start(m)
        self.finish()
        y = iq.np.empty((m, iq.N), dtype=iq.np.float32)
        self.cu('MemcpyDtoH_v2', P, D, Z)(y.ctypes.data, self.bufs[3], y.nbytes)
        selected = iq.np.array([0, 17, 411, 691, 1023, 3145, 4131, iq.N-1])
        want = iq.reference(self.w[selected], self.activations[:m], self.grid)
        got = y[:, selected]
        return dict(m=m, rows=selected.tolist(), expected=want.tolist(), actual=got.tolist(),
                    passed=bool(iq.np.isfinite(y).all() and iq.np.array_equal(want, got)))


def main():
    assert os.name == 'nt' and C.sizeof(P) == 8 and READ_BYTES % PAGE == 0
    os.environ['CUDA_CACHE_DISABLE'] = '1'
    root = Path(os.environ['SystemRoot']) / 'System32'
    kernel = load_dll(root, 'kernel32.dll', use_last_error=True)
    psapi = load_dll(root, 'psapi.dll', use_last_error=True)
    times = iq.bind(kernel, 'GetSystemTimes', Q(D), Q(D), Q(D))
    process = iq.bind(kernel, 'GetCurrentProcess', result=P)()
    counts = iq.bind(psapi, 'GetProcessMemoryInfo', P, Q(iq.ProcMem), U)
    pm = iq.ProcMem()
    pm.cb = C.sizeof(pm)
    rng = random.Random(SEED)
    stamp = datetime.now().astimezone()
    path = HERE / f'raw_{stamp:%Y%m%d_%H%M%S_%f}.jsonl'
    disk = disk_identity(root, root.drive[0])
    with path.open('x', encoding='utf-8', newline='\n') as f, ExitStack() as devices:
        def log(kind, **data):
            print(json.dumps({'type': kind, **data}, separators=(',', ':')), file=f, flush=True)

        store = Storage(kernel, root, disk, devices, rng)

        def telemetry():
            gtemp, used, free = gpu.sense()
            dtemps = store.temperatures()
            winok(counts(process, C.byref(pm), pm.cb))
            return dict(gpu_c=gtemp, ssd_c=max(dtemps.values()), ssd_sensors_c=dtemps,
                        used_vram=used, free_vram=free, peak_commit=pm.peak_commit, peak_ws=pm.peak_ws)

        def guard(stage):
            t = telemetry()
            for field in peak:
                peak[field] = max(peak[field], t[field])
            reason = None
            if not 0 < t['gpu_c'] < 75 or t['gpu_c'] - base['gpu_c'] >= 10:
                reason = 'gpu_temperature'
            elif t['ssd_c'] >= 65 or t['ssd_c'] - base['ssd_c'] >= 12:
                reason = 'ssd_temperature'
            elif t['used_vram'] - base['used_vram'] >= 400 * iq.MIB or t['free_vram'] < 768 * iq.MIB:
                reason = 'vram'
            elif max(t['peak_commit'], t['peak_ws']) >= 424 * iq.MIB:
                reason = 'host_memory'
            elif clock()-start >= SOFT * 1e9:
                reason = 'time'
            if reason:
                log('guard', stage=stage, reason=reason, telemetry=t)
                raise Stopped(reason)
            return t

        gpu = Compute(root, devices, guard)
        base = telemetry()
        peak = {k: base[k] for k in ('gpu_c', 'ssd_c', 'used_vram', 'peak_commit', 'peak_ws')}
        log('meta', started=stamp.isoformat(), seed=SEED, gpu=gpu.name.value.decode(), uuid=gpu.uuid,
            disk=disk, baseline=base, read_bytes=READ_BYTES, h2d_bytes=iq.EXPERT_BYTES,
            max_requested_read_bytes=MAX_READ, max_planned_read_bytes=2*(PAIRS+1)*3*READ_BYTES,
            gpu_soft_s=SOFT, watchdog_s=HARD, pairs_per_m=PAIRS, rows=[1,8], qd=1, file_open_flags='0x60000000',
            files=[x[2] for x in store.files])
        print(path, flush=True)
        cpustart = iq.cpu_probe(times)
        start = clock()
        timer = threading.Timer(HARD, os._exit, args=(124,))
        timer.daemon = True
        timer.start()
        status, detail, paired, trials = 'ok', None, 0, 0
        try:
            guard('before_context')
            with ExitStack() as allocations:
                gpu.setup(allocations)
                log('setup', ptx_sha256=gpu.ptx_hash, header_sha256=gpu.header_hash,
                    vram_allocations=gpu.sizes, pinned_host_bytes=gpu.w.nbytes, read_buffer_bytes=READ_BYTES)
                for m in (1, 8):
                    schedules = [o for o in ORDERS for _ in range(PAIRS//len(ORDERS))]
                    rng.shuffle(schedules)
                    for i, order in enumerate([ORDERS[0], *schedules]):
                        sense = guard('pair_before')
                        file_idx, offsets = store.extents(rng)
                        data = {}
                        for mode in order:
                            if (clock()-start) >= SOFT*1e9:
                                raise Stopped('time_between_trials')
                            read_on = mode != 'cuda'
                            gpu_on = mode != 'read'
                            submit_io_end = io_observed = submit_gpu_start = submit_gpu_end = None
                            inline = None
                            t0 = clock()
                            if read_on:
                                inline = store.start(file_idx, offsets[mode])
                                submit_io_end = clock()
                                if mode != 'parallel':
                                    store.finish()
                                    io_observed = clock()
                            if gpu_on:
                                submit_gpu_start = clock()
                                gpu.start(m)
                                submit_gpu_end = clock()
                            if mode == 'parallel':
                                store.finish()
                                io_observed = clock()
                            if gpu_on:
                                gpu.finish()
                            elapsed = clock()-t0
                            data[mode] = elapsed
                            ns = lambda x: None if x is None else x-t0
                            ev = gpu.events() if gpu_on else {}
                            log('trial', m=m, pair=i, phase='warmup' if i==0 else 'sample', mode=mode,
                                wall_ns=elapsed, file_idx=file_idx if read_on else None,
                                offset=offsets.get(mode), read_bytes=READ_BYTES if read_on else 0,
                                h2d_bytes=iq.EXPERT_BYTES if gpu_on else 0, read_inline=inline,
                                read_submit_end_ns=ns(submit_io_end), read_completion_observed_ns=ns(io_observed),
                                cuda_submit_start_ns=ns(submit_gpu_start), cuda_submit_end_ns=ns(submit_gpu_end), **ev)
                            trials += 1
                        if i:
                            log('pair', m=m, pair=i, file_idx=file_idx, order=order, wall_ns=data, telemetry_before=sense,
                                overlap=overlap_ratio(data['read'], data['cuda'], data['parallel']),
                                serial_saved_ns=data['serial']-data['parallel'])
                            paired += 1
                    check = gpu.verify(m)
                    log('check', **check)
                    if not check['passed']:
                        raise RuntimeError(f'CUDA reference check failed M={m}')
                guard('before_cuda_cleanup')
            guard('after_cuda_cleanup')
        except Stopped as exc:
            status, detail = 'stopped', str(exc)
        except Exception as exc:
            status, detail = 'error', repr(exc)
        finally:
            end = clock()
            cpu_busy = iq.busy(cpustart, iq.cpu_probe(times))
            timer.cancel()
            log('end', status=status, detail=detail, guarded_s=(end-start)/1e9,
                pairs=paired, trials=trials, requested_bytes=store.requests, completed_bytes=store.completed,
                peaks=peak, cpu_busy=cpu_busy)
        print(f'{status}: {detail or "complete"}; {paired} pairs; {store.completed} B; {(end-start)/1e9:.3f} s', flush=True)
        return 0 if status == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
