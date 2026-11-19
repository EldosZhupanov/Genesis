"""Bounded CUDA readiness observability. No tensors, models, FLA or JIT calls."""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import platform
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
THRESHOLD = 5120 * 2**20
FIELDS = 'index,uuid,name,driver_version,memory.total,memory.used,memory.free'


def append(path, source, stage, **values):
    event = {'source': source, 'stage': stage, 'monotonic_ns': time.monotonic_ns(),
             'pid': os.getpid(), **values}
    with path.open('a') as stream:
        stream.write(json.dumps(event, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return event


def parse_smi(text):
    rows = []
    for values in csv.reader(io.StringIO(text)):
        if not values:
            continue
        if len(values) != 7:
            raise ValueError('Unexpected nvidia-smi column count')
        index, uuid, name, driver, total, used, free = [x.strip() for x in values]
        def memory(value):
            return int(value) * 2**20 if value.isdigit() else None
        rows.append({'index': index, 'uuid': uuid, 'name': name, 'driver': driver,
                     'total_bytes_from_MiB': memory(total),
                     'used_bytes_from_MiB': memory(used),
                     'free_bytes_from_MiB': memory(free),
                     'resolution_bytes': 2**20, 'exact_bytes': False})
    return rows


def uuid_key(value):
    return value.lower().removeprefix('gpu-').replace('-', '') if value else None


def kill_owned_group(child):
    """Reap our descendants even when the process-group leader already exited."""
    record = {'signal': 'SIGKILL', 'monotonic_ns': time.monotonic_ns(),
              'owned_pgid': child.pid}
    try:
        os.killpg(child.pid, signal.SIGKILL)
        record['outcome'] = 'SIGNAL_SENT'
    except ProcessLookupError:
        record['outcome'] = 'GROUP_ALREADY_ABSENT'
    except OSError as error:
        record.update(outcome='ERROR', error=repr(error))
    return record


def native_queries():
    """Query only already-mapped CUDA libraries, after explicit initialization."""
    maps = Path('/proc/self/maps').read_text().splitlines()
    paths = {line.split()[-1] for line in maps if '.so' in line and '/' in line.split()[-1]}
    result = {}
    for kind, marker, version_fn, memory_fn in (
        ('driver', 'libcuda.so', 'cuDriverGetVersion', 'cuMemGetInfo_v2'),
        ('runtime', 'libcudart.so', 'cudaRuntimeGetVersion', 'cudaMemGetInfo'),
    ):
        choices = sorted(p for p in paths if Path(p).name.startswith(marker))
        if not choices:
            result[kind] = {'status': 'NOT_MAPPED'}
            continue
        try:
            lib = ctypes.CDLL(choices[0], mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
            version = ctypes.c_int()
            version_call = getattr(lib, version_fn)
            version_call.argtypes = [ctypes.POINTER(ctypes.c_int)]
            version_call.restype = ctypes.c_int
            status = version_call(ctypes.byref(version))
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            memory_call = getattr(lib, memory_fn)
            memory_call.argtypes = [ctypes.POINTER(ctypes.c_size_t)] * 2
            memory_call.restype = ctypes.c_int
            memory_status = memory_call(ctypes.byref(free), ctypes.byref(total))
            result[kind] = {'path': choices[0], 'version_status': status,
                            'version_api_integer': version.value,
                            'memory_status': memory_status,
                            'free_bytes': free.value if memory_status == 0 else None,
                            'total_bytes': total.value if memory_status == 0 else None}
        except Exception as error:
            result[kind] = {'status': 'ERROR', 'error': repr(error)}
    return result


def stages(load_torch, emit, query_native=native_queries):
    """Injectable stage driver; tests substitute a non-CUDA fake implementation."""
    emit('python_start', torch_imported='torch' in sys.modules,
         python=sys.version, cuda_bytes=None, unavailable_reason='torch not imported')
    emit('torch_import_begin')
    before = time.monotonic_ns()
    torch = load_torch()
    emit('torch_imported', torch_version=torch.__version__, cuda_build=torch.version.cuda,
         cuda_initialized=torch.cuda.is_initialized(),
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    before = time.monotonic_ns()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    emit('torch_setup', cuda_initialized=torch.cuda.is_initialized(),
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    before = time.monotonic_ns()
    available = torch.cuda.is_available()
    emit('availability_checked', available=available, cuda_initialized=torch.cuda.is_initialized(),
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    if not available:
        raise RuntimeError('CUDA_UNAVAILABLE')
    emit('cuda_init_begin', cuda_initialized=torch.cuda.is_initialized())
    before = time.monotonic_ns()
    torch.cuda.init()
    emit('cuda_initialized', cuda_initialized=torch.cuda.is_initialized(),
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    emit('mem_get_info_begin')
    before = time.monotonic_ns()
    free, total = torch.cuda.mem_get_info(0)
    after = time.monotonic_ns()
    # Persist exact CUDA bytes before all allocator reads and threshold decisions.
    emit('cuda_memory', api='torch.cuda.mem_get_info(0)', free_bytes=free, total_bytes=total,
         call_start_ns=before, call_end_ns=after, exact_bytes=True)
    before = time.monotonic_ns(); allocated = torch.cuda.memory_allocated(0)
    emit('allocator_allocated', api='torch.cuda.memory_allocated(0)', allocated_bytes=allocated,
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    before = time.monotonic_ns(); reserved = torch.cuda.memory_reserved(0)
    emit('allocator_reserved', api='torch.cuda.memory_reserved(0)', reserved_bytes=reserved,
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    emit('intake_observation', threshold_bytes=THRESHOLD, free_bytes=free,
         status='READY' if free >= THRESHOLD else 'INSUFFICIENT_FREE_MEMORY',
         action='OBSERVE_ONLY; no allocation or threshold change')
    before = time.monotonic_ns(); native = query_native()
    emit('native_api_queries', queries=native,
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    before = time.monotonic_ns()
    props = torch.cuda.get_device_properties(0)
    emit('device_identity', name=props.name, capability=[props.major, props.minor],
         uuid=str(getattr(props, 'uuid', 'NOT_EXPOSED')), total_bytes=props.total_memory,
         call_start_ns=before, call_end_ns=time.monotonic_ns())
    emit('worker_complete', cuda_initialized=torch.cuda.is_initialized(),
         fla_imported='fla' in sys.modules, triton_imported='triton' in sys.modules,
         model_kernels_called=False, tensors_allocated_by_tool=0)


def worker(output):
    def emit(stage, **values):
        event = append(output / 'worker.jsonl', 'worker', stage, **values)
        print(json.dumps(event), flush=True)
        if sys.stdin.readline().strip() != 'CONTINUE':
            raise RuntimeError('Parent handshake ended')
    try:
        stages(lambda: importlib.import_module('torch'), emit)
        return 0
    except BaseException as error:
        append(output / 'worker.jsonl', 'worker', 'error', error_type=type(error).__name__,
               message=str(error), traceback=traceback.format_exc())
        return 2


def external(output, stage, remaining):
    for name, fields in (('gpu', '--query-gpu=' + FIELDS),
                         ('processes', '--query-compute-apps=pid,process_name,used_memory')):
        started = time.monotonic_ns()
        command = ['nvidia-smi', fields, '--format=csv,noheader,nounits']
        timeout = min(3, remaining())  # deadline failure must propagate, not become a sample
        failure = None
        try:
            response = subprocess.run(command, capture_output=True, text=True,
                                      timeout=timeout)
            values = {'command': command, 'returncode': response.returncode,
                      'stdout': response.stdout, 'stderr': response.stderr}
            if name == 'gpu' and response.returncode == 0:
                try:
                    values['GPUs'] = parse_smi(response.stdout)
                except Exception as error:
                    values['parse_error'] = repr(error)
                    failure = error
        except subprocess.TimeoutExpired as error:
            def decode(value):
                return value.decode(errors='replace') if isinstance(value, bytes) else value
            values = {'command': command, 'error': repr(error), 'returncode': None,
                      'stdout': decode(error.stdout), 'stderr': decode(error.stderr)}
            failure = error
        except Exception as error:
            values = {'command': command, 'error': repr(error)}
            failure = error
        append(output / 'external.jsonl', 'external_nvidia_smi', stage + '/' + name,
               call_start_ns=started, call_end_ns=time.monotonic_ns(), **values)
        if failure is not None:
            raise failure


def campaign(output, started):
    deadline = started + 115
    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('Campaign cooperative115s cutoff')
        return left
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
    for trial in range(1, 4):
        remaining()
        directory = output / f'trial{trial:02d}'
        directory.mkdir(exist_ok=False)
        external(directory, 'before_python_worker', remaining)
        child = None
        try:
            with (directory / 'stderr.log').open('w') as errors:
                worker_deadline = time.monotonic() + min(30, remaining())
                def worker_remaining():
                    left = min(remaining(), worker_deadline - time.monotonic())
                    if left <= 0:
                        raise TimeoutError('Worker30s limit')
                    return left
                child = subprocess.Popen([sys.executable, __file__, 'worker', '--output', str(directory)],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                         text=True, env=env)
                messages = queue.Queue()
                def read_lines():
                    for line in child.stdout:
                        messages.put(line)
                    messages.put(None)
                reader = threading.Thread(target=read_lines, daemon=True)
                reader.start()
                while True:
                    timeout = worker_remaining()
                    line = messages.get(timeout=timeout)
                    if line is None:
                        break
                    event = json.loads(line)
                    # Worker is paused at this exact stage until external samples finish.
                    external(directory, event['stage'], worker_remaining)
                    worker_remaining()
                    child.stdin.write('CONTINUE\n')
                    child.stdin.flush()
                child.wait(timeout=min(3, worker_remaining()))
                append(output / 'campaign.jsonl', 'campaign', 'trial_complete',
                       trial=trial, worker_pid=child.pid, exit_code=child.returncode)
                external(directory, 'after_python_exit', remaining)
                if child.returncode:
                    raise RuntimeError('Worker failed; retain partial logs and stop')
        except BaseException as error:
            append(output / 'campaign.jsonl', 'campaign', 'error', trial=trial,
                   message=repr(error), traceback=traceback.format_exc())
            return 2
        finally:
            if child is not None and child.poll() is None:
                # Only our direct worker; global watchdog covers its process group too.
                child.terminate()
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=1)
    append(output / 'campaign.jsonl', 'campaign', 'completed', trials=3)
    return 0


def run(output):
    from tools.foundation_gate_watch import deadline_alarms
    started = time.monotonic()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT))
    if dirty:
        raise RuntimeError('Freeze diagnostic source before execution')
    output.mkdir(parents=True, exist_ok=False)
    sources = ['tools/foundation_cuda_diagnostic.py', 'tools/foundation_gate_watch.py',
               'experiments/FOUNDATION-CUDA-DIAGNOSTIC-002/PROTOCOL.md']
    allow = ['CUDA_VISIBLE_DEVICES', 'CUDA_MODULE_LOADING', 'PYTORCH_NVML_BASED_CUDA_CHECK',
             'PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'LD_LIBRARY_PATH']
    meta = {'experiment_id': 'FOUNDATION_CUDA_DIAGNOSTIC_002', 'git_commit':
            subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
            'git_dirty': dirty, 'command': sys.argv, 'budget_s': 120, 'processes': 3,
            'UTC': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'platform': platform.platform(), 'proc_version': Path('/proc/version').read_text(),
            'python': sys.version, 'seeds': 'N/A deterministic staged diagnostic',
            'environment': {x: os.environ.get(x) for x in allow},
            'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}}
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    watch = {'budget_s': 120, 'SIGTERM': False, 'SIGKILL': False}
    with (output / 'stdout.log').open('w') as stdout, (output / 'stderr.log').open('w') as stderr:
        child = subprocess.Popen([sys.executable, __file__, 'campaign', '--output', str(output),
                                  '--started', str(started)], stdout=stdout, stderr=stderr,
                                 start_new_session=True)
        alarms = deadline_alarms(child, max(.01, 119 - (time.monotonic() - started)),
                                 4, watch, started)
        try:
            child.wait()
        finally:
            # SIGTERM can terminate the leader before a blocked worker. Do not let
            # cancelling the old leader-aware alarms orphan our process group.
            watch['owned_group_cleanup'] = kill_owned_group(child)
            append(output / 'launcher.jsonl', 'launcher', 'owned_group_cleanup',
                   cleanup=watch['owned_group_cleanup'], timer_flags_only=True)
            for alarm in alarms:
                alarm.cancel()
    watch.update(elapsed_s=time.monotonic() - started, exit_code=child.returncode,
                 status='COMPLETED' if child.returncode == 0 else 'INCOMPLETE')
    (output / 'WATCHDOG.json').write_text(json.dumps(watch, indent=2) + '\n')
    print(json.dumps(watch), flush=True)
    return 0 if child.returncode == 0 else 2


def analyze(output):
    rows = []
    for directory in sorted(output.glob('trial[0-9][0-9]')):
        events = [json.loads(x) for x in (directory / 'worker.jsonl').read_text().splitlines()]
        outside = [json.loads(x) for x in (directory / 'external.jsonl').read_text().splitlines()]
        identity = next((x['uuid'] for x in events if x['stage'] == 'device_identity'), None)
        for event in events:
            sample = next((x for x in outside if x['stage'] == event['stage'] + '/gpu'), {})
            gpus = sample.get('GPUs', [])
            gpu = next((x for x in gpus if uuid_key(x['uuid']) == uuid_key(identity)), {})
            cuda_free = event.get('free_bytes')
            smi_free = gpu.get('free_bytes_from_MiB')
            rows.append({'trial': directory.name, 'stage': event['stage'],
                         'cuda_uuid': identity, 'smi_uuid': gpu.get('uuid'),
                         'identity_matched': bool(gpu),
                         'worker_monotonic_ns': event['monotonic_ns'],
                         'cuda_free_bytes': cuda_free, 'cuda_total_bytes': event.get('total_bytes'),
                         'allocator_allocated_bytes': event.get('allocated_bytes'),
                         'allocator_reserved_bytes': event.get('reserved_bytes'),
                         'smi_free_bytes_from_MiB': smi_free,
                         'smi_total_bytes_from_MiB': gpu.get('total_bytes_from_MiB'),
                         'smi_used_bytes_from_MiB': gpu.get('used_bytes_from_MiB'),
                         'smi_minus_cuda_free_bytes': smi_free - cuda_free
                         if smi_free is not None and cuda_free is not None else None})
        for event in outside:
            if event['stage'] in ('before_python_worker/gpu', 'after_python_exit/gpu'):
                for gpu in event.get('GPUs', []):
                    rows.append({'trial': directory.name, 'stage': event['stage'],
                                 'cuda_uuid': identity, 'smi_uuid': gpu.get('uuid'),
                                 'identity_matched': uuid_key(gpu['uuid']) == uuid_key(identity),
                                 'worker_monotonic_ns': None, 'cuda_free_bytes': None,
                                 'cuda_total_bytes': None, 'allocator_allocated_bytes': None,
                                 'allocator_reserved_bytes': None,
                                 'smi_free_bytes_from_MiB': gpu['free_bytes_from_MiB'],
                                 'smi_total_bytes_from_MiB': gpu['total_bytes_from_MiB'],
                                 'smi_used_bytes_from_MiB': gpu['used_bytes_from_MiB'],
                                 'smi_minus_cuda_free_bytes': None})
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['run', 'campaign', 'worker', 'analyze'])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--started', type=float)
    args = parser.parse_args()
    if args.mode == 'analyze':
        print(json.dumps(analyze(args.output.resolve()), indent=2))
    else:
        operation = {'run': lambda: run(args.output.resolve()),
                     'campaign': lambda: campaign(args.output.resolve(), args.started),
                     'worker': lambda: worker(args.output.resolve())}
        raise SystemExit(operation[args.mode]())
