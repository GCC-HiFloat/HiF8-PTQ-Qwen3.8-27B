#!/usr/bin/env python3
"""Run a BS4 release comparison on a reserved physical NPU group."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

from formal_eval_protocol import checkpoint_path, engine_options
from formal_eval_resources import resource_snapshot
from report_utils import write_json

REPO = Path(__file__).resolve().parents[1]
PYTHON = 'python'
CLI = ['-m', 'vllm.entrypoints.cli.main']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--devices', required=True)
    parser.add_argument('--shapes', default='128:32,1024:128')
    parser.add_argument('--requests', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--modes', default='memory,throughput,latency,serve')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    release = REPO / 'configs/models' / args.model / 'config.json'
    config = json.loads(release.read_text())
    from formal_eval_protocol import resolved_model_paths
    config = resolved_model_paths(config)
    devices = [int(d) for d in args.devices.split(',')]
    shapes = [tuple(map(int, s.split(':'))) for s in args.shapes.split(',')]
    modes = args.modes.split(',')
    if len(set(devices)) != config['tensor_parallel_size'] or args.requests < 4 or args.repeats < 1:
        raise ValueError('Invalid TP allocation or workload')
    snapshot = resource_snapshot()
    if set(devices) & set(snapshot['busy_devices']):
        raise RuntimeError(f'Devices occupied: {devices}')
    for precision in ("bf16", "hif8"):
        checkpoint_path(config, precision, check=True)
    plan = dict(model=args.model, devices=devices, batch_size=4, shapes=shapes,
                requests=args.requests, latency_warmup=3, latency_repeats=args.repeats,
                memory_warmup=3, memory_repeats=args.repeats, modes=modes,
                release=str(release), started_unix=time.time(),
                runtime='Existing formal configure callback through a benchmark worker subclass; upstream CLI unmodified',
                checkpoint_scope='User-configured model directories')
    if (root / 'plan.json').exists():
        raise FileExistsError('Use a new run directory')
    write_json(root / 'plan.json', plan)
    write_json(root / 'release.json', config)
    (root / 'source').mkdir(exist_ok=True)
    for name in ['run_model_vllm_bench.py', 'measure_model_memory.py', 'memory_snapshot.py',
                 'bench_formal_worker.py', 'formal_eval_protocol.py', 'formal_eval_audit.py', 'env_formal.sh',
                 'capture_bench_environment.py']:
        (root / 'source' / name).write_bytes((REPO / 'scripts' / name).read_bytes())

    def command(precision, directory, arguments):
        return ['bash', '-c', 'source scripts/env_formal.sh "$1" "$2"; export ASCEND_RT_VISIBLE_DEVICES="$3"; '
                'export PERFORMANCE_RELEASE_PATH="$4" PERFORMANCE_PRECISION="$2" PERFORMANCE_EVIDENCE_DIR="$5"; '
                'exec "$6" "${@:7}"', 'model-bench', config['family'], precision, args.devices,
                str(release), str(directory), PYTHON, *map(str, arguments)]

    def engine(precision):
        result = []
        for key, value in engine_options(config, precision).items():
            flag = '--' + key.replace('_', '-')
            if isinstance(value, bool):
                result.append(flag if value else '--no-' + key.replace('_', '-'))
            else:
                result += [flag, json.dumps(value) if isinstance(value, dict) else str(value)]
        return result + ['--worker-cls', 'bench_formal_worker.FormalBenchmarkWorker']

    def run(precision, directory, name, arguments):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{name}-status.json'
        if path.exists():
            raise FileExistsError(path)
        cmd = command(precision, directory / (name + '-workers'), arguments)
        state = dict(command=cmd, precision=precision, physical_devices=devices,
                     started_unix=time.time(), status='running')
        write_json(path, state)
        print(f'START {args.model} {precision} {directory.name}/{name} devices={devices}', flush=True)
        with (directory / f'{name}.log').open('w') as log:
            result = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        state.update(ended_unix=time.time(), exit_code=result.returncode,
                     status='complete' if result.returncode == 0 else 'failed')
        write_json(path, state)
        print(f'END {args.model} {precision} {directory.name}/{name} exit={result.returncode}', flush=True)
        if result.returncode:
            raise RuntimeError(f'Failed: {directory / (name + ".log")}')

    for precision in ('bf16', 'hif8'):
        environment = root / f'environment-{precision}.json'
        if not environment.exists():
            run(precision, root / precision / 'environment', 'capture',
                ['scripts/capture_bench_environment.py', '--output', environment])
        if 'memory' in modes:
            directory = root / precision / 'memory'
            run(precision, directory, 'memory', ['scripts/measure_model_memory.py', '--release', release,
                '--precision', precision, '--output', directory / 'memory.json', '--shapes', args.shapes,
                '--repeats', args.repeats])
        for isl, osl in shapes:
            directory = root / precision / f'{isl}-{osl}'
            if 'throughput' in modes:
                run(precision, directory, 'throughput', [*CLI, 'bench', 'throughput', *engine(precision),
                    '--backend', 'vllm', '--dataset-name', 'random', '--random-input-len', isl,
                    '--random-output-len', osl, '--random-range-ratio', '0.0', '--num-prompts', args.requests,
                    '--num-warmups', 4, '--output-json', directory / 'throughput.json'])
            if 'latency' in modes:
                run(precision, directory, 'latency', [*CLI, 'bench', 'latency', *engine(precision),
                    '--input-len', isl, '--output-len', osl, '--batch-size', 4,
                    '--num-iters-warmup', 3, '--num-iters', args.repeats,
                    '--output-json', directory / 'latency.json'])
        if 'serve' not in modes:
            continue
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        directory = root / precision / 'server'
        directory.mkdir(parents=True, exist_ok=False)
        cmd = command(precision, directory / 'workers', [*CLI, 'serve', *engine(precision),
            '--served-model-name', 'formal-bench', '--host', '127.0.0.1', '--port', port])
        state = dict(command=cmd, physical_devices=devices, precision=precision,
                     started_unix=time.time(), status='starting')
        write_json(directory / 'status.json', state)
        with (directory / 'server.log').open('w') as log:
            process = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state['pid'] = process.pid
            write_json(directory / 'status.json', state)
            try:
                deadline = time.monotonic() + 1200
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'Server exited: {process.returncode}')
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError('Server readiness')
                    time.sleep(2)
                state.update(status='ready', ready_unix=time.time())
                write_json(directory / 'status.json', state)
                for isl, osl in shapes:
                    target = root / precision / f'{isl}-{osl}'
                    run(precision, target, 'serving', [*CLI, 'bench', 'serve', '--backend', 'vllm',
                        '--base-url', f'http://127.0.0.1:{port}', '--endpoint', '/v1/completions',
                        '--model', 'formal-bench', '--tokenizer', config['models'][precision],
                        '--dataset-name', 'random', '--random-input-len', isl, '--random-output-len', osl,
                        '--random-range-ratio', '0.0', '--num-prompts', args.requests, '--num-warmups', 4,
                        '--request-rate', 'inf', '--max-concurrency', 4, '--ignore-eos', '--seed', 42,
                        '--percentile-metrics', 'ttft,tpot,itl,e2el', '--metric-percentiles', '50,90,99',
                        '--save-result', '--result-dir', target, '--result-filename', 'serving.json'])
                state['status'] = 'complete'
            except BaseException as error:
                state.update(status='failed', error=repr(error))
                raise
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=15)
                state.update(ended_unix=time.time(), server_exit_code=process.returncode)
                write_json(directory / 'status.json', state)
    write_json(root / 'complete.json', dict(complete=True, ended_unix=time.time()))


if __name__ == '__main__':
    main()
