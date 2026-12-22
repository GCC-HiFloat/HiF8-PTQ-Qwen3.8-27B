#!/usr/bin/env python3
"""Measure every TP worker using the selected release runtime and fixed inputs."""
from __future__ import annotations
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--precision', choices=['bf16', 'hif8'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shapes', default='128:32,1024:128')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import numpy as np
    import torch_npu  # noqa: F401
    from vllm import LLM, SamplingParams
    from formal_eval_audit import audit
    from formal_eval_protocol import engine_options
    from memory_snapshot import snapshot
    config = json.loads(args.release.read_text())
    engine = engine_options(config, args.precision)
    engine['worker_cls'] = 'bench_formal_worker.FormalBenchmarkWorker'
    shapes = [tuple(map(int, s.split(':'))) for s in args.shapes.split(',')]
    if min(args.warmup, args.repeats) <= 0 or any(len(s) != 2 or min(s) <= 0 or sum(s) > engine['max_model_len'] for s in shapes):
        raise ValueError('Invalid memory workload')
    start = time.time()
    llm = LLM(**engine)
    audit_fn = partial(audit, family=config['family'], precision=args.precision)
    result = dict(model=config['id'], family=config['family'], precision=args.precision,
                  engine_args=engine, started_unix=start, after_load=llm.apply_model(snapshot),
                  audit_before=llm.apply_model(audit_fn), shapes=[],
                  memory_scope='Each TP worker; load includes release runtime setup. Peaks reset after shape warmup; allocator pools persist across shapes.')
    for input_len, output_len in shapes:
        ids = np.random.RandomState(42).randint(10000, size=(4, input_len)).tolist()
        prompts = [dict(prompt_token_ids=row) for row in ids]
        params = SamplingParams(temperature=1., top_p=1., ignore_eos=True, max_tokens=output_len)
        entry = dict(input_len=input_len, output_len=output_len, batch_size=4,
                     prompt_token_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     warmup=args.warmup, repeats=args.repeats, runs=[])
        for _ in range(args.warmup):
            llm.generate(prompts, params, use_tqdm=False)
        entry['after_warmup'] = llm.apply_model(partial(snapshot, reset=True))
        entry['measurement_started_unix'] = time.time()
        for repeat in range(args.repeats):
            tick = time.perf_counter()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            seconds = time.perf_counter() - tick
            counts = [len(o.outputs[0].token_ids) for o in outputs]
            if counts != [output_len] * 4:
                raise ValueError(f'Incomplete output: {counts}')
            entry['runs'].append(dict(seconds=seconds, generated_tokens=sum(counts)))
            print(f'MEMORY_RUN {args.precision} {input_len}/{output_len} {repeat + 1}/{args.repeats} {seconds:.3f}s', flush=True)
        entry['measurement_ended_unix'] = time.time()
        entry['after_measurement'] = llm.apply_model(snapshot)
        result['shapes'].append(entry)
        args.output.with_suffix('.partial.json').write_text(json.dumps(result, indent=2) + '\n')
    result['audit_after'] = llm.apply_model(audit_fn)
    if result['audit_before'] != result['audit_after']:
        raise ValueError('Static audit changed during memory measurement')
    result.update(complete=True, ended_unix=time.time())
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
