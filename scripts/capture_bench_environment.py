#!/usr/bin/env python3
"""Capture the imported software and allowed environment flags without an NPU model."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    import torch_npu
    import vllm
    import vllm_ascend
    repo = Path(__file__).resolve().parents[1]
    prefixes = ('ASCEND_', 'HIF8_', 'VLLM_', 'HCCL_', 'LCCL_', 'PYTORCH_', 'OMP_', 'MKL_', 'OPENBLAS_')
    flags = {k: v for k, v in os.environ.items()
             if (k.startswith(prefixes) or k in ('PYTHONPATH', 'LD_LIBRARY_PATH'))
             and not re.search(r'TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|AUTH', k, re.I)}
    paths = {name: str(Path(module.__file__).resolve())
             for name, module in [('torch', torch), ('torch_npu', torch_npu), ('vllm', vllm), ('vllm_ascend', vllm_ascend)]}
    roots = [Path(paths['vllm']).parent, Path(paths['vllm_ascend']).parent,
             repo / 'src', Path(os.environ['HIF8_OPP_BUILD_DIR']) / 'package']
    manifests = []
    for root in roots:
        files = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py', '.so', '.json', '.o', '.bin')}
        manifests.append(dict(path=str(root), files=files,
                              manifest_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()))
    packages = {}
    for name in ('torch', 'torch-npu', 'vllm', 'vllm-ascend', 'triton-ascend', 'transformers'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    data = dict(captured_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                platform=platform.platform(), cpu_count=os.cpu_count(), torch=torch.__version__,
                torch_npu=torch_npu.__version__, vllm=vllm.__version__, imported_paths=paths,
                installed_package_metadata=packages, environment=flags, source_trees=manifests,
                scope='Read-only import/source snapshot; no model instantiated or device allocated')
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(f'Captured environment: {args.output}', flush=True)


if __name__ == '__main__':
    main()
