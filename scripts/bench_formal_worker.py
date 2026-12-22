"""Apply the existing release runtime to an otherwise standard vLLM CLI worker."""
import json
import os
from pathlib import Path

from vllm_ascend.worker.worker import NPUWorker


class FormalBenchmarkWorker(NPUWorker):
    def compile_or_warm_up_model(self):
        timing = super().compile_or_warm_up_model()
        from formal_eval_audit import audit, configure, forbid_dynamic
        from vllm.distributed import get_tensor_model_parallel_rank
        config = json.loads(Path(os.environ['PERFORMANCE_RELEASE_PATH']).read_text())
        precision = os.environ['PERFORMANCE_PRECISION']
        model = self.get_model()
        if precision == 'hif8':
            forbid_dynamic(model)
        installation = configure(model, family=config['family'], precision=precision,
                                 runtime_profile=config.get('runtime_profile'))
        evidence = dict(precision=precision, installation=installation,
                        audit=audit(model, family=config['family'], precision=precision))
        directory = Path(os.environ['PERFORMANCE_EVIDENCE_DIR'])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'worker-rank-{get_tensor_model_parallel_rank()}.json').write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
        return timing
