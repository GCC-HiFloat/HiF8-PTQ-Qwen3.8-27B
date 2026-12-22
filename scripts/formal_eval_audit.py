"""Importable worker callbacks: verify fixed scales without changing numerics."""
import hashlib


def forbid_dynamic(model):
    from vllm_ascend_hif8 import native
    def forbidden(*args, **kwargs):
        raise RuntimeError('Dynamic quantization forbidden in formal static comparison')
    native.dynamic_quant = forbidden
    native.soft_fused_linear = forbidden
    return True


def expected_coverage(family, config=None):
    if family == 'qwen':
        text = getattr(config, 'text_config', config)
        layers = text.num_hidden_layers
        types = list(text.layer_types)
        if layers <= 0 or len(types) != layers or set(types) - {'linear_attention', 'full_attention'}:
            raise ValueError('Unsupported Qwen layer configuration for static audit')
        # Dense Qwen3.5 has four independently scaled runtime Linear groups
        # per decoder layer; only full-attention layers own paged KV caches.
        return 4 * layers, types.count('full_attention')
    return {'spark': (140, 28), 'spark4': (180, 36)}[family]


def audit(model, family, precision):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    linears, caches, scales = [], [], hashlib.sha256()
    for name,module in model.named_modules():
        if getattr(module,'_hif8_compute_backend',None) and hasattr(module,'input_scale'):
            if precision != 'hif8' or module.weight.dtype != torch.uint8:
                raise ValueError(f'Wrong projection precision: {name}')
            linears.append(name)
            for key in ('input_scale','weight_scale'):
                value=getattr(module,key,None)
                if value is None or not torch.isfinite(value).all() or not (value > 0).all():
                    raise ValueError(f'Invalid fixed scale: {name}.{key}')
                scales.update(value.detach().float().cpu().numpy().tobytes())
        impl=getattr(module,'impl',None)
        if getattr(impl,'_hif8_kv_cache',False):
            tensors=module.kv_cache
            tensors=[tensors] if isinstance(tensors,torch.Tensor) else list(tensors)
            if precision != 'hif8' or not tensors or any(t.dtype!=torch.uint8 or not t.numel() for t in tensors):
                raise ValueError(f'Wrong KV precision: {name}')
            if not getattr(impl,'_hif8_static_kv_values',None):
                raise ValueError('Missing checkpoint KV scales')
            key,value=impl._prepare_static_kv_scales(module,tensors[0].device)
            for tensor in (key,value):
                scales.update(tensor.detach().float().cpu().numpy().tobytes())
            caches.append({'name':name,'shapes':[list(t.shape) for t in tensors]})
    if precision=='bf16':
        if linears or caches or any(p.dtype not in (torch.bfloat16,torch.float32)
                                   for p in model.parameters()):
            raise ValueError('Quantized parameters or cache in BF16 reference')
    else:
        expected=expected_coverage(family,getattr(model,'config',None))
        if (len(linears),len(caches))!=expected:
            raise ValueError(f'Incomplete static coverage: {(len(linears),len(caches))} != {expected}')
    return {'rank':get_tensor_model_parallel_rank(),'family':family,'precision':precision,
            'linears':linears,'kv':caches,'fixed_scale_sha256':scales.hexdigest()}


def configure(model, family, precision, runtime_profile=None):
    return {'selected_configuration':True}
