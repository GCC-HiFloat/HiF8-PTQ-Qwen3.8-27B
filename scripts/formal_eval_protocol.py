"""Model-specific serialization for the common non-thinking evaluation protocol."""
from pathlib import Path

from knowledge_reasoning_data import digest, prompt_text

REPO = Path(__file__).resolve().parents[1]
THINKING_MARKERS = ('<think>', '</think>', '<|channel|>analysis', '<|channel>thought')


def checkpoint_path(config, precision, *, check=False):
    """Resolve a user-configured model directory relative to the repository."""
    import os
    path = Path(os.path.expandvars(config["models"][precision])).expanduser()
    if not path.is_absolute():
        path = REPO / path
    path = path.resolve()
    if check and not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing model config: {path}")
    return path


def resolved_model_paths(config):
    """Resolve model paths before passing configuration to detached workers."""
    return {**config, "models": {p: str(checkpoint_path(config, p)) for p in config["models"]}}


def configured_model_path(model_id, precision):
    """Read a model location from its public configuration."""
    import json
    import os
    root = Path(os.environ.get('ASCEND_HIF8_ROOT', REPO))
    path = root / "configs/models" / model_id / "config.json"
    config = (json.loads(path.read_text()) if path.is_file()
              else {'models': {precision: str(root / 'models' / model_id / precision)}})
    if model_id == 'kimi-k2.6':
        variable = 'KIMI_HIF8_CHECKPOINT' if precision == 'hif8' else 'KIMI_NATIVE_CHECKPOINT'
        config['models'][precision] = os.environ.get(variable, config['models'][precision])
    return checkpoint_path(config, precision)


def verify_tokenizer_pair(left, right):
    """Require identical tokenizer assets for paired model inputs."""
    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "chat_template.jinja", "tokenizer.model", "vocab.json", "merges.txt")
    for name in names:
        a, b = Path(left) / name, Path(right) / name
        if a.is_file() != b.is_file() or (a.is_file() and a.read_bytes() != b.read_bytes()):
            raise ValueError(f"Paired tokenizer assets differ: {name}")


def model_configuration(config):
    """Select model paths and numerical engine options for result matching."""
    fields = ("family", "tensor_parallel_size", "kv_cache_memory_bytes", "batch_size",
              "max_model_len", "max_num_batched_tokens", "codec_profile", "runtime_profile")
    return {"models": {p: str(checkpoint_path(config, p)) for p in config["models"]},
            **{key: config[key] for key in fields if key in config}}


def render(tokenizer, family, text, reference_date):
    messages = [{'role':'user','content':text}]
    if family == 'gptoss':
        from paired_eval_prompt_clock import freeze_gptoss_prompt_date
        freeze_gptoss_prompt_date(tokenizer, reference_date)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, reasoning_effort='low')
        if not prompt.endswith('<|start|>assistant'):
            raise ValueError('Unexpected Harmony template')
        return prompt + '<|channel|>final<|message|>'
    if family == 'minimax':
        messages.insert(0, {'role':'system','content':
            'Respond directly to the user and follow the requested response format. '
            'Do not include a thinking section, internal deliberation, or <think> tags.'})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if family == 'minimax':
        if not prompt.endswith('<think>\n'):
            raise ValueError('Unexpected MiniMax template')
        prompt += '</think>\n\n'
    elif family == 'gemma4':
        if not prompt.endswith('<|turn>model\n<|channel>thought\n<channel|>'):
            raise ValueError('Unexpected Gemma non-thinking template')
    elif prompt.rstrip().endswith('<think>'):
        raise ValueError('Template did not disable thinking')
    return prompt


def paired_inputs(config, questions, reference_date):
    from transformers import AutoTokenizer
    tokenizers = {p:AutoTokenizer.from_pretrained(checkpoint_path(config,p), local_files_only=True,
        trust_remote_code=True, use_fast=True) for p in ('bf16','hif8')}
    records = []
    for start in range(0,len(questions),256):
        chunk=questions[start:start+256]
        prompts=[prompt_text(row) for row in chunk]
        serialized={p:[render(t,config['family'],text,reference_date) for text in prompts]
                    for p,t in tokenizers.items()}
        ids={p:tokenizers[p](texts,add_special_tokens=False,padding=False,truncation=False)['input_ids']
             for p,texts in serialized.items()}
        for i,row in enumerate(chunk):
            if serialized['bf16'][i] != serialized['hif8'][i] or ids['bf16'][i] != ids['hif8'][i]:
                raise ValueError(f'Paired input mismatch: {row["id"]}')
            if len(ids['bf16'][i]) + 16 > config['max_model_len']:
                raise ValueError(f'Overlength input; truncation is forbidden: {row["id"]}')
            records.append({'id':row['id'],'question_sha256':digest(row),
                'prompt_token_ids':ids['bf16'][i],'prompt_sha256':digest(serialized['bf16'][i])})
    smoke = {'question':'What is 2 + 2?', 'options':['1','4','7','9'], 'language':'en'}
    rendered = render(tokenizers['bf16'],config['family'],prompt_text(smoke),reference_date)
    warmup = tokenizers['bf16'].encode(rendered,add_special_tokens=False)
    return records, warmup


def engine_options(config, precision):
    options = dict(model=str(checkpoint_path(config,precision)),dtype='bfloat16',trust_remote_code=True,
        tensor_parallel_size=config['tensor_parallel_size'],distributed_executor_backend='mp',
        max_model_len=config['max_model_len'],max_num_seqs=4,
        max_num_batched_tokens=config['max_num_batched_tokens'],
        kv_cache_memory_bytes=config['kv_cache_memory_bytes'],gpu_memory_utilization=.4,
        enforce_eager=True,async_scheduling=False,enable_prefix_caching=False,
        enable_chunked_prefill=True,generation_config='vllm',seed=42)
    family = config['family']
    # Native MoE classes load uint8 tensors and fixed scales from hif8_metadata.
    # They do not use ModelSlim's quant_model_description.json adapter.
    if precision == 'hif8' and family not in ('gptoss', 'minimax'):
        options['quantization'] = 'ascend'
    if family == 'minimax' and precision == 'bf16':
        options['hf_overrides'] = dict(architectures=['MiniMaxM2BF16ReferenceForCausalLM'],
            quantization_config=None,use_mtp=False,num_mtp_modules=0,mtp_transformer_layers=0)
    if family == 'gemma4':
        options['limit_mm_per_prompt'] = {'image':0,'video':0}
    return options


def sampling_options(family):
    options = dict(temperature=0,seed=42,max_tokens=16,skip_special_tokens=True,
                   bad_words=['<think>','</think>'])
    if family == 'gptoss':
        options['stop_token_ids'] = [200002,199999,200012]
    elif family == 'gemma4':
        options['stop_token_ids'] = [1,106,50]
    return options
