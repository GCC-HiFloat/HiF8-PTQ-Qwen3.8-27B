"""Task adapter with immutable BS4 batches and audited crash recovery."""
from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

from lm_eval.models.vllm_causallms import VLLM
from lm_eval.models.utils import Collator
from paired_eval_generation import generation_record, scoring_generation
from paired_eval_state import BatchJournal, atomic, digest, read


def audit_functions(family, precision):
    from functools import partial
    from formal_eval_audit import audit
    verify = partial(audit, family=family, precision=precision)
    return verify, verify


def direct_prompt(tokenizer, family, text):
    from formal_eval_protocol import render
    return render(tokenizer, family, text, "2026-10-01")


class PairedVLLM(VLLM):
    def __init__(self, *, family, precision, **kwargs):
        self.family, self.precision = family, precision
        super().__init__(**kwargs)
        install, self.audit_fn = audit_functions(family, precision)
        self.initial_audit = self.model.apply_model(install)
        self.task_dir = None

    def verify_audit(self):
        current = self.model.apply_model(self.audit_fn)
        if current != self.initial_audit:raise ValueError('Model parameters/static scales/KV audit changed')
        return current

    def pilot(self, directory):
        from vllm import SamplingParams
        import math
        questions = ['What is 2 + 2? Answer with the number only.', 'Translate apple into Chinese. Answer only with the translation.',
                     'What is 2 + 2? Answer with the number only.', 'Translate apple into Chinese. Answer only with the translation.']
        prompts = [direct_prompt(self.tokenizer, self.family, q) for q in questions]
        tokens = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        result = self.model.generate([{'prompt_token_ids': p} for p in tokens],
            SamplingParams(temperature=0, seed=42, max_tokens=64, bad_words=['<think>', '</think>'],
                stop_token_ids=([200002, 199999, 200012] if self.family == 'gptoss'
                                else [1, 106, 50] if self.family == 'gemma4' else None)), use_tqdm=False)
        answers = [x.outputs[0].text.strip() for x in result]
        raw = [self.tokenizer.decode(x.outputs[0].token_ids, skip_special_tokens=False) for x in result]
        semantic = ['4' in answers[0], '苹果' in answers[1], '4' in answers[2], '苹果' in answers[3]]
        nonthinking = all('<think>' not in t and '</think>' not in t and '<|channel|>analysis' not in t
                         and '<|channel>thought' not in t for t in raw)
        ll = self.model.generate([{'prompt_token_ids': p} for p in tokens],
            SamplingParams(temperature=0, seed=42, prompt_logprobs=1, max_tokens=1, detokenize=False), use_tqdm=False)
        finite = all(len(r.prompt_logprobs) == len(ids) and all(math.isfinite(r.prompt_logprobs[i][ids[i]].logprob)
                     for i in range(1, len(ids))) for r, ids in zip(ll, tokens))
        passed = all(semantic) and nonthinking and finite and all(x.outputs[0].finish_reason == 'stop' for x in result)
        report = {'passed': passed, 'family': self.family, 'precision': self.precision, 'batch_size': 4,
                  'answers': answers, 'prompt_logprobs_finite': finite, 'nonthinking': nonthinking,
                  'audit': self.verify_audit(), 'finished_unix': time.time()}
        atomic(Path(directory)/'pilot.json', report)
        if not passed:raise ValueError('Generation/loglikelihood pilot failed')

    def begin_task(self, directory, contract):
        self.task_dir = Path(directory);self.task_dir.mkdir(parents=True, exist_ok=True)
        self.journal = BatchJournal(self.task_dir/'batch-cache', contract)
        self.batch_index = 0;self.requests_done = 0;self.new_batches = 0
        self.started = time.monotonic();self.contract = contract
        self.verify_audit()

    def input_contract(self, requests, kind):
        record = {'request_type': kind, 'requests': len(requests),
                  'arguments_sha256': digest([r.args for r in requests]), 'contract': self.contract}
        path = self.task_dir/'inputs.json'
        old = read(path)
        if old and old != record:raise ValueError('Task input/fewshot/order changed on resume')
        atomic(path, record)
        # Sibling precision is a cross-check, never a dependency on its scores.
        other = 'hif8' if self.precision == 'bf16' else 'bf16'
        sibling = self.task_dir.parent.parent/other/self.task_dir.name/'inputs.json'
        peer = read(sibling) if self.task_dir.parent.name == self.precision else {}
        if peer and peer != record:raise ValueError('BF16/HiF8 paired task inputs differ')

    def _batch(self, key, compute):
        index = self.batch_index
        cached = self.journal.cached(index, key)
        if cached is None:
            cached = compute()
            self.journal.stage(index, key, cached)
            self.new_batches += 1
            if len(self.journal.pending) >= 64:self.journal.commit(self.verify_audit())
        self.batch_index += 1
        self.requests_done += len(cached)
        atomic(self.task_dir/'progress.json', {'status': 'running', 'batches_seen': self.batch_index,
            'committed_batches': len(self.journal.state['batches']), 'requests_done': self.requests_done,
            'new_batches': self.new_batches, 'elapsed_seconds': time.monotonic()-self.started, 'updated_unix': time.time()})
        return cached

    def loglikelihood(self, requests, disable_tqdm=False):
        self.input_contract(requests, 'loglikelihood')
        return super().loglikelihood(requests, disable_tqdm=disable_tqdm)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        ordered = Collator(requests, sort_fn=lambda x: (-len(x[1]+x[2]), tuple(x[1]+x[2])))
        results = []
        for chunk in ordered.get_batched(n=4, batch_fn=None):
            inputs, lengths = [], []
            for _, context, continuation in chunk:
                if len(context+continuation) > self.max_length-1:
                    raise ValueError('Unexpected overlength likelihood prompt; refusing silent truncation')
                inputs.append(context+continuation);lengths.append(len(context))
            def calculate():
                outputs = super(PairedVLLM, self)._model_generate(inputs, generate=False)
                return [self._parse_logprobs(ids, out, length) for ids, out, length in zip(inputs, outputs, lengths)]
            values = self._batch({'kind': 'loglikelihood', 'ids': inputs, 'context_lengths': lengths}, calculate)
            results.extend((float(v[0]), bool(v[1])) for v in values)
        return ordered.get_original(results)

    def generate_until(self, requests, disable_tqdm=False):
        rendered = []
        for r in requests:
            text, kwargs = r.args
            kwargs = {**kwargs, 'bad_words': ['<think>', '</think>']}
            if self.family == 'gptoss':kwargs['stop_token_ids'] = [200002, 199999, 200012]
            if self.family == 'gemma4':kwargs['stop_token_ids'] = [1, 106, 50]
            prompt = direct_prompt(self.tokenizer, self.family, text)
            if len(self.tokenizer.encode(prompt, add_special_tokens=False))+kwargs.get('max_gen_toks', 256) > self.max_length:
                raise ValueError('Unexpected overlength generation prompt; refusing silent truncation')
            rendered.append(replace(r, arguments=(prompt, kwargs)))
        self.input_contract(rendered, 'generate_until_direct_nonthinking')
        return super().generate_until(rendered, disable_tqdm=disable_tqdm)

    def _model_generate(self, requests, generate=False, sampling_params=None):
        if not generate:return super()._model_generate(requests, generate, sampling_params)
        params = sampling_params if isinstance(sampling_params, list) else [sampling_params]*len(requests)
        key = {'kind': 'generate_until', 'ids': requests, 'params': [repr(p) for p in params]}
        def calculate():
            outputs = super(PairedVLLM, self)._model_generate(requests, generate, sampling_params)
            return [generation_record(output.outputs[0], self.tokenizer) for output in outputs]
        values = self._batch(key, calculate)
        return [SimpleNamespace(outputs=[SimpleNamespace(**scoring_generation(value, self.tokenizer))])
                for value in values]

    def finish_task(self):
        self.journal.commit(self.verify_audit())
        return {'batches': self.batch_index, 'requests': self.requests_done,
                'audit_sha256': digest(self.initial_audit), 'elapsed_seconds': time.monotonic()-self.started}
