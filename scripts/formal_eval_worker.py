#!/usr/bin/env python3
"""Restartable BS4 inference worker for one formal model and precision."""
import argparse
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import threading
import time

from knowledge_reasoning_data import atomic_json,digest,parse_answer,read_jsonl
from formal_eval_protocol import checkpoint_path,engine_options,sampling_options,THINKING_MARKERS


def process_identity(pid=None):
    pid=pid or os.getpid()
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':
            return None
        return {'pid':pid,'start_ticks':int(fields[19])}
    except (FileNotFoundError,ProcessLookupError):
        return None


def validate_batch(row,contract,gid,inputs):
    expected=inputs[gid*4:gid*4+4]
    if row['contract']!=contract or row['gid']!=gid or len(row['predictions'])!=len(expected):
        raise ValueError('Batch contract changed on resume')
    for output,source in zip(row['predictions'],expected,strict=True):
        if any(output[key]!=source[key] for key in ('id','question_sha256','prompt_sha256')):
            raise ValueError('Cached response belongs to another prompt')
    if row['seconds']<=0:
        raise ValueError('Invalid inference duration')


def run(job_path):
    job=json.loads(job_path.read_text())
    directory=Path(job['directory']);directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    process=process_identity()
    atomic_json(directory/'process.json',process)
    state={'status':'loading','process':process,'attempt_started_unix':time.time(),'completed_groups':0}
    stop=threading.Event()
    def heartbeat():
        while not stop.wait(5):
            atomic_json(directory/'heartbeat.json',{'unix':time.time(),'process':process})
    threading.Thread(target=heartbeat,daemon=True).start()
    atomic_json(directory/'status.json',state)
    try:
        inputs=read_jsonl(job['inputs'])
        if digest(inputs)!=job['inputs_sha256']:
            raise ValueError('Frozen paired inputs changed')
        config=job['config'];family=config['family'];precision=job['precision']
        checkpoint=checkpoint_path(config,precision)
        all_gids=list(range(job['part'],(len(inputs)+3)//4,job['parts']))
        allowed_gids=set(all_gids)
        contract=job['contract']
        batches=directory/'batches';batches.mkdir(exist_ok=True)
        done={}
        for path in batches.glob('*.json'):
            row=json.loads(path.read_text());gid=row['gid']
            if gid not in allowed_gids or gid in done:
                raise ValueError('Overlapping/foreign batch on resume')
            validate_batch(row,contract,gid,inputs);done[gid]=row
        pending=[g for g in all_gids if g not in done]
        completed_questions=sum(len(r['predictions']) for r in done.values())
        inference_seconds=sum(r['seconds'] for r in done.values())
        state.update(completed_groups=len(done),total_groups=len(all_gids),
                     questions=completed_questions,inference_seconds=inference_seconds)
        atomic_json(directory/'status.json',state)
        if not pending:
            state.update(status='complete',finished_unix=time.time())
            return
        import torch_npu  # noqa: F401
        from vllm import LLM,SamplingParams
        from formal_eval_audit import audit,configure,forbid_dynamic
        load_started=time.perf_counter()
        llm=LLM(**engine_options(config,precision))
        state['loading_seconds']=time.perf_counter()-load_started
        if precision=='hif8':
            llm.apply_model(forbid_dynamic)
        installation=llm.apply_model(partial(configure,family=family,precision=precision,
                                             runtime_profile=config.get('runtime_profile')))
        atomic_json(directory/'runtime-installation.json',installation)
        params=SamplingParams(**sampling_options(family))
        warmup=llm.generate([{'prompt_token_ids':job['warmup']}]*4,params,use_tqdm=False)
        tokenizer=llm.get_tokenizer()
        warmtext=[o.outputs[0].text for o in warmup]
        if any(parse_answer(t) is None for t in warmtext):
            raise ValueError(f'Non-thinking option-format pilot failed: {warmtext}')
        audit_fn=partial(audit,family=family,precision=precision)
        initial=llm.apply_model(audit_fn)
        atomic_json(directory/'audit-before.json',initial)
        state['status']='running';atomic_json(directory/'status.json',state)
        for index,gid in enumerate(pending):
            chunk=inputs[gid*4:gid*4+4]
            llm.reset_prefix_cache()
            started=time.perf_counter()
            outputs=llm.generate([{'prompt_token_ids':r['prompt_token_ids']} for r in chunk],params,use_tqdm=False)
            elapsed=time.perf_counter()-started
            predictions=[]
            for source,result in zip(chunk,outputs,strict=True):
                out=result.outputs[0]
                raw=tokenizer.decode(out.token_ids,skip_special_tokens=False)
                violation = any(marker in raw for marker in THINKING_MARKERS)
                predictions.append({k:source[k] for k in ('id','question_sha256','prompt_sha256')} |
                    dict(text=out.text,raw_text=raw,token_ids=list(out.token_ids),finish_reason=out.finish_reason,
                         input_tokens=len(source['prompt_token_ids'])))
                if violation:
                    # Keep the complete bounded output; it earns zero, never a
                    # recovered final answer. Sampling and thinking mode stay fixed.
                    predictions[-1]['protocol_violation'] = 'thinking_output'
            record={'contract':contract,'gid':gid,'seconds':elapsed,'predictions':predictions}
            validate_batch(record,contract,gid,inputs)
            if (index+1)%64==0 or index==len(pending)-1:
                current=llm.apply_model(audit_fn)
                if current!=initial:
                    raise ValueError('Static precision/scales changed during inference')
                atomic_json(directory/'audit-after.json',current)
            atomic_json(batches/f'{gid:06d}.json',record)
            done[gid]=record
            completed_questions+=len(predictions);inference_seconds+=elapsed
            state.update(completed_groups=len(done),questions=completed_questions,
                inference_seconds=inference_seconds,updated_unix=time.time())
            atomic_json(directory/'status.json',state)
            if len(done)%16==0:
                print(precision,job['part'],len(done),len(all_gids),flush=True)
        state.update(status='complete',finished_unix=time.time())
    except BaseException as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}',finished_unix=time.time())
        raise
    finally:
        stop.set();atomic_json(directory/'status.json',state);lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    run(parser.parse_args().job)
