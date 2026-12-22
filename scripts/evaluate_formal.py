#!/usr/bin/env python3
"""Prepare, run, resume and score the formal BF16/HiF8 comparison."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from formal_eval_protocol import paired_inputs, resolved_model_paths
from formal_eval_worker import process_identity,validate_batch
from formal_eval_resources import resource_snapshot, can_place_job
from knowledge_reasoning_data import atomic_json,digest,read_jsonl,score_predictions,write_jsonl

REPO=Path(__file__).resolve().parents[1]
DATA=REPO/'evaluation/datasets/knowledge-reasoning-50k'
DEFAULT_ROOT=REPO/'evaluation/runs/knowledge-reasoning-50k'
PYTHON='python'


def read(path,default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def device_layout(tp, instances_per_device=1, device_pool='split'):
    if tp not in (1,2,4,8) or instances_per_device not in (1,2) or device_pool not in ('split','all'):
        raise ValueError('Unsupported NPU placement')
    width=16 if device_pool=='all' else 8
    replicas=width//tp
    return {precision:[list(range((0 if precision=='bf16' or device_pool=='all' else 8)+(part%replicas)*tp,
                                 (0 if precision=='bf16' or device_pool=='all' else 8)+(part%replicas+1)*tp))
                       for part in range(replicas*instances_per_device)]
            for precision in ('bf16','hif8')}


def prepare(root,selected=None,dataset=None,instances_per_device=1,device_pool='split',runtime_overrides=None):
    dataset=Path(dataset or DATA).resolve()
    registry=read(REPO/'configs/models/registry.json')
    names=selected or registry['evaluation_order']
    if not set(names)<=set(registry['evaluation_order']):
        raise ValueError('Unknown formal model')
    runtime_overrides=runtime_overrides or {}
    if set(runtime_overrides)-set(names):
        raise ValueError('Runtime overrides refer to an unselected model')
    for slug, overrides in runtime_overrides.items():
        if slug!='minimax-m2.7' or set(overrides)-{'max_num_batched_tokens','runtime_profile'}:
            raise ValueError('Only explicit MiniMax performance settings may be overridden')
        if 'max_num_batched_tokens' in overrides and overrides['max_num_batched_tokens'] not in (256,1024,2048,4096,8192):
            raise ValueError('Unsupported MiniMax prefill budget')
    manifest=read(dataset/'manifest.json')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        old=read(root/'plan.json')
        if (old['models'] != names or old.get('runtime_overrides', {}) != runtime_overrides):
            raise ValueError('Existing comparison has another dataset/model selection')
        print('Existing frozen plan:',root,flush=True)
        return old
    questions=read_jsonl(dataset/'questions.jsonl')
    if len(questions)!=manifest['count']:
        raise ValueError('Dataset manifest count mismatch')
    # This snapshot is the runtime of this comparison, not another model variant.
    runtime=root/'runtime'
    for folder in ('scripts','src'):
        destination=runtime/folder
        if destination.exists():
            raise FileExistsError(f'Incomplete preparation at {runtime}; inspect before replacing')
        shutil.copytree(REPO/folder,destination,ignore=shutil.ignore_patterns('__pycache__'))
    frozen={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime.rglob('*')
            if p.is_file() and p.suffix in ('.py','.sh','.so')}
    for name in ('env_formal.sh', 'env_paths.sh', 'env_common.sh', 'env_910c.sh'):
        path=REPO/'scripts'/name
        frozen[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    jobs=[]
    for model_index,slug in enumerate(names):
        config=read(REPO/'configs/models'/slug/'config.json') | runtime_overrides.get(slug,{})
        config=resolved_model_paths(config)
        inputs,warmup=paired_inputs(config,questions,'2026-10-01')
        output=root/slug;output.mkdir(exist_ok=True)
        input_path=output/'paired-inputs.jsonl';write_jsonl(input_path,inputs)
        tp=config['tensor_parallel_size'];layout=device_layout(tp,instances_per_device,device_pool)
        parts=len(layout['bf16'])
        sharing=dict(group='formal-'+digest(str(root))[:12],max_instances_per_device=2,
                     reservation_mib=config.get('sharing_reservation_mib',28*1024),headroom_mib=2*1024)
        contract=digest({'config':config,'dataset':digest(manifest),'inputs':digest(inputs),
            'runtime':frozen,'batch_size':4,'thinking':False,'max_output_tokens':16})
        for precision in ('bf16','hif8'):
            for part in range(parts):
                directory=output/precision/f'part-{part}'
                directory.mkdir(parents=True,exist_ok=True)
                port=30000+200*len(jobs)
                job=dict(id=f'{slug}-{precision}-{part}',model=slug,precision=precision,
                    config=config,devices=layout[precision][part],parts=parts,part=part,
                    directory=str(directory),inputs=str(input_path),inputs_sha256=digest(inputs),
                    warmup=warmup,contract=contract,source_sha256=frozen,runtime=str(runtime),
                    npu_ports=f'{port}-{port+99}',host_ports=f'{port+100}-{port+199}')
                if instances_per_device==2:
                    job['device_sharing']=sharing
                path=directory/'job.json';atomic_json(path,job)
                jobs.append({'model':slug,'path':str(path),'id':job['id']})
        atomic_json(output/'input-validation.json',dict(passed=True,count=len(inputs),
            identical_bf16_hif8_prompts=True,identical_token_ids=True,batch_size=4,
            max_prompt_tokens=max(len(r['prompt_token_ids']) for r in inputs),
            min_prompt_tokens=min(len(r['prompt_token_ids']) for r in inputs),contract=contract))
        print(slug,'paired inputs verified',len(inputs),flush=True)
    plan=dict(models=names,jobs=jobs,created_unix=time.time(),dataset=str(dataset),
        dataset_manifest_sha256=digest(manifest),questions=len(questions),batch_size=4,
        thinking=False,max_output_tokens=16,devices=list(range(16)),max_attempts=3,
        scheduling='device reservations; launch the next eligible job on released chips; disjoint BS4 groups',
        runtime=str(runtime),source_sha256=frozen,score_interval_seconds=600)
    plan.update(instances_per_device=instances_per_device,device_pool=device_pool)
    if runtime_overrides:
        plan['runtime_overrides']=runtime_overrides
    if instances_per_device==2:
        plan['timing_regimes']=dict(initial='up to two instances per chip from startup',
            interpretation='Generation time includes co-resident contention; not isolated model throughput')
        plan['scheduling']='At most two owned instances per chip with peak-memory reservations; BF16 before HiF8, released slots advance automatically'
    atomic_json(root/'plan.json',plan)
    return plan


def score(root,slug):
    plan=read(root/'plan.json');questions=read_jsonl(Path(plan['dataset'])/'questions.jsonl')
    answers=read_jsonl(Path(plan['dataset'])/'answers.jsonl')
    complete=True;results={};timings={};by_precision={};input_cache={}
    for precision in ('bf16','hif8'):
        rows=[];seconds=0.;gids=set()
        for descriptor in plan['jobs']:
            if descriptor['model']!=slug:
                continue
            job=read(descriptor['path'])
            if job['precision']!=precision:
                continue
            directory=Path(job['directory'])
            if job['inputs'] not in input_cache:
                input_cache[job['inputs']]=read_jsonl(job['inputs'])
                if digest(input_cache[job['inputs']])!=job['inputs_sha256']:
                    raise ValueError('Frozen paired inputs changed while scoring')
            inputs=input_cache[job['inputs']]
            state=read(directory/'status.json',{})
            if state.get('status')!='complete':
                complete=False
            for path in sorted((directory/'batches').glob('*.json')):
                batch=read(path);gid=batch['gid']
                if gid in gids or gid%job['parts']!=job['part']:
                    raise ValueError('Duplicate/misassigned inference batch')
                validate_batch(batch,job['contract'],gid,inputs)
                gids.add(gid);seconds+=batch['seconds'];rows.extend(batch['predictions'])
            if state.get('status')=='complete':
                before=read(directory/'audit-before.json');after=read(directory/'audit-after.json')
                if before is None or before!=after:
                    raise ValueError('Missing/changed static precision audit')
        result=score_predictions(questions,answers,rows,require_complete=False)
        complete=complete and result['complete']
        results[precision]=result
        by_precision[precision]={r['id']:r for r in rows}
        timings[precision]=dict(questions=len(rows),inference_seconds=seconds,
            questions_per_second=len(rows)/seconds if seconds else None,
            output_tokens=sum(len(r['token_ids']) for r in rows),
            output_tokens_per_second=sum(len(r['token_ids']) for r in rows)/seconds if seconds else None)
    paired=set(by_precision['bf16']) & set(by_precision['hif8'])
    if any(by_precision['bf16'][i]['prompt_sha256']!=by_precision['hif8'][i]['prompt_sha256'] for i in paired):
        raise ValueError('BF16/HiF8 prompt mismatch')
    report=dict(model=slug,complete=complete,questions=plan['questions'],batch_size=4,thinking=False,
        precision_results=results,speed=timings,paired_questions=len(paired),
        timing_scope='sum of measured BS4 generation calls; prefill and lazy capture included; model loading, pilot, audit and file I/O excluded',
        accuracy_scope='one checkpoint/runtime per model; raw correct/total, no weighted task or version averages')
    if plan.get('timing_regimes'):
        report['timing_regimes']=plan['timing_regimes']
        report['isolated_speed_comparison']=False
    manifest=read(Path(plan['dataset'])/'manifest.json',{})
    prefix_count=manifest.get('retained_prefix_count',0)
    if prefix_count:
        subset=questions[:prefix_count];ids={r['id'] for r in subset}
        subset_answers=[r for r in answers if r['id'] in ids]
        report['original_subset']={p:score_predictions(subset,subset_answers,
            [by_precision[p][i] for i in ids if i in by_precision[p]],require_complete=False)
            for p in ('bf16','hif8')}
    if complete:
        bf=results['bf16']['metrics']['overall'];hi=results['hif8']['metrics']['overall']
        loss=(bf['correct']-hi['correct'])*100/plan['questions']
        report.update(hif8_minus_bf16_pp=-loss,accuracy_passed=(bf['correct']-hi['correct'])*200<plan['questions'],
            throughput_ratio=timings['hif8']['questions_per_second']/timings['bf16']['questions_per_second'])
    atomic_json(root/slug/'comparison.json',report)
    report_status='已完成' if complete else ('已暂停' if slug in plan.get('paused_models',[]) else '进行中')
    lines=[f'# {slug} 正式版：知识与推理对比','',
        f'状态：{report_status}。BS4、关闭思考、目标 {plan["questions"]} 题。','',
        '| 范围 | BF16 正确 / 已评分 | HiF8 正确 / 已评分 |','| --- | ---: | ---: |']
    for key in ('overall','domain/chinese','domain/knowledge','domain/mathematics'):
        values=[results[p]['metrics'].get(key,{'correct':0,'questions':0}) for p in ('bf16','hif8')]
        lines.append(f'| {key} | {values[0]["correct"]}/{values[0]["questions"]} | {values[1]["correct"]}/{values[1]["questions"]} |')
    if complete:
        lines+=['',f'HiF8 − BF16：{report["hif8_minus_bf16_pp"]:+.4f} 个百分点；整体单向下降 <0.5pp：{report["accuracy_passed"]}。',
            f'累计推理吞吐 BF16 {timings["bf16"]["questions_per_second"]:.4f} 题/s，HiF8 {timings["hif8"]["questions_per_second"]:.4f} 题/s，比值 {report["throughput_ratio"]:.4f}×。']
    lines+=['','原始输出、格式不合格计数及每题配对见 `comparison.json` 和各分片 `batches/`。',
            '该分层子集用于量化比较，不是上游完整榜单成绩。未完成时不做最终精度验收。','']
    if plan.get('timing_regimes'):
        lines+=['本轮采用每片最多两个实例，调用耗时包含共卡资源竞争。',
                '累计吞吐比只描述本次执行，不能当作同等独占资源下的模型速度比。','']
    (root/slug/'report.md').write_text('\n'.join(lines))
    return report


def launch(job_path,attempt):
    job=read(job_path);directory=Path(job['directory'])
    worker_script=job.get('worker_script',str(Path(job['runtime'])/'scripts/formal_eval_worker.py'))
    if 'worker_script' in job:
        expected=job['source_sha256'].get(worker_script)
        if expected is None:
            raise ValueError('Continuation worker is missing or changed')
    command=['bash','-c',
        'source "$1" "$2" "$3"; export ASCEND_RT_VISIBLE_DEVICES="$4"; '
        'export HCCL_NPU_SOCKET_PORT_RANGE="$5" HCCL_HOST_SOCKET_PORT_RANGE="$6"; '
        'export PYTHONPATH="$7/src:$7/scripts:$PYTHONPATH"; exec "$8" -u "${10}" --job "$9"',
        'formal-eval',str(REPO/'scripts/env_formal.sh'),job['config']['family'],job['precision'],
        ','.join(map(str,job['devices'])),job['npu_ports'],job['host_ports'],job['runtime'],PYTHON,str(job_path),worker_script]
    with (directory/f'attempt-{attempt}.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    atomic_json(directory/'attempt.json',{'attempt':attempt,'launcher':process_identity(process.pid),
                                        'started_unix':time.time()})
    return process


def manage(root):
    plan=read(root/'plan.json')
    guard=(root/'manager.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic_json(root/'manager-process.json',process_identity())
    children={}
    try:
        completed_reports=set();last_scored={};progress={}
        while True:
            pending=[];terminal=[];paused=[];live=0;occupied=set();active_models=set();reservations=[]
            states_by_model={slug:[] for slug in plan['models']}
            progress={slug:{'bf16_questions':0,'hif8_questions':0} for slug in plan['models']}
            # First discover every surviving worker, including later models.
            # A completed status is not yet release of its NPU process.
            for entry in plan['jobs']:
                job=read(entry['path']);directory=Path(job['directory'])
                sharing=plan.get('device_sharing_overrides',{}).get(entry['id'])
                if sharing is not None:
                    # Controller-only placement metadata never changes the
                    # frozen worker contract or its committed BF16 batches.
                    job={**job,'device_sharing':sharing}
                attempt=read(directory/'attempt.json',{})
                if entry['id'] in children:
                    children[entry['id']].poll()
                worker=read(directory/'process.json')
                alive=any(identity and process_identity(identity['pid'])==identity
                          for identity in (attempt.get('launcher'),worker))
                state=read(directory/'status.json',{})
                states_by_model[entry['model']].append(state.get('status'))
                if job.get('precision') in ('bf16','hif8'):
                    progress[entry['model']][job['precision']+'_questions']+=state.get('questions',0)
                if alive:
                    live+=1;occupied.update(job.get('devices',[]));active_models.add(entry['model'])
                    reservations.append({'job':job,'owners':[attempt.get('launcher'),worker]})
                elif state.get('status')=='complete':
                    continue
                elif entry['model'] in plan.get('paused_models',[]):
                    paused.append(entry['id'])
                elif attempt.get('attempt',0)>=job.get('max_attempts',plan['max_attempts']):
                    terminal.append(entry['id'])
                else:
                    pending.append((entry,job,attempt.get('attempt',0)+1))
            waiting=[];resource_error=None
            try:
                resources=resource_snapshot()
                occupied.update(resources['busy_devices'])
            except Exception as exc:
                resource_error=repr(exc)
            for entry,job,attempt in pending:
                devices=set(job.get('devices',[]))
                if resource_error or not can_place_job(job,reservations,resources):
                    waiting.append(entry['id']);continue
                children[entry['id']]=launch(entry['path'],attempt)
                reservations.append({'job':job,'owners':[process_identity(children[entry['id']].pid)]})
                occupied.update(devices);active_models.add(entry['model']);live+=1
                print('started',entry['id'],'attempt',attempt,flush=True)
                time.sleep(1)
            for slug in plan['models']:
                if slug in completed_reports:
                    continue
                states=states_by_model[slug]
                finished=bool(states) and all(s=='complete' for s in states)
                # Scheduling is O(workers), independent of the number of saved answers.
                # Read/audit all batches on completion or at most once every 10 minutes.
                if not finished and (slug not in active_models or
                        time.monotonic()-last_scored.get(slug,0)<plan.get('score_interval_seconds',600)):
                    continue
                report=score(root,slug)
                last_scored[slug]=time.monotonic()
                if report.get('complete'):
                    completed_reports.add(slug)
            models=[slug for slug in plan['models'] if slug in active_models]
            current=progress.get(models[0],{}) if len(models)==1 else {}
            atomic_json(root/'status.json',dict(status='running',models=models,
                model=models[0] if len(models)==1 else None,live_workers=live,
                occupied_devices=sorted(occupied),progress_by_model=progress,
                paused_models=plan.get('paused_models',[]),paused_jobs=paused,
                waiting_jobs=waiting,terminal_failures=terminal,resource_error=resource_error,
                updated_unix=time.time(),**current))
            if live==0 and not waiting:
                break
            time.sleep(10)
        atomic_json(root/'status.json',{'status':'failed' if terminal else ('paused' if paused else 'complete'),
            'failed_jobs':terminal,'paused_models':plan.get('paused_models',[]),'paused_jobs':paused,
            'progress_by_model':progress,'finished_unix':time.time()})
    finally:
        guard.close()


def supervise(root):
    guard=(root/'supervisor.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic_json(root/'supervisor-process.json',process_identity())
    restarts=0
    child=None
    try:
        while True:
            if child is not None:
                child.poll()
            state=read(root/'status.json',{})
            if state.get('status') in ('complete','failed','paused'):
                return
            manager=read(root/'manager-process.json')
            alive=manager and process_identity(manager['pid'])==manager
            if not alive:
                if restarts>=5:
                    atomic_json(root/'supervisor-error.json',{'error':'Manager restart limit reached'})
                    return
                with (root/'manager.log').open('a') as log:
                    child=subprocess.Popen([PYTHON,str(Path(__file__).resolve()),'manage','--root',str(root)],
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                restarts+=1
                atomic_json(root/'supervisor-state.json',{'manager_launches':restarts,
                    'manager':process_identity(child.pid),'updated_unix':time.time()})
            time.sleep(10)
    finally:
        guard.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','manage','supervise','status','score'])
    parser.add_argument('--model',action='append')
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--dataset',type=Path,help='Frozen dataset directory; use a distinct --root')
    parser.add_argument('--background',action='store_true')
    parser.add_argument('--instances-per-device',type=int,choices=(1,2),default=1,
                        help='Explicit instance limit per NPU chip; only applies to a new plan')
    parser.add_argument('--device-pool',choices=('split','all'),default='split',
                        help='Split 8+8 chips by precision, or queue both precisions over all 16 chips')
    args=parser.parse_args();root=args.root.resolve()
    if args.action in ('prepare','run'):
        prepare(root,args.model,args.dataset,args.instances_per_device,args.device_pool)
    if args.action=='run':
        if args.background:
            with (root/'manager.log').open('a') as log:
                process=subprocess.Popen([PYTHON,str(Path(__file__).resolve()),'supervise','--root',str(root)],
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            print(json.dumps({'manager_pid':process.pid,'root':str(root)}))
        else:manage(root)
    elif args.action=='manage':manage(root)
    elif args.action=='supervise':supervise(root)
    elif args.action=='status':print(json.dumps(read(root/'status.json',{}),ensure_ascii=False,indent=2))
    elif args.action=='score':
        for slug in args.model or read(root/'plan.json')['models']:
            report=score(root,slug)
            print(slug,report['complete'],report.get('hif8_minus_bf16_pp'))


if __name__=='__main__':main()
