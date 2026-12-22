#!/usr/bin/env python3
"""Build a 3,000-question, answer-only paired comparison from cached open datasets."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from knowledge_reasoning_data import (atomic_json, balanced_select, digest,
    question_fingerprint, read_jsonl, write_jsonl)

REPO = Path(__file__).resolve().parents[1]
DATA = Path('eval_data')
CHINESE = ('ancient_chinese modern_chinese chinese_history chinese_literature '
           'high_school_politics philosophy professional_law jurisprudence international_law '
           'chinese_civil_service_exam security_study economics professional_medicine '
           'traditional_chinese_medicine computer_science machine_learning astronomy '
           'high_school_physics high_school_chemistry high_school_biology').split()
CMATH = ('college_mathematics high_school_mathematics college_actuarial_science '
         'college_medical_statistics logical').split()
MMATH = ('college_mathematics high_school_mathematics abstract_algebra '
         'high_school_statistics formal_logic').split()
KNOWLEDGE = ('college_physics college_chemistry college_biology college_medicine '
             'professional_medicine clinical_knowledge machine_learning college_computer_science '
             'electrical_engineering virology professional_law econometrics').split()
DEFAULT_QUOTAS = {'cmmlu_chinese': 1000, 'cmmlu_math': 500,
                  'mmlu_math': 500, 'mmlu_knowledge': 804, 'gpqa_diamond': 196}
MISSING_IMAGE = re.compile(r'如图|下图|见图|右图|左图|图示|\\includegraphics|'
                          r'(?:shown|illustrated)\s+in\s+(?:the\s+)?(?:figure|diagram)|'
                          r'following\s+(?:graph|diagram)', re.IGNORECASE)


def prepare(output, quota_path=None, extend=None, *, gpqa_data):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite a frozen dataset')
    quotas = json.loads(quota_path.read_text()) if quota_path else dict(DEFAULT_QUOTAS)
    if set(quotas) != set(DEFAULT_QUOTAS) or any(not isinstance(n, int) or n < 0 for n in quotas.values()):
        raise ValueError('Expected nonnegative quotas for all five source groups')
    sources, pool, exclusions = {}, [], []
    def source(path, url, revision=None):
        sources[str(path)] = {'url': url, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'bytes': path.stat().st_size, 'revision': revision}
    def add(source_name, subject, source_id, question, options, answer, language, domain, group):
        record = dict(id=f'{source_name}/{subject}/{source_id}', source=source_name, split='test',
            subject=subject, source_id=str(source_id), question=question, options=options,
            answer=answer, language=language, domain=domain, group=group)
        if (not isinstance(question, str) or not question.strip() or len(options) != 4
                or any(not isinstance(o, str) or not o.strip() for o in options)
                or answer not in 'ABCD' or len(answer) != 1):
            raise ValueError(f'Malformed source record: {record["id"]}')
        reason = None
        if len(set(o.strip() for o in options)) != 4:
            reason = 'duplicate options'
        elif source_name != 'gpqa_diamond' and MISSING_IMAGE.search(question):
            reason = 'question references an unavailable figure'
        if reason:
            exclusions.append({'id': record['id'], 'reason': reason})
        else:
            pool.append(record)
        return record if reason is None else None
    cmmlu = DATA/'qwen35_eight/cmmlu/raw/test'
    for subject in CHINESE + CMATH:
        path = cmmlu/f'{subject}.csv'
        source(path, 'https://github.com/haonan-li/CMMLU')
        with path.open(encoding='utf-8-sig', newline='') as f:
            for index, row in enumerate(csv.DictReader(f)):
                math = subject in CMATH
                add('cmmlu', subject, row.get('', str(index)), row['Question'],
                    [row[l] for l in 'ABCD'], row['Answer'].strip(), 'zh',
                    'mathematics' if math else 'chinese', 'cmmlu_math' if math else 'cmmlu_chinese')
    import pyarrow.parquet as pq
    path = DATA/'qwen35_ten/mmlu/all/test-00000-of-00001.parquet'
    revision = (path.parent.parent/'.cache/huggingface/download/all/test-00000-of-00001.parquet.metadata').read_text().splitlines()[0]
    source(path, 'https://huggingface.co/datasets/cais/mmlu', revision)
    subjects = Counter()
    for row in pq.read_table(path).to_pylist():
        subject = row['subject']
        index = subjects[subject]
        subjects[subject] += 1
        if subject not in MMATH + KNOWLEDGE:
            continue
        math = subject in MMATH
        add('mmlu', subject, index, row['question'], row['choices'], chr(65+row['answer']),
            'en', 'mathematics' if math else 'knowledge', 'mmlu_math' if math else 'mmlu_knowledge')
    path = gpqa_data
    source(path, 'https://github.com/idavidrein/gpqa', '56686c06f5e19865c153de0fdb11be3890014df7')
    for row in read_jsonl(path):
        original = [row['Correct Answer']] + [row[f'Incorrect Answer {i}'] for i in (1,2,3)]
        identifier = row['Record ID']
        order = sorted(range(4), key=lambda i: digest(['gpqa-option-order', 42, identifier, i]))
        record = add('gpqa_diamond', row['Subdomain'], identifier, row['Question'],
            [original[i] for i in order], chr(65+order.index(0)), 'en', 'knowledge', 'gpqa_diamond')
        if record is not None:
            record['source_option_order'] = order
    unique, seen = [], {}
    for row in sorted(pool, key=lambda r:r['id']):
        fingerprint = question_fingerprint(row)
        if fingerprint in seen:
            exclusions.append({'id': row['id'], 'reason': 'duplicate question/options',
                               'retained_id': seen[fingerprint]})
        else:
            seen[fingerprint] = row['id']
            unique.append(row)
    pool = unique
    old_rows = read_jsonl(extend/'selection.jsonl') if extend else []
    if extend:
        old = json.loads((extend/'manifest.json').read_text())
        if old['source_files'] != sources:
            raise ValueError('Expansion must use exactly the original source files')
    retained = {r['id'] for r in old_rows}
    selected = []
    for group, count in quotas.items():
        rows = [r for r in pool if r['group'] == group]
        keep = [r['id'] for r in old_rows if r['group'] == group]
        selected.extend(balanced_select(rows, count, 42, keep))
    by_id = {r['id']:r for r in selected}
    # Appending preserves the original question order and all complete BS4 groups.
    selected = [by_id[r['id']] for r in old_rows] + sorted(
        [r for r in selected if r['id'] not in retained], key=lambda r:digest(['order',42,r['id']]))
    if old_rows and len(old_rows) % 4:
        raise ValueError('Expansion requires a previous selection ending on a BS4 boundary')
    output.mkdir(parents=True, exist_ok=True)
    questions = [{k:v for k,v in r.items() if k not in ('answer','source_option_order')}
                 for r in selected]
    answers = [{'id':r['id'], 'answer':r['answer']} for r in selected]
    write_jsonl(output/'questions.jsonl', questions)
    write_jsonl(output/'answers.jsonl', answers)
    write_jsonl(output/'selection.jsonl', selected)
    write_jsonl(output/'pool.jsonl', pool)
    write_jsonl(output/'excluded.jsonl', exclusions)
    counts = {key:dict(Counter(r[key] for r in selected)) for key in ('source','domain','language','group')}
    atomic_json(output/'manifest.json', dict(name='knowledge-reasoning', count=len(selected),
        seed=42, batch_size=4, thinking=False, max_output_tokens=16,
        protocol='source question and options; zero-shot direct answer; strict standalone option label',
        sampling='deterministic label-independent source/subject stratification',
        aggregate='raw correct / total; each question one point; no model-version averaging',
        quotas=quotas, counts=counts, eligible_pool=len(pool), exclusions=len(exclusions),
        source_files=sources, file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.glob('*.jsonl')},
        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        expansion_parent=str(extend) if extend else None,
        scope='Custom paired quantization comparison subset, not official benchmark leaderboard scores',
        source_license_note='Original upstream dataset licenses apply; no claim of relicensing. GPQA is for evaluation only; never add its questions to calibration/training.'))
    print(json.dumps({'output':str(output),'questions':len(selected),'counts':counts,
                      'eligible_pool':len(pool),'excluded':len(exclusions)},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DATA/'knowledge-reasoning')
    p.add_argument('--quotas',type=Path)
    p.add_argument('--extend',type=Path)
    p.add_argument('--gpqa-data',type=Path,required=True,help='GPQA Diamond source JSONL')
    args=p.parse_args()
    prepare(args.output,args.quotas,args.extend,gpqa_data=args.gpqa_data)
