#!/usr/bin/env python3
"""Build a frozen 100k collection and a nested, label-independent 50k evaluation."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from knowledge_reasoning_data import (atomic_json, balanced_select, digest, prompt_text,
                                      read_jsonl, write_jsonl)
from prepare_knowledge_reasoning import CHINESE, CMATH, MMATH, KNOWLEDGE, MISSING_IMAGE

BASE = Path('eval_data')
POOL_QUOTAS = dict(cmmlu=10000, mmlu=10000, mmlu_pro=5000, supergpqa=20000,
                   gpqa_diamond=196, ceval=1000, cmb=22000, logiqa2_zh=10000, aqua_rat=21804)
EVAL_QUOTAS = dict(cmmlu=5000, mmlu=5000, mmlu_pro=2500, supergpqa=10000,
                   gpqa_diamond=196, ceval=500, cmb=11000, logiqa2_zh=5000, aqua_rat=10804)
EXTERNAL_IMAGE = re.compile(r'<img\b|<image>|!\[[^\]]*\]\(|\[image\]|\\includegraphics', re.I)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def norm(text):
    # Case and compatibility glyphs can be significant in scientific answers
    # (m/M, x/X, x²/x2). Only canonical Unicode and whitespace are normalized.
    return ''.join(unicodedata.normalize('NFC', text).split())


def fingerprints(row):
    stem = norm(row['question'])
    full = digest([stem, sorted(norm(o) for o in row['options'])])
    # Short generic stems ("Which statement is true?") need their options.
    long_stem = digest(stem) if len(stem) >= (35 if row['language'] == 'zh' else 80) else None
    return full, long_stem


def strip_option_labels(options, required=False):
    result = []
    for i, text in enumerate(options):
        match = re.match(r'^\s*' + chr(65+i) + r'[.)、]\s*', text)
        if required and not match:
            raise ValueError('Missing/misordered source option label')
        result.append(text[match.end():] if match else text)
    return result


def invalid_reason(row):
    options, answer = row['options'], row['answer']
    if not isinstance(row['question'], str) or not row['question'].strip():
        return 'empty question'
    if not 2 <= len(options) <= 10 or any(not isinstance(o, str) or not o.strip() for o in options):
        return 'empty option or unsupported option count'
    if not isinstance(answer, str) or len(answer) != 1 or answer not in 'ABCDEFGHIJ'[:len(options)]:
        return 'missing label or not single choice'
    if len({norm(o) for o in options}) != len(options):
        return 'duplicate normalized options'
    text = row['question'] + '\n' + '\n'.join(options)
    if MISSING_IMAGE.search(text) or EXTERNAL_IMAGE.search(text):
        return 'question references an unavailable figure'
    # Conservative CPU prefilter; paired tokenizer checks still prohibit truncation.
    if len(prompt_text(row).encode('utf-8')) > 14000:
        return 'exceeds 14000-byte prompt prefilter'
    return None


class Collection:
    def __init__(self, legacy):
        self.rows = []
        self.excluded = []
        self.files = {}
        self.origins = {}
        self.legacy = {r['id']: r for r in read_jsonl(legacy/'selection.jsonl')}
        self.raw_counts = Counter()

    def file(self, path):
        key = str(path.absolute())
        if key not in self.files:
            self.files[key] = dict(sha256=sha(path), bytes=path.stat().st_size)
        return key

    def add(self, source, split, subject, source_id, question, options, answer, language,
            domain, path, index, raw, group=None, transformations=(), option_order=None):
        identifier = (f'{source}/{subject}/{source_id}' if source in ('cmmlu','mmlu','gpqa_diamond')
                      else f'{source}/{split}/{subject}/{source_id}')
        row = dict(id=identifier, source=source, split=split, subject=subject, source_id=str(source_id),
                   question=question, options=options, answer=answer, language=language,
                   domain=domain, group=group or source)
        if option_order is not None:
            row['source_option_order'] = option_order
        if identifier in self.legacy:
            previous = self.legacy[identifier]
            for field in ('question','options','answer','source','split','subject','source_id'):
                if previous[field] != row[field]:
                    raise ValueError(f'Original item changed: {identifier} / {field}')
            row = previous.copy()
        if identifier in self.origins:
            raise ValueError(f'Duplicate source identity: {identifier}')
        self.raw_counts[source] += 1
        self.origins[identifier] = dict(id=identifier, source_file=self.file(path), row_index=index,
            raw_record_sha256=digest(raw), transformations=list(transformations))
        reason = invalid_reason(row)
        if reason:
            self.excluded.append(dict(id=identifier, reason=reason))
        else:
            self.rows.append(row)

    def deduplicate(self):
        order = {identifier:i for i,identifier in enumerate(self.legacy)}
        # Retain original control items first, then prefer public test/validation to train.
        ranks = {'test':0, 'validation':1, 'val':1, 'dev':1, 'train':2}
        rows = sorted(self.rows, key=lambda r:(0 if r['id'] in order else 1,
            order.get(r['id'],0), ranks.get(r['split'],3), r['source'], r['id']))
        full_seen, stem_seen, kept = {}, {}, []
        for row in rows:
            full, stem = fingerprints(row)
            other = full_seen.get(full) or (stem_seen.get(stem) if stem else None)
            if other:
                reason = 'duplicate normalized question/options' if full in full_seen else 'same long question stem'
                self.excluded.append(dict(id=row['id'],reason=reason,retained_id=other['id'],
                    conflicting_answer_text=(norm(row['options'][ord(row['answer'])-65]) !=
                                             norm(other['options'][ord(other['answer'])-65]))))
                continue
            full_seen[full] = row
            if stem:
                stem_seen[stem] = row
            kept.append(row)
        self.rows = kept


def collect(source_root, legacy, gpqa_data):
    import pyarrow.parquet as pq
    result = Collection(legacy)
    for path in sorted((BASE/'qwen35_eight/cmmlu/raw/test').glob('*.csv')):
        subject = path.stem
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for i,row in enumerate(csv.DictReader(stream)):
                math = subject in CMATH
                group = 'cmmlu_math' if math else ('cmmlu_chinese' if subject in CHINESE else 'cmmlu')
                result.add('cmmlu','test',subject,row.get('',str(i)),row['Question'],
                    [row[l] for l in 'ABCD'],row['Answer'].strip(),'zh',
                    'mathematics' if math else 'chinese',path,i,row,group)
    path = BASE/'qwen35_ten/mmlu/all/test-00000-of-00001.parquet'
    indices = Counter()
    for i,row in enumerate(pq.read_table(path).to_pylist()):
        subject = row['subject']; index = indices[subject]; indices[subject] += 1
        math = subject in MMATH
        group = 'mmlu_math' if math else ('mmlu_knowledge' if subject in KNOWLEDGE else 'mmlu')
        result.add('mmlu','test',subject,index,row['question'],row['choices'],chr(65+row['answer']),
            'en','mathematics' if math else 'knowledge',path,i,row,group)
    path = gpqa_data
    for i,row in enumerate(read_jsonl(path)):
        options = [row['Correct Answer']] + [row[f'Incorrect Answer {j}'] for j in (1,2,3)]
        order = sorted(range(4),key=lambda j:digest(['gpqa-option-order',42,row['Record ID'],j]))
        result.add('gpqa_diamond','test',row['Subdomain'],row['Record ID'],row['Question'],
            [options[j] for j in order],chr(65+order.index(0)),'en','knowledge',path,i,row,
            option_order=order,transformations=['original frozen deterministic option order'])
    path = source_root/'mmlu_pro/data/test-00000-of-00001.parquet'
    for i,row in enumerate(pq.read_table(path).to_pylist()):
        if row['answer'] != chr(65+row['answer_index']):
            raise ValueError('MMLU-Pro answer fields disagree')
        result.add('mmlu_pro','test',row['category'],row['question_id'],row['question'],row['options'],
            row['answer'],'en','mathematics' if row['category']=='math' else 'knowledge',path,i,row)
    path = source_root/'supergpqa/SuperGPQA-all.jsonl'
    for i,row in enumerate(read_jsonl(path)):
        label = row['answer_letter']
        if len(label)!=1 or row['options'][ord(label)-65] != row['answer']:
            raise ValueError('SuperGPQA answer fields disagree')
        result.add('supergpqa','test',row['subfield'],row['uuid'],row['question'],row['options'],label,
            'en','mathematics' if row['field']=='Mathematics' else 'knowledge',path,i,row)
    for path in sorted((source_root/'ceval').glob('*/val-*.parquet')):
        for i,row in enumerate(pq.read_table(path).to_pylist()):
            subject = path.parent.name
            math = any(s in subject for s in ('mathematics','probability','logic'))
            result.add('ceval','validation',subject,row['id'],row['question'],
                [row[c] for c in 'ABCD'],row['answer'],'zh','mathematics' if math else 'chinese',path,i,row)
    answers_path = source_root/'cmb_test_answers/data/CMB-test-choice-answer.json'
    result.file(answers_path)
    answers = {r['id']:r for r in json.loads(answers_path.read_text())}
    for split,filename in [('test','test-choice-question'),('val','val'),('train','train')]:
        path = source_root/f'cmb/CMB-Exam/CMB-{split}/CMB-{filename}-merge.json'
        for i,raw in enumerate(json.loads(path.read_text())):
            row = raw.copy()
            if split=='test':
                answer_row=answers[row['id']]
                if any(row[k]!=answer_row[k] for k in ('exam_type','exam_class','exam_subject','question_type')):
                    result.raw_counts['cmb']+=1
                    result.excluded.append(dict(id=f'cmb/test/{row["id"]}',
                        reason='CMB question/answer metadata mismatch; no label inferred'))
                    continue
                row['answer']=answer_row['answer']
            options = row['option']
            keys = sorted(options)
            if keys != list('ABCDEFGHIJ'[:len(keys)]):
                result.excluded.append(dict(id=f'cmb/{split}/{i}',reason='noncontiguous source option labels'))
                continue
            answer = row.get('answer','') if row.get('question_type')=='单项选择题' else ''
            result.add('cmb',split,'/'.join(row[k] for k in ('exam_type','exam_class','exam_subject')),
                row.get('id',i),row['question'],[options[k] for k in keys],answer,'zh','chinese',path,i,raw,
                transformations=['test answer joined by id and exam metadata'] if split=='test' else [])
    for split in ('test','dev','train'):
        path = source_root/f'logiqa2_zh/logiqa/DATA/LOGIQA/{split}_zh.txt'
        for i,row in enumerate(read_jsonl(path)):
            result.add('logiqa2_zh',split,'logical_reasoning',f'{row["example_id"]}-row-{i}',
                row['text']+'\n\n'+row['question'],strip_option_labels(row['options']),
                chr(65+row['answer']),'zh','mathematics',path,i,row,
                transformations=['source context + blank line + question','strip existing option labels only'])
    for split in ('test','validation','train'):
        path = source_root/f'aqua_rat/raw/{split}-00000-of-00001.parquet'
        for i,row in enumerate(pq.read_table(path).to_pylist()):
            try:
                options=strip_option_labels(row['options'],required=True)
            except ValueError as exc:
                result.excluded.append(dict(id=f'aqua_rat/{split}/algebra/{i}',reason=str(exc)))
                continue
            result.add('aqua_rat',split,'algebra',i,row['question'],options,row['correct'],
                'en','mathematics',path,i,row,transformations=['strip existing option labels only'])
    result.deduplicate()
    return result


def select(rows, quotas, retained):
    chosen = []
    available = {r['id'] for r in rows}
    retained = [r for r in retained if r['id'] in available]
    tiers = {'test':0, 'val':1, 'validation':1, 'dev':1, 'train':2}
    for source,count in quotas.items():
        candidates=[r for r in rows if r['source']==source]
        if len(candidates)<count:
            raise ValueError(f'{source}: need {count}, only {len(candidates)} eligible')
        keep=[r['id'] for r in retained if r['source']==source]
        for tier in (0,1,2):
            keep_set=set(keep)
            eligible=[r for r in candidates if tiers[r['split']]<=tier or r['id'] in keep_set]
            selected=balanced_select(eligible,min(count,len(eligible)),42,keep)
            keep=[r['id'] for r in selected]
        chosen.extend(selected)
    previous = {r['id'] for r in retained}
    return retained + sorted([r for r in chosen if r['id'] not in previous],
                             key=lambda r:digest(['order',42,r['id']]))


def counts(rows):
    result = {field:dict(Counter(r[field] for r in rows))
              for field in ('source','split','domain','language')}
    result['source_split'] = dict(Counter(r['source']+'/'+r['split'] for r in rows))
    result['option_count'] = dict(Counter(len(r['options']) for r in rows))
    return result


def freeze(output, selected, collection, quotas, source_root, legacy, parent=None):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite frozen data: {output}')
    output.mkdir(parents=True,exist_ok=True)
    questions = [{k:v for k,v in r.items() if k not in ('answer','source_option_order')} for r in selected]
    write_jsonl(output/'questions.jsonl',questions)
    write_jsonl(output/'answers.jsonl',[dict(id=r['id'],answer=r['answer']) for r in selected])
    write_jsonl(output/'selection.jsonl',selected)
    write_jsonl(output/'provenance.jsonl',[collection.origins[r['id']] for r in selected])
    write_jsonl(output/'excluded.jsonl',collection.excluded)
    retained=[r for r in selected if r['id'] in collection.legacy]
    atomic_json(output/'manifest.json',dict(name=output.name,count=len(selected),seed=42,batch_size=4,
        thinking=False,max_output_tokens=16,quotas=quotas,counts=counts(selected),
        source_files=collection.files,upstream=json.loads((source_root/'sources.json').read_text()),
        file_sha256={p.name:sha(p) for p in output.glob('*.jsonl')},builder_sha256=sha(Path(__file__)),
        original_dataset=str(legacy),original_manifest_sha256=sha(legacy/'manifest.json'),
        retained_prefix_count=len(retained),retained_original_ids=[r['id'] for r in retained],
        original_not_retained=[r for r in collection.excluded if r['id'] in collection.legacy],
        collection_parent=str(parent) if parent else None,
        collection_parent_manifest_sha256=sha(parent/'manifest.json') if parent else None,
        sampling='fixed source quotas; prefer test then validation then train; subject balanced; seed 42; independent of labels and predictions',
        deduplication='NFC/whitespace normalized question+unordered options; case and superscripts preserved; same long stems; original IDs preferred',
        protocol='unchanged zero-shot non-thinking prompt; strict standalone A-J within actual option range',
        aggregate='correct / count; one question one point; no version averaging',
        scope='Paired quantization regression corpus; includes explicitly marked public train splits; not official leaderboard scores',
        calibration_use='forbidden; do not use any collected evaluation items for static-scale calibration'))


def main(args):
    source_manifest=json.loads((args.sources/'sources.json').read_text())
    if not source_manifest['complete']:
        raise ValueError('Downloads incomplete')
    collection=collect(args.sources,args.legacy,args.gpqa_data)
    inventory=dict(raw=dict(collection.raw_counts),eligible=counts(collection.rows),
        excluded=len(collection.excluded),exclusion_reasons=dict(Counter(r['reason'] for r in collection.excluded)),
        requested_pool_quotas=POOL_QUOTAS,requested_evaluation_quotas=EVAL_QUOTAS,
        original_items_removed=[r for r in collection.excluded if r['id'] in collection.legacy])
    atomic_json(args.sources/'inventory.json',inventory)
    print(json.dumps(inventory,ensure_ascii=False,indent=2),flush=True)
    if args.inventory_only:
        return
    available={r['id']:r for r in collection.rows}
    retained=[available[i] for i in collection.legacy if i in available]
    pool=select(collection.rows,POOL_QUOTAS,retained)
    evaluated=select(pool,EVAL_QUOTAS,retained)
    freeze(args.collection,pool,collection,POOL_QUOTAS,args.sources,args.legacy)
    freeze(args.evaluation,evaluated,collection,EVAL_QUOTAS,args.sources,args.legacy,args.collection)
    print(json.dumps(dict(collection=str(args.collection),pool_count=len(pool),
        evaluation=str(args.evaluation),evaluation_count=len(evaluated),counts=counts(evaluated)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,default=BASE/'knowledge-reasoning-sources')
    parser.add_argument('--legacy',type=Path,default=BASE/'knowledge-reasoning')
    parser.add_argument('--collection',type=Path,default=BASE/'knowledge-reasoning-100k')
    parser.add_argument('--evaluation',type=Path,default=BASE/'knowledge-reasoning-50k')
    parser.add_argument('--inventory-only',action='store_true')
    parser.add_argument('--gpqa-data',type=Path,required=True,help='GPQA Diamond source JSONL')
    main(parser.parse_args())
