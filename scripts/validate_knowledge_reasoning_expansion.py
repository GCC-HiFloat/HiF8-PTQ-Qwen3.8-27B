#!/usr/bin/env python3
"""Independently reconstruct every selected question/label from pinned raw rows."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from knowledge_reasoning_data import atomic_json, digest, read_jsonl
from expand_knowledge_reasoning import fingerprints


def read_raw(path):
    if path.suffix=='.parquet':
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.suffix=='.csv':
        with path.open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))
    if path.suffix=='.json':
        return json.loads(path.read_text())
    return read_jsonl(path)


def reconstruct(source,raw,selected,cmb_answers):
    if source in ('cmmlu','ceval'):
        return raw.get('Question',raw.get('question')), [raw[k] for k in 'ABCD'], raw.get('Answer',raw.get('answer')).strip()
    if source=='mmlu':
        return raw['question'],raw['choices'],chr(65+raw['answer'])
    if source=='mmlu_pro':
        assert raw['answer']==chr(65+raw['answer_index'])
        return raw['question'],raw['options'],raw['answer']
    if source=='supergpqa':
        assert raw['answer']==raw['options'][ord(raw['answer_letter'])-65]
        return raw['question'],raw['options'],raw['answer_letter']
    if source=='gpqa_diamond':
        options=[raw['Correct Answer']]+[raw[f'Incorrect Answer {i}'] for i in (1,2,3)]
        order=sorted(range(4),key=lambda i:digest(['gpqa-option-order',42,raw['Record ID'],i]))
        assert order==selected['source_option_order']
        return raw['Question'],[options[i] for i in order],chr(65+order.index(0))
    if source=='cmb':
        assert raw['question_type']=='单项选择题'
        answer=raw.get('answer')
        if selected['split']=='test':
            key=cmb_answers[raw['id']]
            assert all(raw[k]==key[k] for k in ('exam_type','exam_class','exam_subject','question_type'))
            answer=key['answer']
        return raw['question'],[raw['option'][k] for k in sorted(raw['option'])],answer
    if source in ('aqua_rat','logiqa2_zh'):
        options=[]
        for i,text in enumerate(raw['options']):
            options.append(re.sub(r'^\s*'+chr(65+i)+r'[.)、]\s*','',text,count=1))
        if source=='aqua_rat':
            return raw['question'],options,raw['correct']
        return raw['text']+'\n\n'+raw['question'],options,chr(65+raw['answer'])
    raise ValueError(source)


def validate(collection,evaluation,output):
    datasets={}
    raw_cache={}
    for directory,expected_count in ((collection,100000),(evaluation,50000)):
        manifest=json.loads((directory/'manifest.json').read_text())
        for filename,expected in manifest['file_sha256'].items():
            assert hashlib.sha256((directory/filename).read_bytes()).hexdigest()==expected,filename
        questions=read_jsonl(directory/'questions.jsonl')
        selection=read_jsonl(directory/'selection.jsonl')
        answers=read_jsonl(directory/'answers.jsonl')
        origins=read_jsonl(directory/'provenance.jsonl')
        assert len(questions)==len(selection)==len(answers)==len(origins)==manifest['count']==expected_count
        ids,full_seen,stems=set(),set(),set()
        answer_path=next(p for p in manifest['source_files'] if p.endswith('/CMB-test-choice-answer.json'))
        cmb_answers={r['id']:r for r in json.loads(Path(answer_path).read_text())}
        for question,selected,answer,origin in zip(questions,selection,answers,origins,strict=True):
            identifier=question['id']
            assert identifier not in ids
            ids.add(identifier)
            assert identifier==selected['id']==answer['id']==origin['id']
            assert question=={k:v for k,v in selected.items() if k not in ('answer','source_option_order')}
            assert not {'answer','rationale','explanation','cot_content'} & question.keys()
            full,stem=fingerprints(question)
            assert full not in full_seen and (stem is None or stem not in stems),identifier
            full_seen.add(full)
            if stem:stems.add(stem)
            path=origin['source_file']
            if path not in raw_cache:
                assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==manifest['source_files'][path]['sha256']
                raw_cache[path]=read_raw(Path(path))
            raw=raw_cache[path][origin['row_index']]
            assert digest(raw)==origin['raw_record_sha256']
            text,options,label=reconstruct(question['source'],raw,selected,cmb_answers)
            assert (text,options,label)==(question['question'],question['options'],answer['answer']),identifier
            assert answer['answer']==selected['answer']
            assert len(label)==1 and label in 'ABCDEFGHIJ'[:len(options)]
        previous={r['id']:r for r in read_jsonl(Path(manifest['original_dataset'])/'questions.jsonl')}
        n=manifest['retained_prefix_count']
        assert [q['id'] for q in questions[:n]]==manifest['retained_original_ids']
        assert all(q==previous[q['id']] for q in questions[:n])
        datasets[directory.name]=dict(count=len(questions),all_source_rows_reconstructed=True,
            no_gold_or_rationale_in_questions=True,unique_normalized_question_options=True,
            unique_long_stems=True,retained_original_questions=n,
            original_removed=manifest['original_not_retained'],counts=manifest['counts'],
            manifest_sha256=hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest())
        if directory==collection:
            pool={r['id']:r for r in questions}
        else:
            assert all(pool[q['id']]==q for q in questions)
    atomic_json(output,dict(passed=True,datasets=datasets,evaluation_is_exact_subset=True,
        source_rows_verified=150000,calibration_use=False))
    print(json.dumps({'passed':True,'report':str(output),'source_rows_verified':150000}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection',type=Path,default=Path('eval_data/knowledge-reasoning-100k'))
    parser.add_argument('--evaluation',type=Path,default=Path('eval_data/knowledge-reasoning-50k'))
    parser.add_argument('--output',type=Path,default=Path('evaluation/validation/expanded-data-integrity.json'))
    args=parser.parse_args()
    validate(args.collection,args.evaluation,args.output)
