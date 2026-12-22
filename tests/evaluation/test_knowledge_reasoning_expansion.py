"""Data-integrity and protocol gates for the expanded paired evaluation."""
import sys

import pytest

from expand_knowledge_reasoning import (Collection, fingerprints, invalid_reason,
                                       select, strip_option_labels)
from knowledge_reasoning_data import digest, parse_answer, prompt_text, score_predictions, write_jsonl
import formal_eval_protocol as protocol


def example(identifier='x', **changes):
    return dict(id=identifier,source='s',split='test',subject='science',source_id=identifier,
                question='Which quantity is conserved?',options=['Energy','Temperature','Speed','Volume'],
                answer='A',language='en',domain='knowledge',group='s',**changes)


def test_ten_options_use_the_same_strict_scoring_without_answer_leakage():
    row=example();row['options']=[f'choice {i}' for i in range(10)];row['answer']='J'
    assert invalid_reason(row) is None
    assert parse_answer('Answer: J',10)=='J'
    assert parse_answer('J',9) is None
    assert parse_answer('J. explanation',10) is None
    assert prompt_text(row)==prompt_text({k:v for k,v in row.items() if k!='answer'})
    question={k:v for k,v in row.items() if k!='answer'}
    score=score_predictions([question],[{'id':'x','answer':'J'}],
                           [{'id':'x','question_sha256':digest(question),'text':'J'}])
    assert score['metrics']['overall']['correct']==1
    assert score['metrics']['split/test']['questions']==1


@pytest.mark.parametrize('change,reason',[
    ({'answer':'AB'},'missing label'),
    ({'options':['X',' X ','Y','Z']},'duplicate normalized'),
    ({'question':'Find the area in the following diagram.'},'unavailable figure'),
    ({'options':['X','Y','Z','<img src="diagram.png">']},'unavailable figure'),
    ({'question':'x'*15000},'14000-byte'),
])
def test_reject_unscorable_items(change,reason):
    row=example();row.update(change)
    assert reason in invalid_reason(row)


def test_option_labels_removed_without_reordering_or_rewriting_content():
    assert strip_option_labels(['A) 12.5','B) x-y','C)None'],required=True)==['12.5','x-y','None']
    assert strip_option_labels(['A. 甲','乙','C. 丙'])==['甲','乙','丙']
    with pytest.raises(ValueError):strip_option_labels(['B) changed','A) reordered'],required=True)


def test_scientific_case_and_superscripts_are_not_collapsed():
    row=example();row['options']=['x','X','x²','x2']
    assert invalid_reason(row) is None


def test_dedup_handles_choice_reordering_and_preserves_different_generic_questions(tmp_path):
    rows=[example('first'),example('reordered'),example('generic-other')]
    rows[1]['question']=' Which  quantity is conserved? '
    rows[1]['options']=['Temperature','Energy','Volume','Speed'];rows[1]['answer']='B'
    rows[2]['options']=['Mass','Color','Shape','Size']
    write_jsonl(tmp_path/'selection.jsonl',[rows[0]])
    collection=Collection(tmp_path);collection.rows=rows
    collection.deduplicate()
    assert [r['id'] for r in collection.rows]==['first','generic-other']
    assert collection.excluded[0]['retained_id']=='first'
    assert not collection.excluded[0]['conflicting_answer_text']
    assert fingerprints(rows[0])[0]==fingerprints(rows[1])[0]


def test_nested_sampling_is_exact_and_label_independent():
    rows=[example(str(i)) for i in range(100)]
    for i,row in enumerate(rows):row['subject']=str(i%4)
    retained=rows[:4]
    large=select(rows,{'s':80},retained)
    small=select(large,{'s':40},retained)
    changed=[dict(r,answer='D') for r in reversed(rows)]
    assert [r['id'] for r in large]==[r['id'] for r in select(changed,{'s':80},retained)]
    assert len(small)==40 and small[:4]==retained
    assert {r['id'] for r in small}<={r['id'] for r in large}


def test_batch_tokenization_rejects_mismatched_or_overlength_inputs(monkeypatch):
    import types
    class Tokenizer:
        mismatch=False
        def __init__(self,path):self.path=path
        def apply_chat_template(self,messages,**_kwargs):return messages[0]['content']
        def encode(self,text,**_kwargs):return [ord(c) for c in text]+([999] if self.mismatch and str(self.path).endswith('/hi') else [])
        def __call__(self,texts,**kwargs):return {'input_ids':[self.encode(t) for t in texts]}
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda path,**_kw:Tokenizer(path))))
    config={'models':{'bf16':'bf','hif8':'hi'},'family':'spark','max_model_len':16384}
    q=example()
    records,_=protocol.paired_inputs(config,[q],'2026-10-01')
    assert records[0]['prompt_token_ids']==Tokenizer('bf').encode(prompt_text(q))
    Tokenizer.mismatch=True
    with pytest.raises(ValueError,match='Paired input mismatch'):
        protocol.paired_inputs(config,[q],'2026-10-01')
    Tokenizer.mismatch=False;config['max_model_len']=16
    with pytest.raises(ValueError,match='truncation is forbidden'):
        protocol.paired_inputs(config,[q],'2026-10-01')
