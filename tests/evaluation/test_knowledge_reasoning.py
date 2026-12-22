
import pytest

from knowledge_reasoning_data import (balanced_select,digest,parse_answer,prompt_text,
    read_jsonl,score_predictions,write_jsonl)
from formal_eval_worker import validate_batch


@pytest.mark.parametrize('text,expected',[
    ('A','A'),('答案：Ｂ','B'),('Answer: (c)','C'),('D.','D'),
    ('A or B',None),('The word Apple contains A',None),('A\nB',None),
    ('I think B is correct',None),('<think>B</think>',None),('',None),('E',None)])
def test_standalone_option_only(text,expected):
    assert parse_answer(text)==expected


def test_unicode_jsonl_is_not_split_inside_question(tmp_path):
    rows=[{'question':'line\u2028separator\u0085inside'}, {'question':'第二题'}]
    write_jsonl(tmp_path/'q.jsonl',rows)
    assert read_jsonl(tmp_path/'q.jsonl')==rows


def test_balanced_selection_is_label_independent_and_extension_preserves_prefix():
    rows=[{'id':f'{s}/{i}','source':'x','subject':s,'answer':'A'}
          for s in ('a','b','c') for i in range(8)]
    small=balanced_select(rows,12,42)
    changed=[dict(r,answer='D') for r in reversed(rows)]
    assert [r['id'] for r in balanced_select(changed,12,42)]==[r['id'] for r in small]
    extended=balanced_select(rows,20,42,[r['id'] for r in small])
    assert extended[:12]==small
    assert len({r['id'] for r in extended})==20
    with pytest.raises(ValueError):balanced_select(rows,25,42)


def fixture_rows():
    q=[{'id':'x','question':'问题','options':['甲','乙','丙','丁'],
        'language':'zh','source':'source','domain':'mathematics'}]
    a=[{'id':'x','answer':'B'}]
    p=[{'id':'x','question_sha256':digest(q[0]),'text':'B'}]
    return q,a,p


def test_scoring_keeps_denominator_and_checks_identity():
    q,a,p=fixture_rows()
    assert score_predictions(q,a,p)['metrics']['overall']['correct']==1
    invalid=[dict(p[0],text='B or D')]
    result=score_predictions(q,a,invalid)
    assert result['metrics']['overall']=={'questions':1,'correct':0,'invalid':1,'accuracy':0.0}
    with pytest.raises(ValueError):score_predictions(q,a,p+p)
    with pytest.raises(ValueError):score_predictions(q,a,[dict(p[0],question_sha256='wrong')])
    with pytest.raises(ValueError):score_predictions(q,a,[])
    assert not score_predictions(q,a,[],require_complete=False)['complete']


def test_gold_and_explanation_do_not_enter_prompt():
    q,_,_=fixture_rows()
    prompt=prompt_text(q[0])
    assert prompt_text(dict(q[0],answer='SECRET',explanation='HIDDEN'))==prompt
    assert 'SECRET' not in prompt and 'HIDDEN' not in prompt


def test_resume_rejects_changed_batch_membership_or_contract():
    inputs=[{'id':str(i),'question_sha256':str(i),'prompt_sha256':str(i)} for i in range(8)]
    row={'gid':0,'contract':'frozen','seconds':1.0,'predictions':inputs[:4]}
    validate_batch(row,'frozen',0,inputs)
    with pytest.raises(ValueError):validate_batch(row,'another',0,inputs)
    with pytest.raises(ValueError):validate_batch(row,'frozen',1,inputs)
    with pytest.raises(ValueError):validate_batch(dict(row,predictions=inputs[4:]),'frozen',0,inputs)
