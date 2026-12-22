"""Pinned, extensible multiple-choice data and standard-library-only scoring."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_jsonl(path):
    # Unicode U+0085/U+2028 may occur inside a JSON string: splitlines() would
    # incorrectly treat those characters as JSONL record boundaries.
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows))


def question_fingerprint(row):
    normalize = lambda s: ' '.join(unicodedata.normalize('NFKC', s).split())
    return digest([normalize(row['question']), sorted(normalize(s) for s in row['options'])])


def balanced_select(rows, count, seed, retained=()):
    """Select by source/subject, independently of labels or model predictions.

    Expansions keep the complete previous prefix, including its batch boundaries.
    """
    by_id = {r['id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate source identity')
    retained = list(retained)
    if len(set(retained)) != len(retained) or any(i not in by_id for i in retained):
        raise ValueError('Invalid retained selection')
    if count < len(retained) or count > len(rows):
        raise ValueError(f'Cannot select {count} from {len(rows)} eligible records')
    selected = set(retained)
    bins = defaultdict(list)
    used = Counter((by_id[i]['source'], by_id[i]['subject']) for i in retained)
    for row in rows:
        if row['id'] not in selected:
            bins[row['source'], row['subject']].append(row)
    for bucket in bins.values():
        bucket.sort(key=lambda r: digest([seed, r['id']]))
    indices = Counter()
    result = [by_id[i] for i in retained]
    while len(result) < count:
        available = [key for key in bins if indices[key] < len(bins[key])]
        key = min(available, key=lambda k: (used[k], k))
        result.append(bins[key][indices[key]])
        indices[key] += 1
        used[key] += 1
    return result


def prompt_text(row):
    if row['language'] == 'zh':
        prefix = '请回答下面的单项选择题。只输出一个选项字母，不要输出分析或解释。'
        suffix = '答案：'
    else:
        prefix = ('Answer the following multiple-choice question. '
                  'Output only one option letter, without analysis or explanation.')
        suffix = 'Answer:'
    options = '\n'.join(f'{chr(65+i)}. {s}' for i, s in enumerate(row['options']))
    return f'{prefix}\n\n{row["question"]}\n{options}\n\n{suffix}'


def parse_answer(text, n_options=4):
    """Accept a standalone label, never a letter found inside arbitrary prose."""
    text = unicodedata.normalize('NFKC', text).strip()
    pattern = r'(?:(?:答案(?:是|为)?|answer(?:\s+is)?)\s*[:：]?\s*)?[\(\[]?([A-Z])[\)\]]?[.。!！]?'
    match = re.fullmatch(pattern, text, re.IGNORECASE)
    if not match:
        return None
    label = match.group(1).upper()
    return label if 0 <= ord(label)-65 < n_options else None


def score_predictions(questions, answers, predictions, require_complete=True):
    q = {r['id']: r for r in questions}
    a = {r['id']: r for r in answers}
    p = {r['id']: r for r in predictions}
    if len(q) != len(questions) or len(a) != len(answers) or len(p) != len(predictions):
        raise ValueError('Duplicate IDs in questions, answers or predictions')
    if q.keys() != a.keys() or not p.keys() <= q.keys():
        raise ValueError('Dataset/answer/prediction coverage mismatch')
    if require_complete and q.keys() != p.keys():
        raise ValueError('Incomplete prediction coverage')
    groups = defaultdict(lambda: {'questions': 0, 'correct': 0, 'invalid': 0})
    scored = []
    for row in questions:
        if row['id'] not in p:
            continue
        prediction = p[row['id']]
        if prediction['question_sha256'] != digest(row):
            raise ValueError('Prediction belongs to another question/protocol')
        markers = ('<think>', '</think>', '<|channel|>analysis', '<|channel>thought')
        violation = bool(prediction.get('protocol_violation')) or any(
            marker in prediction.get('raw_text', prediction['text']) for marker in markers)
        label = None if violation else parse_answer(prediction['text'], len(row['options']))
        correct = label == a[row['id']]['answer']
        scored.append({'id': row['id'], 'predicted': label, 'expected': a[row['id']]['answer'],
                       'correct': correct, 'valid': label is not None})
        if violation:
            scored[-1]['invalid_reason'] = 'thinking_output'
        keys = ['overall', 'domain/' + row['domain'], 'source/' + row['source']]
        keys += [field + '/' + row[field] for field in ('language','split') if field in row]
        for key in keys:
            groups[key]['questions'] += 1
            groups[key]['correct'] += int(correct)
            groups[key]['invalid'] += int(label is None)
    for result in groups.values():
        result['accuracy'] = result['correct'] / result['questions']
    return {'complete': len(p) == len(q), 'expected': len(q), 'scored': len(p),
            'metrics': dict(groups), 'items': scored}
