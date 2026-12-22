#!/usr/bin/env python3
"""Download pinned public data files; never execute upstream dataset scripts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import zipfile

from knowledge_reasoning_data import atomic_json

SOURCES = {
    'mmlu_pro': ('TIGER-Lab/MMLU-Pro', 'b189ec765aa7ed75c8acfea42df31fdae71f97be',
                 ['README.md', 'data/test-00000-of-00001.parquet']),
    'supergpqa': ('m-a-p/SuperGPQA', '4430d4458112c7d4497fdcf94d7cc223313d6acf',
                  ['README.md', 'SuperGPQA-all.jsonl']),
    'aqua_rat': ('deepmind/aqua_rat', '33301c6a050c96af81f63cad5562cb5363e88971',
                 ['README.md'] + [f'raw/{s}-00000-of-00001.parquet'
                                 for s in ('train', 'validation', 'test')]),
    'cmb': ('FreedomIntelligence/CMB', '935fbc09edf1303d89872b21265ff597f426ac0d',
            ['README.md', 'CMB-Exam/CMB-test/CMB-test-choice-question-merge.json',
             'CMB-Exam/CMB-val/CMB-val-merge.json', 'CMB-Exam/CMB-train/CMB-train-merge.json']),
    'ceval': ('ceval/ceval-exam', '617524a00b307ff6f9933702f724131fe12ca7ce', None),
}
LOGIQA_REVISION = '955e1d3df6c59d9bfb44d9913da1e1a27ec14e18'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(path, url):
    """Verified cache reuse, atomic promotion, bounded retries."""
    metadata = path.with_name(path.name + '.download.json')
    if path.exists() and metadata.exists():
        info = json.loads(metadata.read_text())
        if info['url'] == url and info['sha256'] == sha256(path):
            return info
        raise ValueError(f'Existing download changed: {path}')
    if path.exists():
        raise FileExistsError(f'Unverified existing file: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            temporary.replace(path)
            info = dict(url=url, path=str(path), sha256=sha256(path),
                        bytes=path.stat().st_size, downloaded_unix=time.time())
            atomic_json(metadata, info)
            return info
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    sources, tasks = {}, []
    for name, (repo, revision, filenames) in SOURCES.items():
        api = f'https://huggingface.co/api/datasets/{repo}/revision/{revision}'
        info_path = output / name / 'upstream.json'
        download(info_path, api)
        info = json.loads(info_path.read_text())
        if info['sha'] != revision:
            raise ValueError(f'Revision mismatch: {repo}')
        if filenames is None:
            filenames = ['README.md'] + sorted(s['rfilename'] for s in info['siblings']
                                              if '/val-' in s['rfilename'])
        sources[name] = dict(repository=repo, revision=revision,
                             license=info.get('cardData', {}).get('license'), files=filenames)
        for filename in filenames:
            url = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}'
            tasks.append((output / name / filename, url))
    files = ['README.md', 'logiqa/DATA/LOGIQA/datasource.txt'] + [
        f'logiqa/DATA/LOGIQA/{split}_zh.txt' for split in ('train', 'dev', 'test')]
    sources['logiqa2_zh'] = dict(repository='https://github.com/csitfun/LogiQA2.0',
                                revision=LOGIQA_REVISION, files=files,
                                license='cc-by-nc-sa-4.0')
    for filename in files:
        tasks.append((output / 'logiqa2_zh' / filename,
                      f'https://raw.githubusercontent.com/csitfun/LogiQA2.0/{LOGIQA_REVISION}/{filename}'))
    cmb_revision = '6c8ece46097dae736c6805dd3b831e1a38c08971'
    cmb_files = ['LICENSE', 'data/CMB-test-choice-answer.json', 'data/CMB.zip']
    sources['cmb_test_answers'] = dict(repository='https://github.com/FreedomIntelligence/CMB',
        revision=cmb_revision, files=cmb_files, license='apache-2.0')
    for filename in cmb_files:
        tasks.append((output / 'cmb_test_answers' / filename,
            f'https://raw.githubusercontent.com/FreedomIntelligence/CMB/{cmb_revision}/{filename}'))
    results = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        for result in executor.map(lambda args: download(*args), tasks):
            results.append(result)
            print('downloaded', result['path'], result['bytes'], flush=True)
    archive = output / 'cmb_test_answers/data/CMB.zip'
    member = 'CMB/CMB-Exam/CMB-test/CMB-test-choice-question-merge.json'
    with zipfile.ZipFile(archive) as zipped:
        original = zipped.read(member)
    mirror = output / 'cmb/CMB-Exam/CMB-test/CMB-test-choice-question-merge.json'
    if json.loads(original) != json.loads(mirror.read_text()):
        raise ValueError('CMB mirror does not match the pinned official archive')
    atomic_json(output / 'cmb-official-validation.json', dict(archive_sha256=sha256(archive),
        member=member, member_sha256=hashlib.sha256(original).hexdigest(), questions=len(json.loads(original)),
        full_semantic_equality_with_downloaded_test=True))
    atomic_json(output / 'sources.json', dict(sources=sources, downloads=results,
                                             complete=True, created_unix=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('eval_data/knowledge-reasoning-sources'))
    main(parser.parse_args().output.resolve())
