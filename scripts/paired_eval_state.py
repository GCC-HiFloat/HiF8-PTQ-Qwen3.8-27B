"""Durable local process identities, admission snapshots and whole-batch journals."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def read(path, default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {} if default is None else default


def atomic(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def lock(path, blocking=False):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+')
    try:fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
    except BaseException:handle.close();raise
    return handle


def identity(pid=None):
    pid = os.getpid() if pid is None else int(pid)
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':return None
        return {'pid': pid, 'start_ticks': int(stat[19]), 'pgid': int(stat[2]),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (FileNotFoundError, ProcessLookupError):return None


def alive(record):
    return bool(record and identity(record['pid']) == record)


def group_alive(record):
    if not record:return False
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != record['boot_id']:return False
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        item = identity(int(path.name))
        if item and item['pgid'] == record['pgid'] and item['start_ticks'] >= record['start_ticks']:return True
    return False


def group_members(record):
    if not record or Path('/proc/sys/kernel/random/boot_id').read_text().strip() != record['boot_id']:
        return []
    leader = identity(record['pgid'])
    if leader and leader != record:raise ValueError('Original private process-group ID was reused')
    result = []
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            item = identity(int(path.name))
            if item and item['pgid'] == record['pgid'] and item['start_ticks'] >= record['start_ticks']:
                result.append(item)
    return result


def npu_snapshot(output):
    pattern = r'^\|\s*\d+\s+(\d+)\s*\|\s*[0-9A-Fa-f:.]+\s*\|\s*\d+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)'
    memory = {int(d): {'used_mib': int(u), 'total_mib': int(t), 'free_mib': int(t)-int(u)}
              for d,u,t in re.findall(pattern, output, re.M)}
    processes = {}
    pattern = r'^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*[^|]+\|\s*(\d+)\s*\|'
    for card, chip, pid, used in re.findall(pattern, output, re.M):
        processes.setdefault(int(card)*2+int(chip), []).append({'pid': int(pid), 'used_mib': int(used)})
    return memory, processes


def available_for_launch(memory, processes, active):
    """Reserve launch-time headroom even before an engine allocates any HBM."""
    available = {d: v['free_mib'] for d,v in memory.items()}
    for job in active:
        pgid = (job.get('process') or {}).get('pgid')
        for device in job['devices']:
            used = sum(p['used_mib'] for p in processes.get(device, [])
                       if pgid and (identity(p['pid']) or {}).get('pgid') == pgid)
            available[device] = available.get(device, 0)-max(0, job['budget_mib']-used)
    return available


class BatchJournal:
    """Reuse only whole original BS4 calls covered by a successful worker audit.

    Uncommitted files survive crashes for diagnosis but are never replayed.
    Replayed calls retain all original partners; no partial-response regrouping.
    """

    def __init__(self, directory, contract):
        self.root = Path(directory);self.root.mkdir(parents=True, exist_ok=True)
        self.contract = digest(contract)
        self.state = read(self.root/'committed.json')
        if self.state and self.state['contract'] != self.contract:raise ValueError('Changed batch-cache contract')
        if not self.state:self.state = {'contract': self.contract, 'batches': []}
        self.pending = [];self.attempt = uuid.uuid4().hex

    def cached(self, index, key):
        if index >= len(self.state['batches']):return None
        entry = self.state['batches'][index]
        if entry['key'] != digest(key):raise ValueError('Changed original BS4 order or partners')
        value = read(self.root/entry['path'])
        if value.get('index') != index or value.get('key') != entry['key']:
            raise ValueError('Corrupted batch identity')
        return value['result']

    def stage(self, index, key, result):
        if index != len(self.state['batches'])+len(self.pending):raise ValueError('Nonsequential batch commit')
        name = f'attempts/{self.attempt}/{index:06d}.json'
        value = {'index': index, 'key': digest(key), 'result': result}
        atomic(self.root/name, value)
        self.pending.append({'path': name, 'key': value['key'], 'sha256': digest(value)})

    def commit(self, audit):
        if not audit:raise ValueError('Missing successful runtime audit')
        self.state = {**self.state, 'batches': self.state['batches']+self.pending,
                      'audit_sha256': digest(audit), 'updated_unix': time.time()}
        atomic(self.root/'committed.json', self.state)
        self.pending = []
