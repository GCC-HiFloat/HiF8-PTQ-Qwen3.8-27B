"""Read physical NPU occupancy; zero AICore utilization alone is not an idle chip."""
import re
import subprocess
import time
from pathlib import Path


def parse_npu_info(text):
    board = None
    chips = {}
    mapping = {}
    for line in text.splitlines():
        header = re.match(r'\|\s*(\d+)\s+Ascend\w*\s*\|', line)
        if header:
            board = int(header[1])
            continue
        chip = re.match(r'\|\s*(\d+)\s+(\d+)\s*\|\s*[\da-fA-F]+:[\da-fA-F]+:[\da-fA-F]+\.[\da-fA-F]+\s*\|', line)
        if chip and board is not None:
            memories = re.findall(r'(\d+)\s*/\s*(\d+)', line)
            if not memories:
                raise ValueError('NPU memory fields missing')
            used, total = map(int, memories[-1])
            physical = int(chip[2])
            chips[physical] = dict(device=physical, board=board, chip=int(chip[1]),
                                   used_mib=used, total_mib=total, free_mib=total-used, processes=[])
            mapping[board, int(chip[1])] = physical
    for line in text.splitlines():
        proc = re.match(r'\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]+)\|\s*(\d+)\s*\|\s*(\d+)\s*\|', line)
        if proc:
            key = int(proc[1]), int(proc[2])
            if key not in mapping:
                raise ValueError('NPU process has no physical chip mapping')
            chips[mapping[key]]['processes'].append(dict(pid=int(proc[6]), host_pid=int(proc[3]),
                                                        name=proc[4].strip(), memory_mib=int(proc[5])))
    if not chips or any(chip['total_mib'] <= 0 for chip in chips.values()):
        raise ValueError('Could not read NPU topology and memory')
    # Reject an unfamiliar process-table format rather than assuming it is empty.
    process_rows = [line for line in text.splitlines()
                    if re.match(r'\|\s*\d+\s+\d+\s*\|\s*\d+\s*\|', line)]
    if len(process_rows) != sum(len(chip['processes']) for chip in chips.values()):
        raise ValueError('Unrecognized NPU process table')
    return {'chips': chips, 'busy_devices': sorted(d for d,c in chips.items() if c['processes']),
            'idle_devices': sorted(d for d,c in chips.items() if not c['processes'])}


def resource_snapshot():
    result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=20, check=True)
    snapshot = parse_npu_info(result.stdout)
    snapshot.update(checked_unix=time.time(), raw=result.stdout)
    return snapshot


def belongs_to(pid, owners):
    """Identify only descendants of still-identical managed worker processes."""
    identities={o['pid']:o['start_ticks'] for o in owners if o}
    visited=set()
    while pid>1 and pid not in visited:
        visited.add(pid)
        try:
            fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError,ProcessLookupError):
            return False
        if pid in identities:
            return fields[0]!='Z' and int(fields[19])==identities[pid]
        pid=int(fields[1])
    return False


def can_place_job(job, reservations, snapshot, owns_process=belongs_to):
    """Explicit two-instance sharing, with ownership and peak-memory guards.

    Default jobs remain exclusive. Reservations include workers still loading,
    so two simultaneous launches cannot both assume the same free memory.
    """
    policy=job.get('device_sharing')
    if not policy:
        occupied=set(snapshot.get('busy_devices',[
            int(d) for d,c in snapshot.get('chips',{}).items() if c['processes']]))
        occupied.update(d for r in reservations for d in r['job'].get('devices',[]))
        return not occupied.intersection(job.get('devices',[]))
    if policy and (not policy.get('group') or policy.get('max_instances_per_device')!=2
                   or policy.get('reservation_mib',0)<=0 or policy.get('headroom_mib',0)<0):
        raise ValueError('Invalid explicit two-instance NPU sharing policy')
    for device in job.get('devices',[]):
        chip=snapshot.get('chips',{}).get(device,snapshot.get('chips',{}).get(str(device)))
        if chip is None:return False
        existing=[r for r in reservations if device in r['job'].get('devices',[])]
        if len(existing)>=policy['max_instances_per_device']:return False
        if any(r['job'].get('device_sharing',{}).get('group')!=policy['group'] for r in existing):
            return False
        owners=[owner for r in existing for owner in r.get('owners',[]) if owner]
        if any(not owns_process(p['pid'],owners) for p in chip['processes']):return False
        reserved=sum(r['job']['device_sharing']['reservation_mib'] for r in existing)
        process_memory=sum(p['memory_mib'] for p in chip['processes'])
        background=max(0,chip['used_mib']-process_memory)
        projected=max(chip['used_mib'],background+reserved)+policy['reservation_mib']
        if projected>chip['total_mib']-policy['headroom_mib']:return False
    return True
