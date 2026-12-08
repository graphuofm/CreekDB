import re, sys
events = []  # (kind, payload)
pending = {}  # pid -> partial line of an unfinished call
for line in open(sys.argv[1], errors='replace'):
    m = re.match(r'(\d+)\s+(.*)', line.rstrip('\n'))
    if not m:
        continue
    pid, rest = m.group(1), m.group(2)
    if rest.endswith('<unfinished ...>'):
        pending[pid] = rest[:-len('<unfinished ...>')]
        continue
    r = re.match(r'<\.\.\. (\w+) resumed>(.*)', rest)
    if r:
        rest = pending.pop(pid, '') + r.group(2)
    if rest.startswith('fdatasync(') and rest.endswith('= 0'):
        events.append(('sync', None))
    elif rest.startswith(('write(', 'pwrite64(', 'writev(')):
        marks = re.findall(r'MARK\d{6}', rest)
        if rest.startswith('write(1,') and 'ACK ' in rest:
            for k in marks:
                events.append(('ack', k))
        elif marks:
            events.append(('wal', set(marks)))
acks = bad = 0
syncs = sum(1 for k, _ in events if k == 'sync')
for i, (kind, mark) in enumerate(events):
    if kind != 'ack':
        continue
    acks += 1
    w = next((j for j in range(i) if events[j][0] == 'wal' and mark in events[j][1]), None)
    ok = w is not None and any(events[j][0] == 'sync' for j in range(w + 1, i))
    if not ok:
        bad += 1
        print('ack without a sync after its WAL write:', mark, 'wal write at', w)
print(f'acks {acks}, fdatasync calls {syncs}, acknowledged before the sync of their record: {bad}')
