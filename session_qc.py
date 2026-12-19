"""Compare the local shooting guide log with frames.csv without changing any images."""
import argparse
import csv
import json
import re
from pathlib import Path


def numbers(raw):
    for token in re.split(r'[,;\s]+',re.sub(r'\s*[-–—]\s*','-',raw.strip())):
        if not token:
            continue
        match = re.fullmatch(r'(?:DSC_)?(\d{1,4})(?:-(?:DSC_)?(\d{1,4}))?',token,re.I)
        if not match:
            raise ValueError(f'Invalid Nikon number or range: {token!r}')
        first = int(match[1])
        last = int(match[2] or first)
        if first>last:
            raise ValueError(token)
        yield from range(first,last+1)


def audit(plan,frames):
    seen = set()
    for index,step in enumerate(plan['steps'],1):
        if not step['shots']:
            continue
        ids = list(numbers(step.get('files','')))
        if not ids:
            yield index,step['light'],'','unlogged'
        schedule = step.get('frames')
        if ids and len(ids)!=step['shots']:
            yield index,step['light'],'','expected_%d_got_%d' % (step['shots'],len(ids))
        for slot,number in enumerate(ids):
            key = f'DSC_{number:04d}'
            errors = []
            if key in seen:
                errors.append('duplicate')
            seen.add(key)
            row = frames.get(key)
            if row is None:
                errors.append('missing')
            else:
                for field,expected in [('mm',step['f']),('iso',100),('aperture',plan['geometry']['a'])]:
                    if not row.get(field) or abs(float(row[field])-expected)>.05:
                        errors.append(field)
                if (row['status']=='dark') != (step.get('kind')=='dark' if 'kind' in step else step['light']=='off' and index!=2):
                    errors.append('dark_control')
                expected = schedule[slot]['seconds'] if schedule and slot<len(schedule) else step['seconds']
                if not row.get('seconds') or abs(float(row['seconds'])/expected-1)>.12:
                    errors.append('check_bracket')
            yield index,step['light'],key,','.join(errors) or 'ok'
    for key in sorted(frames.keys()-seen):
        yield '', '',key,'unassigned'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text(encoding='utf-8'))
    with (args.folder/'frames.csv').open() as f:
        rows={row['id']:row for row in csv.DictReader(f)}
    results=list(audit(plan,rows))
    with (args.folder/'session-check.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','light','frame','review'])
        writer.writerows(results)
