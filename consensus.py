"""Review weak responses across exposure brackets. Remains separate from strict flags."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from recovery import read,match


def score(item):
    # Give a bracket one vote, irrespective of how many exposures it contains.
    groups=defaultdict(list)
    for _,bracket,kind,status,focus,depth,_,controls in item['frames']:
        if status=='valid' and len(controls)==2:
            groups[kind,bracket].append((depth,depth-max(controls)))
    votes=defaultdict(list)
    for (kind,bracket),rows in groups.items():
        votes[kind].append(tuple(map(median,zip(*rows))))
    result={'id':item['id'],'rgb':item['rgb'],'obstruction':item['visible']}
    scores=[]
    for k in ['85','F','L','R']:
        rows=votes[k]
        result[k+'_groups']=len(rows)
        if rows:
            depth,excess=map(median,zip(*rows))
            value=min(depth,excess)
        else:
            value=-1
        result[k+'_score']=value
        scores.append(value)
    supported=(len(votes['85'])>=2 and all(votes[k] for k in ('F','L','R')))
    result['score']=min(scores) if supported else -1
    result['weak']=int(supported and min(scores)>=.009 and result['rgb']<.15 and result['obstruction']<.25)
    result['strict']=int(not item['flags'])
    return result


def analyze(folder,out,label):
    data=json.loads((folder/'data.js').read_text().removeprefix('const items='))
    scores=[score(i) for i in data]
    scores.sort(key=lambda r:-r['score'])
    with (out/(label+'-votes.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    accepted={r['id'] for r in scores if r['weak'] or r['strict']}
    print(label,'strict + weak',len(accepted),flush=True)
    return [r for r in read(folder/'regions.csv') if int(r['id']) in accepted]


def run(actual,bench,out):
    out.mkdir(exist_ok=True,parents=True)
    truth=read(bench/'truth.csv')
    before=list(match(truth,analyze(actual,out,'original')))
    after=list(match(truth,analyze(bench/'faint',out,'test')))
    with (out/'weak-recovery.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('width pct before after new'.split())
        for t,a,b in zip(truth,before,after):
            writer.writerow([t['width'],t['pct'],a[0],b[0],int(b[0] and not a[0])])
    print('control',sum(a[0] for a in before),'recovery',sum(b[0] and not a[0] for a,b in zip(before,after)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('actual','bench','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
