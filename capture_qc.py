"""Screen existing raw_series and hdr_series measurements for capture issues."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def screen(sensor, quality):
    planes = defaultdict(list)
    for row in sensor:
        planes[row['id']].append(row)
    for q in quality:
        channels = planes[q['id']]
        if len(channels) != 4:
            raise ValueError('Expected four sensor phases for '+q['id'])
        peak = max((float(c['p99'])-float(c['black'])) /
                   (float(c['white'])-float(c['black'])) for c in channels)
        near = max(int(c['at_white']) / int(c['count']) for c in channels)
        hard = max(int(c['at_limit']) / int(c['count']) for c in channels)
        blocks = int(q['blocks'])
        soft = int(q['softer_blocks']) / blocks if blocks else None
        flags = []
        if near >= .001:
            flags.append('inspect_highlights')
        elif peak < .25:
            flags.append('inspect_shadows')
        if soft is None:
            flags.append('no_focus_data')
        elif soft >= .1:
            flags.append('compare_focus')
        yield dict(group=q['group'], id=q['id'], seconds=q['seconds'],
                   p99_headroom_ev=round(-math.log2(peak), 2) if peak>0 else '',
                   white_pct=round(near*100, 5), limit_pct=round(hard*100, 5),
                   softer_pct=round(soft*100, 2) if blocks else '',
                   review='|'.join(flags) or 'no_flag')


def run(folder):
    with (folder/'raw'/'sensor.csv').open() as sensor, (folder/'quality.csv').open() as quality:
        rows = list(screen(csv.DictReader(sensor), csv.DictReader(quality)))
    if not rows:
        raise ValueError('No measured exposures')
    with (folder/'capture-check.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for flag in ['inspect_highlights','inspect_shadows','compare_focus','no_focus_data','no_flag']:
        ids = [r['id'] for r in rows if flag in r['review']]
        print(flag, len(ids), *ids)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    run(**vars(parser.parse_args()))
