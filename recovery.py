"""Compare blind searches using the same locations before and after injection."""
import csv
from pathlib import Path
import argparse
import numpy as np


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def match(truth, regions):
    """Return proposal, strict and best matched ID for each trial."""
    lines=np.array([[float(r[k]) for k in ('x1','y1','x2','y2')] for r in regions]).reshape(-1,4)
    mid=(lines[:,:2]+lines[:,2:])/2
    vec=lines[:,2:]-lines[:,:2]
    vec/=np.maximum(np.linalg.norm(vec,axis=1)[:,None],1e-6)
    passed=np.array([not r['flags'] for r in regions],bool)
    for t in truth:
        theta=float(t['angle'])
        u=np.array([np.cos(theta),np.sin(theta)])
        d=mid-[float(t['x']),float(t['y'])]
        hits=(abs(d@u)<=44)&(abs(d@[-u[1],u[0]])<=5)&(abs(vec@u)>=np.cos(np.deg2rad(10)))
        ids=np.flatnonzero(hits)
        yield int(hits.any()),int((hits&passed).any()),' '.join(regions[j]['id'] for j in ids)


def summarize(bench,legacy,faint):
    truth=read(bench/'truth.csv')
    repeats=len(truth)//len({(r["width"],r["pct"]) for r in truth})
    html=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Чувствительность поиска штрихов</title>
<style>body{max-width:920px;margin:auto;padding:3%;font:17px/1.5 system-ui;background:#fcfaf4;color:#183339}
table{border-spacing:4px;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:center}
section{overflow-x:auto}h3{margin-bottom:4px}small{color:#446}h1,h2{line-height:1.15}</style>
<h1>Какие линии находит обработчик</h1>
<p>Цифровой тест на фоне реальной ИК-мозаики. Каждая ячейка показывает количество найденных штрихов из 22.
По горизонтали — пиковое снижение линейной яркости, по вертикали — ширина на половине глубины.
В скобках приведён ориентир в мм при ширине поля 490 мм на 5929 пикселей.</p>
<p>Совпадения в исходном изображении исключены из числа находок. Для зачёта нужны отклонение угла до 10°, поперечная ошибка до 5 пикселей и продольная до 44.
Строгий отбор требует подтверждения в отдельных кадрах, перекрытия, отличия от соседних профилей и слабого соответствия цветному снимку.</p>''']
    for name,path,title in [('legacy',legacy,'LSD и DexiNed'),('faint',faint,'Направленный поиск')]:
        html.append('<h2>'+title+'</h2>')
        for suffix,folder in [('control',path),('test',bench/name)]:
            regions=read(folder/'regions.csv')
            passed=sum(not r['flags'] for r in regions)
            print(name,suffix,len(regions),passed)
            label='Без вставок' if suffix=='control' else 'Со вставками'
            html.append(f'<div>{label} · {len(regions)} кандидатов, прошли отбор {passed}</div>')
            keys=[name+'_'+suffix+'_'+k for k in ('found','passed','ids')]

            for t,result in zip(truth,match(truth,regions)):
                t.update(zip(keys,result))
        for stage,subtitle in [('found','Поиск'),('passed','Строгий отбор')]:
            key=name+'_test_'+stage
            control=name+'_control_'+stage
            total=sum(t[key] and not t[control] for t in truth)
            random=sum(t[control] for t in truth)
            print(name,stage,total,'control',random)
            html.append(f'<h3>{subtitle} · {total} из {len(truth)}</h3><small>Совпадений до вставки — {random} из {len(truth)}</small><section><table><tr><th>пкс (мм)</th>')
            contrasts=sorted({int(t['pct']) for t in truth})
            html.extend(f'<th>{c}%</th>' for c in contrasts)
            html.append('</tr>')
            for width in sorted({int(t['width']) for t in truth}):
                html.append(f'<tr><th>{width} ({width*490/5929:.2f})</th>')
                row=[]
                for pct in contrasts:
                    group=[t for t in truth if int(t['width'])==width and int(t['pct'])==pct]
                    count=sum(t[key] and not t[control] for t in group)
                    row.append(count)
                    html.append(f'<td style="background:rgba(45,161,129,{.06+.72*count/len(group):.2f})">{count}</td>')
                print(width,row)
                html.append('</tr>')
            html.append('</table></section>')
    html.append('<h2>Сводка по контрасту · направленный поиск</h2><section><table><tr><th>Контраст</th><th>Проб</th><th>Поиск</th><th>Строгий</th><th>Контроль поиска</th></tr>')
    for c in contrasts:
        subset=[t for t in truth if int(t['pct'])==c]
        counts=[sum(t['faint_test_'+k] and not t['faint_control_'+k] for t in subset) for k in ('found','passed')]
        control=sum(t['faint_control_found'] for t in subset)
        html.append(f'<tr><th>{c}%</th><td>{len(subset)}</td><td>{counts[0]}</td><td>{counts[1]}</td><td>{control}</td></tr>')
    html.append('</table></section><p>Контроль поиска показывает, сколько раз на этих координатах уже была похожая линия до вставки. Поиск создаёт существенно больше кандидатов. Лимиты алгоритмов различаются. Для строгой проверки ослабление дополнительно спроецировано в каждый исходный кадр по той же геометрии, что использована для измерения. Такая проверка оптимистична относительно реальной съёмки.</p>')
    html[0]=html[0].replace('из 22.',f'из {repeats}.')
    html.append('<p>Один натюрморт, прямые штрихи длиной около 9 мм. Ширина и контраст заданы на готовой цифровой мозаике. Модель не воспроизводит рассеяние краски, объектив, отражательную способность пигментов и шум фотонов. Результат не устанавливает физический предел камеры или наличие подрисунка.</p>')
    (bench/'index.html').write_text(''.join(html),encoding='utf8')
    with (bench/'recovery.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(truth[0]))
        writer.writeheader()
        writer.writerows(truth)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bench','legacy','faint'):
        p.add_argument(k,type=Path)
    summarize(**vars(p.parse_args()))
