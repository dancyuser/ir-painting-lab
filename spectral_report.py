"""Local offline dossier. Generate after stress.py and verify_spans.py."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np

from recovery import read,match


def benchmark(bench,out):
    values=[]
    for name,folder,trial in [('цифровой',bench,out),('с размытием',out/'holdout',out/'holdout')]:
        truth=read(folder/'truth.csv')
        baseline=read(out/'real'/'regions.csv')
        new=read(trial/'injected'/'regions.csv')
        for stage in ['found','strict','extended']:
            def keep(row):
                return stage=='found' or not row['flags'] or (stage=='extended' and int(row['weak']))
            before,after=[list(match(truth,list(filter(keep,rows)))) for rows in [baseline,new]]
            for t,b,a in zip(truth,before,after):
                values.append(dict(test=name,stage=stage,pct=int(t['pct']),width=int(t['width']),
                                   x=t['x'],y=t['y'],control=b[0],new=int(a[0] and not b[0])))
    with (out/'recovery.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    return values


def page(bench,v6,out):
    data=benchmark(bench,out)
    audit=json.loads((out/'audit.js').read_text().split('=',1)[1])
    stats=audit['stats']
    test={r['id']:r for r in read(out/'stress.csv')}
    for it in audit['items']:
        it['passes']=test[it['id']]['passes']
    spans=read(out/'spans.csv')
    audit['spans']=spans
    (out/'audit.js').write_text('const audit='+json.dumps(audit,allow_nan=False))
    html=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ИК · Испытания</title><style>body{background:#f6f4ec;color:#142f32;max-width:1000px;margin:auto;padding:3%;font:17px/1.5 system-ui}h1,h2{line-height:1.2}h1{font:42px Georgia}article{margin:18px 0;padding:20px;background:white;border-radius:12px;overflow:auto;break-inside:avoid}a{color:#17635b}table{width:100%;border-collapse:collapse;text-align:center;font-variant-numeric:tabular-nums}th{background:#e0eee9}th,td{padding:8px;border-bottom:1px solid #d3e0dd}p{margin:10px 0}small{color:#8b411d}</style>
<a href="index.html">← Сравнить изображения</a>
<h1>Проверка спектральных различий</h1>
<p>Одна картина, телефонный снимок, 66 рабочих NEF, из них 12 на 85 мм. ИК-мозаика 5929 × 4658. Все маски и обратные фильтры — средства осмотра. Подрисунок по ним не подтверждается.</p>
<article><h2>Проверка видимого соответствия</h2>''']
    html.append(f"""<p>По {stats['matches']} сопоставлениям медиана и 90-й процентиль расхождения в пикселях цветного снимка</p><table><tr><th>Выравнивание</th><th>Медиана</th><th>90%</th></tr>""")
    for k,label in [('before','До уточнения'),('after','Локальные сдвиги по точкам'),('ecc','Градиенты ECC')]:
        if k in stats:
            html.append(f'<tr><td>{label}</td><td>{stats[k][0]:.2f}</td><td>{stats[k][1]:.2f}</td></tr>')
    html.append(f"""</table><p>Использованный допуск — {stats['tolerance']} пкс. По яркости исключено {stats['unknown']:.1%} изображения. Метрики относятся к отобранным соответствиям, без независимого эталона.</p>
<p>В таблице число прохождений при изменении совмещения, сглаживания, допуска и порога темноты. Это чувствительность к настройкам, а не вероятность подрисунка.</p>
<table><tr><th>Участок</th><th>Прохождения</th><th>Отбор</th></tr>""")
    for it in audit['items']:
        if it['group']=='ir':
            label='строгий' if it['strict'] else 'дополнительный'
            html.append(f"""<tr><td><a href="index.html#{it['id']}">{it['id']}</a></td><td>{it['passes']} / 54</td><td>{label}</td></tr>""")
    html.append(f"""</table><p>Проверка перехода через контрастную границу в цвете — {sum(int(t['cross']) for t in test.values())} из {len(test)}. Учитывается изменение от 32 уровней из 255 и продолжение тёмной линии по обе стороны. Тест может пропускать пологие переходы и дуги.</p>
<h2>Профиль между близкими отрезками</h2><p>Дополнительная проверка после отбора. Для двух расстояний до боковых полос показаны доля тёмного пути и число совпадений среди пригодных кадров. Направление света оценено приближённо.</p>
<table><tr><th>Пара</th><th>Радиус</th><th>Путь</th><th>85 мм</th><th>Общий</th><th>Ярче слева</th><th>Ярче справа</th></tr>""")
    for t in spans:
        html.append(f"<tr><td>{t['pair']}</td><td>{t['radius']}</td><td>{float(t['fraction']):.0%}</td>"+''.join(f"<td>{t['hit'+k]}/{t['n'+k]}</td>" for k in ('85','F','L','R'))+'</tr>')
    html.append('''</table><p><a href="spans.csv">Профили</a> · <a href="stress.csv">Все положения</a></p></article>''')
    for name in ['цифровой','с размытием']:
        sample=[t for t in data if t['test']==name]
        html.append(f'<article><h2>Прямые штрихи · тест {name}</h2><table><tr><th>Контраст</th><th>Проб</th><th>Поиск</th><th>Строгий</th><th>Расширенный</th></tr>')
        for c in [1,2,3,5,8,12,20,0]:
            rows=[t for t in sample if not c or t['pct']==c]
            label=str(c)+'%' if c else 'Всего'
            html.append(f'<tr><td>{label}</td><td>{len(rows)//3}</td>'+''.join(f"<td>{sum(t['new'] for t in rows if t['stage']==k)}</td>" for k in ('found','strict','extended'))+'</tr>')
        html.append('</table><p>Совпадения на тех же местах до вставки исключены по каждому этапу отдельно. Новые позиции и условное гауссово размытие во втором опыте. Два опыта не дают изолированной оценки эффекта размытия. Ширина фильтра не равна толщине рисунка.</p></article>')
    samples=read(out/'sampling.csv')
    good=[t for t in samples if float(t['support'])>.95 and t['normal_mae'] and float(t['normal_mae'])>0]
    ratio=np.median([float(t['drizzle_mae'])/float(t['normal_mae']) for t in good]) if good else None
    html.append(f"""<article><h2>Разрешение и обратная фильтрация</h2><p>Проверка удержанного кадра на 85 мм. Из {len(samples)} сравнений пригодны {len(good)} с покрытием более 95%. Медиана отношений средних абсолютных ошибок по фрагментам — {round(float(ratio),3) if ratio is not None else 'нет данных'} (дробная укладка на двойную сетку / обычное совмещение). Меньше единицы лучше. Кадр исключён из усреднения, но участвует в привязке. Это проверка воспроизводимости, не измерение разрешения.</p>
<table><tr><th>Тест дуг с размытием</th><th>Совпало до вставки</th><th>Найдено из 770</th></tr>""")
    for title,path in [('Исходный',v6/'blur-curves.csv'),('Обратный σ 2',out/'inverse2.csv'),('Обратный σ 4,66',out/'inverse5.csv')]:
        r=read(path)
        html.append(f"<tr><td>{title}</td><td>{sum(float(t['baseline'])>=.7 for t in r)}</td><td>{sum(int(t['new']) for t in r)}</td></tr>")
    html.append('''</table><p>Это первичный поиск дуг по совпадению скелета, без строгого отбора. Сильная версия использует ту же ширину размытия, что и генератор теста. Она может усиливать шум и создавать ложные контуры. Не использовать её как доказательство.</p><p><a href="recovery.csv">Все тестовые совпадения</a> · <a href="sampling.csv">Контроль совмещения</a></p></article>''')
    (out/'results.html').write_text(''.join(html),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bench','v6','out'):
        p.add_argument(k,type=Path)
    page(**vars(p.parse_args()))
