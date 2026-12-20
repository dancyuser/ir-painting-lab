"""Build a portable side-by-side report of paired rediscovery trials."""
import argparse
import base64
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from geometry_stress import candidates,save_rows
from profiles import read


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def summary(d,prev):
    old = {t['id']:t for t in table(prev/'summary.csv')}
    legacy = table(d/'legacy/results.csv') if (d/'legacy/results.csv').exists() else []
    field = {t['id']:t for t in table(d/'field.csv')}
    fixed = {(t['id'],t['plan']):int(t['raw']) for t in table(d/'fixed.csv')}
    raw = table(d/'results.csv')
    rgb = table(d/'rgb.csv')
    sham = table(d/'controls/sham_raw.csv')
    for name,o in old.items():
        tests = [t for t in raw if t['id']==name]
        s = dict(id=name,field=int(int(field[name]['matched'])>0),
                 field_raw=int(int(field[name]['raw'])>0),field_strict=int(int(field[name]['strict'])>0))
        for prefix in ['base','boot','drop','omit','frame_1','frame_2','bracket_1','bracket_2','projective_1','projective_2']:
            group = [t for t in tests if t['plan']==prefix or t['plan'].startswith(prefix+'_')]
            def mean(key):
                return sum(int(t[key]) for t in group)/len(group)
            tag = prefix.replace('_','')
            s[tag+'_n'] = len(group)
            s[tag+'_fixed'] = sum(fixed[name,t['plan']] for t in group)/len(group)
            for k in ['raw','matched','first_raw','strict']:
                s[tag+'_'+k] = mean(k)
            if tag in o:
                s[tag+'_old'] = float(o[tag])
        for lev in (1,2):
            prior = [t for t in legacy if t['id']==name and t['plan'].startswith(f'projective_{lev}_')]
            s[f'legacy{lev}'] = sum(int(t['raw']) for t in prior)/len(prior) if prior else None
            key = 'rgb'+str(lev)
            s[key+'_old'] = float(o[key])
            trials = [t for t in rgb if t['id']==name and int(t['level'])==lev]
            s[key+'_ir'] = sum(t['group']=='ir' for t in trials)/len(trials) if trials else None
        controls = [t for t in sham if t['id']==name]
        s['sites'] = len(controls)
        s['background'] = sum(int(t['hit']) for t in controls)
        s['background_raw'] = sum(int(t['raw']) for t in controls)
        s['failed_groups'] = ' '.join(t['plan'][5:] for t in tests if t['plan'].startswith('drop_') and not int(t['raw']))
        yield s


def report(root,d,prev):
    rows = list(summary(d,prev))
    save_rows(d/'summary.csv',rows)
    rows.sort(key=lambda s:-s['boot_raw'])
    h = """<!DOCTYPE html><html lang=ru><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Натюрморт · повторный поиск</title>
<style>body{max-width:1160px;margin:auto;background:#f5f4ee;color:#163832;font:16px/1.5 system-ui;padding:4vw 2vw}
h1{font: bold clamp(32px,5vw,56px)/1.1 Georgia}h2{margin:.7em 0}header,small{color:#49625b}
article{background:white;padding:20px;border-radius:16px;margin:24px 0}section{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:center;white-space:nowrap;font-size:15px}
th,td{padding:9px 7px;border:2px solid white}th{background:#e9ede9}
a{color:#006956}p{max-width:950px}summary{cursor:pointer;font-weight:bold}
svg{max-width:320px;width:48%;background:#333}figure{margin:0}
label{display:inline-block;background:#143b34;color:white;padding:7px 14px;border-radius:20px;position:sticky;top:4px}
body:has(#off:checked) line{display:none}article{scroll-margin-top:48px}</style>
<header>НАТЮРМОРТ / ГИБРИДНАЯ РЕГИСТРАЦИЯ / ИК</header>
<h1>Какие штрихи находятся повторно?</h1>
<p>Поиск по всей мозаике рассматривает линии без исходных координат. В повторных испытаниях исходная отметка выбирает окно 192 × 192 px на сетке с шагом 32 px. Детектор проверяет всё окно по 24 направлениям на четырёх масштабах. Сопоставление со старой осью выполняется после поиска.</p>
<article id="top"><h2>Повторное обнаружение и подтверждение на NEF</h2>
<p>Нажмите на код, чтобы увидеть фрагмент. Для полной мозаики «ось» означает лишь геометрическое совпадение. В остальных столбцах учитываются совпадения, прошедшие также проверку исходных NEF. Числа показывают успешные испытания из общего числа.</p>
<section><table><tr><th>Штрих</th><th>Вся мозаика</th><th>Локально</th><th>Бутстрэп</th><th>Без группы</th><th>Без кадра 85 мм</th><th>Фон + NEF</th></tr>"""
    def cell(v,n):
        return f'<td style="background:hsl({20+v*135},47%,{94-23*v}%)">{round(v*n)}/{n}</td>'
    for t in rows:
        k=t['id']
        label = 'строго' if t['field_strict'] else 'доп.' if t['field_raw'] else 'ось' if t['field'] else '—'
        h += f'<tr><th><a href="#{k}">{k}</a></th><td>{label}</td>'
        for key in ['base','boot','drop','omit']:
            h += cell(t[key+'_raw'],t[key+'_n'])
        h += f'<td>{t["background_raw"]}/{t["sites"]}</td></tr>'
    h += """</table></section><p>Бутстрэп выбирает кадры с возвращением внутри каждой группы. Повторы участвуют в HDR, но каждый файл даёт только один независимый голос. При исключении 16 групп общих планов меняются доступные подтверждения, при исключении четырёх групп крупных планов меняется и мозаика. Фокус, поправки ECC и коэффициенты яркости зафиксированы.</p></article>
<article><h2>Геометрия при повышенном отклонении</h2>
<p>Каждая пара — доля успешных проверок на фиксированной оси и после повторного поиска при тех же смещениях. При изменении перспективы в прежнем расчёте сдвиг углов оказался в 2,75 раза меньше заданного. Для сопоставления обе версии поиска проверены и при прежнем, и при исправленном смещении. Для RGB проверяется категория ИК на заново найденной оси, прочерк означает отсутствие подтверждённой оси.</p>
<section><table><tr><th>Код</th><th>Кадры</th><th>Группы</th><th>Прежняя перспектива</th><th>Исправленная</th><th>RGB</th></tr>"""
    def pct(x):
        return '—' if x is None else f'{x:.0%}'
    for t in rows:
        h += '<tr><th>'+t['id']+'</th>'
        for k in ['frame2','bracket2','projective2','rgb2']:
            if k=='projective2':
                h += '<td>'+pct(t[k+'_old'])+' → '+pct(t['legacy2'])+'</td>'
            a,b = ('_old','_ir') if k=='rgb2' else ('_fixed','_raw')
            h += '<td>'+pct(t[k+a])+' → '+pct(t[k+b])+'</td>'
        h+='</tr>'
    h += """</table></section><p>На общей сетке 2156 × 1694 повышенные смещения равны 2,48 px для общих и 1,93 px для крупных планов, 6,19 px для RGB. Для перспективы задано смещение каждого угла. При каждой попытке отбор проходит хотя бы одна подходящая ось. Совпадение требует расстояния центров до 24 px, поперечного отклонения до 7 px и угла до 15°. Поиск может как восстановить смещённую ось, так и потерять слабый штрих. Доли не оценивают вероятность подрисунка.</p></article>"""
    h += """<article><h2>Контроль на реальном фоне</h2>
<p>Оси того же направления на расстоянии 96–260 px проверены без вставок и попарно с искусственными штрихами. В таблице показаны новые совпадения там, где до вставки совпадений не было. Ширина задана на половине максимального ослабления. Модель нанесена на линейную мозаику. Этот тест оценивает обнаружение до этапа проверки NEF.</p>
<section><table><tr><th>Ширина, px</th><th>Контраст</th><th>Новые совпадения</th><th>Доля</th></tr>"""
    for r in table(d/'controls/by_level.csv'):
        n = int(r['trials'])-int(r['present_before'])
        h+=f'<tr><td>{r["width_px"]}</td><td>{r["depth_pct"]}%</td><td>{r["gained"]}/{n}</td><td>'+pct(int(r['gained'])/n if n else None)+'</td></tr>'
    h+='</table></section>'
    h+=f'<p>На фоне совпали {sum(r["background"] for r in rows)} из {sum(r["sites"] for r in rows)} осей. После проверки NEF осталось {sum(r["background_raw"] for r in rows)}. Участки не размечены экспертами, поэтому это частота совпадений, а не доля ложных срабатываний.</p></article>'
    items={t['id']:t for t in candidates(root)}
    base={t['id']:t for t in table(d/'results.csv') if t['plan']=='base'}
    ir=read(root/'mosaic.png')
    vis=read(root/'report/visible.png',1)
    h+='<label><input type=checkbox id=off> Скрыть разметку</label>'
    for t in rows:
        k=t['id']
        h+=f'<article id="{k}"><a href="#top">↑ Сводная таблица</a><h2>{k}</h2><figure>'
        line=items[k]['line']
        center=np.reshape(line,(2,2)).mean(0)
        for image,scale in [(ir,1),(vis,2.75)]:
            w=round(240/scale)
            crop=cv.getRectSubPix(image,(w,w),tuple(center/scale))
            b64=base64.b64encode(cv.imencode('.png',crop)[1]).decode()
            h+=f'<svg viewBox="0 0 240 240"><image width="240" height="240" href="data:image/png;base64,{b64}"/>'
            for a,color in [(line,'#ffaf14'),(json.loads(base[k]['line']),'#00ffcf')]:
                if a:
                    (x,y),(u,v)=np.reshape(a,(2,2))-center+120
                    h+=f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="1.6"/>'
            h+='</svg> '
        h+='</figure><small>ИК слева, RGB справа. Оранжевая ось исходная, бирюзовая найдена в локальном окне. При совпадении видна только бирюзовая.</small>'
        h+='<section><table><tr><th>Сценарий</th><th>Фикс.</th><th>Найдена ось</th><th>Ось + NEF</th><th>Строго</th></tr>'
        for tag,title in [('boot','Бутстрэп'),('drop','Без группы'),('omit','Без кадра'),('frame1','Кадры · обычный'),('frame2','Кадры · повышенный'),('bracket1','Группы · обычный'),('bracket2','Группы · повышенный'),('projective1','Перспектива · обычный'),('projective2','Перспектива · повышенный')]:
            h+='<tr><th>'+title+'</th>'+''.join(cell(t[tag+'_'+x],t[tag+'_n']) for x in ('fixed','matched','raw','strict'))+'</tr>'
        h+='</table></section><p>Группы, после исключения которых нет подтверждения по NEF — '+(t['failed_groups'] or 'нет')+'.</p></article>'
    (d/'report.html').write_text(h+'</html>',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','d','prev']:
        p.add_argument(name,type=Path)
    report(**vars(p.parse_args()))
