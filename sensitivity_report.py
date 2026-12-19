"""Summarize the two independent trials for the local v3/v5/v6 layout."""
from pathlib import Path
import argparse
import numpy as np
from recovery import read


def build(bench,out):
    edges=read(out/'edge-widths.csv')
    weak=read(out/'weak-recovery.csv')
    old=read(bench/'recovery.csv')
    curves=[read(out/(k+'-curves.csv')) for k in ['original','filtered','blur']]
    assert [(r['width'],r['pct']) for r in weak]==[(r['width'],r['pct']) for r in old]
    total=lambda rows: sum(int(r['new']) for r in rows)
    contrast=sorted({int(r['pct']) for r in weak})
    html=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Проверка чувствительности · IR Painting Lab</title>
<style>body{font:17px/1.55 system-ui;color:#163637;background:#f6f5ef;max-width:950px;padding:3%;margin:auto}
article{border:1px solid #d4dddb;background:white;border-radius:14px;padding:18px;margin:20px 0;overflow:auto}
h1,h2{line-height:1.15;margin-top:8px}a{color:#136456;font-weight:600}table{width:100%;text-align:center;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{padding:8px;border-bottom:1px solid #dae1df}th{background:#e8f3ed}nav{display:flex;gap:20px;flex-wrap:wrap}
input,canvas{display:block;width:100%}canvas{cursor:crosshair}button{padding:8px}</style>
<h1>Поиск слабых линий</h1><nav><a href="review.html">Дополнительные участки</a><a href="../v5/index.html">Строгий отбор</a>
<a href="../bench5/index.html">Предыдущий тест</a></nav>
<article><h2>Прямые штрихи · проверка по экспозициям</h2>
<p>Известные штрихи на цифровых копиях. Колонки показывают прежний строгий отбор и расширенный список с учётом согласия серий. Для каждой колонки отдельно исключены совпадения до вставки.</p>
<table><tr><th>Контраст</th><th>Проб</th><th>Строгий</th><th>Расширенный</th></tr>''']
    for c in contrast:
        rows=[r for r in weak if int(r['pct'])==c]
        n=sum(int(r['faint_test_passed']) and not int(r['faint_control_passed']) for r in old if int(r['pct'])==c)
        html.append(f'<tr><td>{c}%</td><td>{len(rows)}</td><td>{n}</td><td>{total(rows)}</td></tr>')
    html.append(f"""</table><p>Расширенный список · {total(weak)} из {len(weak)}. До вставки совпало {sum(int(r['before']) for r in weak)}. Это контроль случайных совпадений, не число ошибочных диагнозов.</p></article>
<article><h2>Изогнутые штрихи · первичный поиск</h2><p>Отдельная выборка. Нужны отклики в радиусе 3 пикселей вдоль хотя бы 70% дуги и прирост от 30 процентных пунктов. Разные фрагменты могут покрыть одну дугу. Строгая проверка по NEF к дугам не применялась.</p>
<table><tr><th>Контраст</th><th>Проб</th><th>Исходный</th><th>После Фурье</th><th>С размытием</th></tr>""")
    for c in contrast:
        values=[total([r for r in data if int(r['pct'])==c]) for data in curves]
        print(c,values)
        html.append(f"<tr><td>{c}%</td><td>{sum(int(t['pct'])==c for t in curves[0])}</td>"+''.join(f'<td>{v}</td>' for v in values)+'</tr>')
    html.append('</table><h3>Дуги с размытием · найдено / проб</h3><table><tr><th>Ширина до размытия</th>'+''.join(f'<th>{c}%</th>' for c in contrast)+'</tr>')
    for w in sorted({int(r['width']) for r in curves[2]}):
        html.append(f'<tr><th>{w} пкс</th>')
        for c in contrast:
            subset=[r for r in curves[2] if int(r['width'])==w and int(r['pct'])==c]
            html.append(f'<td style="background:rgba(50,167,139,{total(subset)/len(subset)*.65})">{total(subset)}/{len(subset)}</td>')
        html.append('</tr>')
        print(w,total([r for r in curves[2] if int(r['width'])==w]))
    html.append('</table><p>Контраст задан до размытия. Узкие линии после него становятся слабее. Фильтрация применялась отдельно от размытия.</p></article><article><h2>Переход от 10 до 90% яркости</h2>')
    for mm in (50,85):
        rows=[r for r in edges if float(r['mm'])==mm]
        if rows:
            lo,med=np.percentile([float(r['mosaic_px']) for r in rows],[10,50])
            html.append(f"<p><b>{mm} мм</b> · {len(rows)} переходов, {len(set(r['id'] for r in rows))} кадров. На шкале мозаики 10-й процентиль {lo:.2f} пкс, медиана {med:.2f} пкс.</p>")
    html.append(f"""<p>Для теста размыта только добавляемая маска. Гауссово σ = {float(curves[2][0]['sigma']):.2f} пкс по 10-му процентилю на 85 мм. Естественные края зависят от мазка и контраста. Это условный сценарий, оптическая разрешающая способность неизвестна.</p></article>""")
    html.append('''<article><h2>Карта кривых на исходной картине</h2><p>Нажмите на обзор для увеличения. Голубые линии показывают отклик фильтра. В него входят трещины, фактура и границы предметов.</p>
<canvas id="overview" width="900" height="707"></canvas><label>Видимость линий<input type="range" min="0" max="100" value="70" id="opacity"></label>
<canvas id="detail" width="900" height="460"></canvas></article>
<script>
const get=id=>document.getElementById(id),overview=get('overview'),detail=get('detail'),opacity=get('opacity')
const im=new Image(),mask=new Image()
let x=3619,y=3756
function draw(){
 if(!im.naturalWidth||!mask.naturalWidth)return
 const a=overview.getContext('2d'),b=detail.getContext('2d')
 a.drawImage(im,0,0,900,707)
 a.strokeStyle='#00ffea';a.lineWidth=2
 a.strokeRect((x-450)*900/im.width,(y-230)*707/im.height,900*900/im.width,460*707/im.height)
 b.drawImage(im,x-450,y-230,900,460,0,0,900,460)
 b.save();b.globalCompositeOperation='screen';b.globalAlpha=opacity.value/100
 b.drawImage(tinted,x-450,y-230,900,460,0,0,900,460);b.restore()
}
const tinted=document.createElement('canvas')
mask.onload=()=>{
 tinted.width=mask.width;tinted.height=mask.height
 const c=tinted.getContext('2d');c.drawImage(mask,0,0);c.globalCompositeOperation='multiply'
 c.fillStyle='#00ffea';c.fillRect(0,0,mask.width,mask.height);draw()
}
im.onload=draw;im.src='../v4/ir.png';mask.src='original.png'
overview.onclick=e=>{
 const r=overview.getBoundingClientRect()
 x=Math.max(450,Math.min(im.width-450,Math.round(im.width*(e.clientX-r.left)/r.width)))
 y=Math.max(230,Math.min(im.height-230,Math.round(im.height*(e.clientY-r.top)/r.height)));draw()
}
opacity.oninput=draw
</script>''')
    (out/'index.html').write_text(''.join(html),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bench',type=Path)
    p.add_argument('out',type=Path)
    build(**vars(p.parse_args()))
