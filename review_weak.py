"""Local supplementary review of proposals supported across lighting groups."""
import argparse
import json
from pathlib import Path

import numpy as np
from profiles import read
from recovery import read as table
import proofs


def build(root,geo,v5,out):
    rows=table(out/'original-votes.csv')
    extra=[r for r in rows if int(r['weak']) and not int(r['strict'])]
    if not extra:
        print('No additional positions')
        return
    source=json.loads((v5/'data.js').read_text().removeprefix('const items='))
    byid={r['id']:r for r in source}
    items=[]
    gray=read(root/'visible.png')
    for row in extra:
        it=byid[int(row['id'])]
        x,y=np.rint(np.array(it['mid'])/2.75).astype(int)
        it['visible_tone']=int(np.median(gray[y-12:y+13,x-12:x+13]))
        it['consensus']=float(row['score'])
        items.append(it)
    proofs.build(root,geo,out,items)
    print('Additional',len(items),'RGB>=45',sum(i['visible_tone']>=45 for i in items))
    (out/'data.js').write_text('const items='+json.dumps(items))
    html=Path(__file__).with_name('strokes.html').read_text(encoding='utf8')
    html=html.replace('Проверка штрихов','Дополнительные участки')
    html=html.replace('k=t.id-1','k=items.indexOf(t)').replace("'ir.png'","'../v4/ir.png'")
    html=html.replace('DexiNed · два масштаба','Кривые · карта отклика').replace("'agreement.png'","'original.png'")
    html=html.replace('href="marked.jpg">Обзор','href="index.html">Сводка')
    html=html.replace('href="regions.csv"','href="../v5/regions.csv"').replace('href="evidence.csv"','href="../v5/evidence.csv"')
    html=html.replace('Проверка повторяемости тёмных линий.', 'Участки не прошли прежний строгий отбор. Ниже указаны причины и минимальный отклик по группам освещения. Карта кривых независима от отбора.')
    html=html.replace("+' · x,y '","+' · минимум '+pct(item.consensus)+(item.visible_tone<45?' · тёмный цветной эталон':'')+' · x,y '")
    html=html.replace(" if(k==='one')"," if(k==='lit')return t.visible_tone>=45\n if(k==='one')")
    html=html.replace("one:'Только","lit:'Светлее в цвете',one:'Только")
    (out/'review.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','geo','v5','out'):
        p.add_argument(k,type=Path)
    build(**vars(p.parse_args()))
