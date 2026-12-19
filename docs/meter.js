const canvas=$('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true})
let pixels=null,points=[],marking=false,seq=0,active=null
const welcome=$('decision').innerHTML
const phase=()=>+$('phase').value
$('shutter').innerHTML=times.map((t,i)=>'<option value="'+i+'">'+fmt(t)+' с</option>').join('')
function resetTrial(){
 seq++;pixels=null;marking=false;active=null
 canvas.hidden=$('manual').hidden=true
 $('reading').value='';$('photo').value='';$('ocr').textContent=''
 $('shutter').value=exposure(phase());$('iso').value=100
 $('decision').innerHTML=welcome
 refresh()
}
function refresh(){
 let i=phase(),r=record(i)
 $('trial').textContent='Попытка '+(r.log.length+1)
 $('goal').innerHTML=settings(i)+(r.lock!=null?'<p class="ok">Закреплено. Для новой калибровки сбросьте подбор.</p>':'')
 $('hint').textContent=['Снимите дисплей прямо. Все четыре графика должны быть внутри одной жёлтой рамки. Перед загрузкой укажите фактическую выдержку.','Используйте JPEG с камеры. Измеряется весь кадр с фоном.','Снимите страницу MTR, SPD, AP. Сверьте результат распознавания с экраном.'][$('kind').selectedIndex]
 $('history').innerHTML=r.log.length?r.log.map((x,j)=>'<div>'+(j+1)+' · '+fmt(times[x.index])+' с → '+fmt(times[x.index+x.delta])+' с　'+(x.delta?'':'✓')+'<br>R / G / B · '+(x.ends?x.ends.join(" / ")+" % шкалы":observations[x.reading])+'</div>').join(''):'Попыток пока нет. Здесь появятся выдержки и правые границы каналов.'
}
$('phase').onchange=resetTrial
$('restart').onclick=()=>{let r=record(phase());r.log=[];r.done=false;delete r.lock;delete r.current;persist();resetTrial()}
$('kind').onchange=resetTrial
function bars(ch){
 return '<div id="bars">'+ch.map((c,i)=>'<div>'+['Яркость','Красный','Зелёный','Синий'][i]+' · до '+c.end+'% шкалы</div><svg viewBox="0 0 360 48"><path stroke="#496069" d="M0 0V48H360V0 M90 0V48 M180 0V48 M270 0V48"/><path fill="'+['#eee8d8','#ff764e','#62d6a3','#729fff'][i]+'" d="M0 48 '+c.s.map((v,j)=>'L'+(j*3+1)+' '+(48-46*v)).join(' ')+' L360 48Z"/></svg>').join('')+'</div>'
}
$('observe').onclick=()=>{
 const reading=$('reading').value
 if(!reading){$('decision').textContent='Выберите положение светов на графике.';return}
 suggest(null,reading)
}
$('reading').onchange=()=>{seq++;active=null;$('decision').innerHTML=welcome}
function suggest(ch,reading=null){
 const i=phase(),index=+$('shutter').value,r=record(i),ad=reading?manualAdvice(reading,index,r.log):advise(ch,index,r.log)
 active=reading||ch
 const iso=+$('iso').value
 let warn=iso!==100?'Установите ISO 100 и переснимите при той же выдержке.':r.lock!=null?'Сначала сбросьте закреплённый подбор.':ad.hold?ad.msg:''
 const txt=ad.delta?'Следующий кадр · '+fmt(times[index+ad.delta])+' с':'Оставьте '+fmt(times[index])+' с'
 $('decision').innerHTML='<small>ОЦЕНКА ЭКСПОЗИЦИИ</small>'+(warn?'<p class="note">'+warn+'</p>':'<h2>'+txt+'</h2><p class="'+(ad.delta?'note':'ok')+'">'+ad.msg+(ad.delta?' Изменение '+(ad.delta>0?'+':'−')+Math.abs(ad.delta)+'/3 EV. Остальные параметры оставьте прежними.':'')+'</p>')+(ch?bars(ch)+'<p>Проценты показывают положение видимого края графика. По фото дисплея нельзя измерить долю пересвеченных пикселей RAW.</p>':'')+
 (!warn?'<button id="accept" class="cta">'+(ad.delta?'Применить к следующей пробе':'Закрепить и вернуться к серии')+'</button>':'')
 if(!warn){
  $('decision').insertAdjacentHTML('beforeend','<p>Сейчас '+fmt(times[index])+' с · ISO '+iso+' · f/'+G.a+'. Сравните с камерой перед подтверждением.</p>')
 }
 if(!warn)$('accept').onclick=()=>{
  r.log.push({index,seconds:times[index],delta:ad.delta,ends:ch?ch.slice(1).map(c=>c.end):null,reading,source:reading?'manual':$('kind').selectedIndex,at:new Date().toISOString()})
  r.current=index+ad.delta
  if(!ad.delta){r.lock=index;pos=i}
  persist();resetTrial()
  if(!ad.delta)go(1)
  else $('decision').innerHTML='<h2>Выставьте '+fmt(times[r.current])+' с</h2><p>Снимите ещё один кадр, откройте те же графики и укажите новое наблюдение. Не меняйте фокус и свет.</p>'
  window.scrollTo(0,0)
 }
}
$('shutter').onchange=$('iso').onchange=()=>{if(typeof active==='string')suggest(null,active);else if(active)suggest(active)}
function showPoints(){
 ctx.putImageData(pixels,0,0);ctx.lineWidth=Math.max(canvas.width/280,3);ctx.strokeStyle='#42ffd0'
 ctx.beginPath();points.forEach(([x,y],i)=>{if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y)})
 if(points.length===4)ctx.closePath()
 ctx.stroke()
 for(const [x,y] of points){ctx.fillStyle='#42ffd0';ctx.fillRect(x-7,y-7,14,14)}
 if(marking)$('hint').textContent='Нажмите угол жёлтой рамки вокруг всех графиков · '+['верхний левый','верхний правый','нижний правый','нижний левый'][points.length]
}
$('manual').onclick=()=>{points=[];marking=true;active=null;$('decision').innerHTML='Укажите четыре угла по часовой стрелке.';showPoints()}
canvas.onclick=e=>{
 if(!marking)return
 const b=canvas.getBoundingClientRect()
 points.push([(e.clientX-b.left)*canvas.width/b.width,(e.clientY-b.top)*canvas.height/b.height])
 if(points.length===4){marking=false;$('hint').textContent='Проверьте контур и совпадение четырёх графиков.';suggest(decodeChart(pixels,points))}
 showPoints()
}
function jpgHistogram({data}){
 const bins=Array.from({length:4},()=>Array(120).fill(0))
 for(let i=0;i<data.length;i+=4){
  let r=data[i],g=data[i+1],b=data[i+2]
  ;[.299*r+.587*g+.114*b,r,g,b].forEach((v,k)=>bins[k][Math.floor(v*120/256)]++)
 }
 return bins.map(row=>{
  let peak=Math.max(...row),s=row.map(v=>v/peak)
  return {s,end:round(100*(s.findLastIndex(v=>v>.01)+1)/120),edge:s[119],left:s[0]}
 })
}
async function ocr(id){
 const url=name=>new URL('vendor/'+name,location.href).href
 $('ocr').textContent='Читаю страницу настроек…'
 let worker
 try{
  worker=await Tesseract.createWorker('eng',1,{workerPath:url('worker.min.js'),corePath:url('tesseract-core-lstm.wasm.js'),langPath:url(''),cacheMethod:'none'})
  const c=document.createElement('canvas');c.width=canvas.width;c.height=canvas.height
  const t=c.getContext('2d');t.putImageData(pixels,0,0)
  const img=t.getImageData(0,0,c.width,c.height)
  for(let j=0;j<img.data.length;j+=4)img.data[j]=img.data[j+1]=img.data[j+2]=img.data[j+1]>186?0:255
  t.putImageData(img,0,0)
  await worker.setParameters({tessedit_pageseg_mode:'11'})
  const text=(await worker.recognize(c)).data.text
  if(id!==seq)return
  const raw=text.replace(/(\d)\.\s+(\d)/g,'$1.$2')
  const matches=[['ISO',raw.match(/\b(100|200|400|800|1600|3200)\b/)?.[1],100],['f/',raw.match(/\bF\s*(\d+(?:\.\d+)?)/i)?.[1],G.a],['мм',raw.match(/(\d+)\s*mm/i)?.[1],steps[phase()].f],['1/',raw.match(/1\s*\/\s*(\d+(?:\.\d+)?)/)?.[1],Math.round(10/times[+$('shutter').value])/10]]
  $('decision').innerHTML='<h2>Сверка настроек</h2>'+matches.map(([k,v,w])=>'<p>'+k+' · '+(v?v+(+v===w?' ✓':' · по плану '+w):'не прочитано')+'</p>').join('')+'<p>Подтвердите цифры визуально. Для оценки света загрузите гистограмму.</p>'
  $('ocr').textContent=text
 }finally{await worker?.terminate()}
}
$('photo').onchange=async e=>{
 const file=e.target.files[0];if(!file)return
 const id=++seq,kind=$('kind').selectedIndex
 e.target.value='';active=null;marking=false;$('decision').textContent='Проверяю кадр…';$('ocr').textContent=''
 try{
  const a=await createImageBitmap(file)
  if(id!==seq)return
  let m=Math.min(1,(kind===1?2600:1600)/Math.max(a.width,a.height))
  canvas.width=a.width*m;canvas.height=a.height*m
  ctx.drawImage(a,0,0,canvas.width,canvas.height);a.close()
  pixels=ctx.getImageData(0,0,canvas.width,canvas.height)
  canvas.hidden=false;$('manual').hidden=kind!==0
  if(!kind){
    points=frame(pixels)||[];showPoints()
    suggest(decodeChart(pixels,points))
    $('hint').textContent='Бирюзовый контур должен совпасть с жёлтой рамкой четырёх графиков. Сверьте пики с экраном.'
  }else if(kind===1){
    const ex=await exifr.parse(file).catch(()=>null)
    if(id!==seq)return
    if(ex?.ExposureTime)$('shutter').value=nearest(ex.ExposureTime)
    if(ex?.ISO&&[100,200,400,800].includes(ex.ISO))$('iso').value=ex.ISO
    $('ocr').textContent=ex?.ExposureTime?'EXIF · '+ex.ExposureTime+' с · ISO '+ex.ISO+' · f/'+ex.FNumber+' · '+ex.FocalLength+' мм':'Нет EXIF. Проверьте введённые настройки.'
    if(ex?.ISO>800||ex?.FNumber&&Math.abs(ex.FNumber-G.a)>.1||ex?.FocalLength&&Math.abs(ex.FocalLength-steps[phase()].f)>1){
      $('decision').textContent='EXIF отличается от плана. Проверьте ISO, диафрагму и фокусное и повторите пробу.';return
    }
    suggest(jpgHistogram(pixels))
  }else await ocr(id)
 }catch(err){if(id===seq){$('decision').textContent='Не удалось обработать файл. Попробуйте JPEG или PNG и проверьте наличие локальных библиотек.';$('ocr').textContent=String(err)}}
}
