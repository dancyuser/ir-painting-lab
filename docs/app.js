const $=id=>document.getElementById(id),round=Math.round
let saved={}
try{saved=JSON.parse(localStorage.irLab||'{}')}catch{}
const inputs=[...$('setup').querySelectorAll('input,select')]
for(let el of inputs)if(saved.cfg?.[el.id]!=null)el.value=saved.cfg[el.id]
let pos=saved.pos||0,book=saved.book||{},steps=[],G,tab=0
function persist(){
 try{localStorage.irLab=JSON.stringify({cfg:Object.fromEntries(inputs.map(x=>[x.id,x.value])),pos,book})}
 catch{$('online').textContent='Без сохранения'}
}
function calculate(){
 const n=id=>+$(id).value
 let w=n('width'),h=n('height'),f=n('lens'),z=n('level'),a=n('ap'),portrait=h>w
 const sx=portrait?15.4:23.2,sy=portrait?23.2:15.4
 const k=Math.max(w*10/sx,h*10/sy)/(1-n('margin')*.02)
 const dist=Math.max(40,Math.ceil(f*(2+k+1/k)/10))
 const r=n('reach')||Math.ceil(Math.hypot(w,h)*1.8)
 const angle=n('angle')||($('finish').selectedIndex>=2?55:45)
 G={w,h,f,z,a,dist,r,angle,portrait}
 const problems=[]
 if(dist>n('depth'))problems.push('Камера не помещается. Выберите меньшее фокусное или увеличьте глубину.')
 if(z<h/2)problems.push('Нижний край окажется ниже пола. Поднимите центр.')
 if(w>n('room')||r*Math.sin(75*Math.PI/180)*2>n('room'))problems.push('Проверьте ширину для скользящего света. Если места мало, пропустите эти два шага.')
 if(2*r*Math.sin(angle*Math.PI/180)>n('room')||r*Math.cos(angle*Math.PI/180)>n('depth'))problems.push('Для основных ламп мало места. Измените расстояние или угол.')
 if(r<Math.hypot(w,h))problems.push('Лампы близко. Проверьте равномерность на светлой мишени.')
 $('warn').textContent=problems.join(' ')
 $('distance').textContent=dist+' см до матрицы'
 $('summary').textContent=f+' мм · '+(portrait?'вертикально':'горизонтально')+' · ось на высоте '+z+' см. Оставьте место за штативом.'
 $('material').innerHTML='<h2>Перед первым кадром</h2><p>'+[
 'Проверьте блеск и рельеф холста в боковом свете.',
 'Следите за изгибом основы и резкостью в углах.',
 'Не прижимайте и не выравнивайте поверхность механически.',
 'Минимизируйте время освещения и снимайте без контакта с листом.',
 'Начните с короткой пробы. Свойства материалов по снимку заранее неизвестны.'
 ][$('medium').selectedIndex]+' '+['Проверьте блики на лаке.','Проверьте яркость четырёх углов.','Если есть блики, увеличьте угол обеих ламп на 5°.','Проверьте отражение камеры в стекле. Затемните пространство за камерой.'][$('finish').selectedIndex]+'</p>Материал влияет на проверку света. Дистанцию определяют размер и кадрирование.'
 const t=nearest(1/6*(a/5.6)**2*(r/112)**2)
 steps=[]
 function add(name,light,action,shots,idx=t,extra={}){
   steps.push({name,light,action,shots,idx:Math.min(40,idx),f,x:0,y:0,angle,...extra})
 }
 add('Установка','off','Разметьте центр. Плоскость матрицы параллельна картине. Проверьте все углы, вертикали и поля в Live View. Зажмите штатив.',0)
 add('Цветной эталон','off','Без фильтра, с ровным видимым светом. Баланс белого по серой карте. Подберите выдержку по экспонометру, уберите карту и снимите картину. Сохраните положение камеры.',2,nearest(1/30))
 add('Проба с двумя лампами','both','Поставьте 850R, погасите видимый свет. Обе лампы на одинаковой мощности. Заново наведите резкость в ИК по увеличению Live View. Подберите выдержку по RGB.',1)
 add('Общий план','both','Снимите три повтора, затем страховочный кадр на ⅔ ступени короче. Проверьте отсутствие смаза.',4,t,{base:2})
 add('Только левая','L','Правую выключите. Протестируйте яркость. Сохраните одинаковую экспозицию для парного кадра.',3,t+3)
 add('Только правая','R','Поменяйте активную лампу. Если появились пересветы, сократите выдержку и переснимите обе стороны.',3,t+3,{base:4})
 add('Скользящий слева','L','Передвиньте левую ближе к плоскости картины. Проверьте рельеф, тени рамы и яркие участки.',2,t+5,{angle:75})
 add('Скользящий справа','R','Зеркально поставьте правую. Для сравнения сохраните выдержку левого кадра.',2,t+5,{angle:75,base:6})
 add('Ровное поле','both','Верните симметричный свет. Снимите равномерную матовую нейтральную мишень в той же плоскости без контакта с картиной. Не допускайте пересвета. Если мишени нет, пропустите.',2,t,{base:2})
 add('Тёмный кадр','off','Закройте объектив крышкой. Сохраните выдержку общего плана, ISO и диафрагму. При необходимости повторите для других выдержек.',2,t,{base:2})
 // Tile shifts are along the surface. Keep the camera parallel.
 const F=85, D=Math.max(40,dist),q=D*10/F-2
 const m=(q+Math.sqrt(q*q-4))/2
 const axis=(len,sensor)=>{
   const span=sensor*m/10*.94,count=Math.max(1,Math.ceil((len/span-.3)/.7))
   return Array.from({length:count},(_,j)=>count===1?0:Math.round((len-span)*(j/(count-1)-.5)*10)/10)
 }
 const xs=axis(w,sx),ys=axis(h,sy).reverse()
 for(let y of ys)for(let x of xs)add('85 мм · участок '+(steps.length-9)+' / '+xs.length*ys.length,'both','Снимите крышку, верните фильтр и обе лампы. Перемещайте камеру параллельно картине, без поворота. Проверьте фокус после зумирования и перекрытие соседних полей около 30% или больше.',3,t,{f:85,x,y,base:steps.length===10?2:10})
 pos=Math.min(pos,steps.length-1)
 $('phase').innerHTML=steps.map((s,i)=>i&&i!==9?'<option value="'+i+'">'+s.name+'</option>':'').join('')
 $('scheme').innerHTML=diagram(steps[2],$('view').selectedIndex)
 $('coords').innerHTML=placement(steps[2])
 render()
}
function lamp(s){
 let theta=s.angle*Math.PI/180
 return [round(G.r*Math.sin(theta)),round(G.r*Math.cos(theta))]
}
function placement(s){
 const [x,y]=lamp(s),side=s.light==='L'?'Слева':s.light==='R'?'Справа':'Слева и справа'
 return '<p><b>Камера</b> · '+G.dist+' см от картины, высота '+Math.round((G.z+s.y)*10)/10+' см, '+(s.x?Math.abs(s.x)+' см '+(s.x<0?'левее':'правее')+' центра':'по центру ширины')+'.</p><p><b>Лампы</b> · '+(s.light==='off'?'выключены':side+' от центра по горизонтали '+x+' см, от плоскости вперёд '+y+' см, высота '+G.z+' см. Направьте на центр. По лучу '+G.r+' см, угол '+s.angle+'° от оси камеры.')+'</p>'
}
function diagram(s,v){
 const [x,y]=lamp(s),on=s.light!=='off',front=v===1,side=v===2
 const scale=Math.min(215/Math.max(G.w/2,x,1),215/Math.max(G.dist,y,G.h,1))
 const cx=280,cy=front?161:side?Math.max(52,G.h*scale/2+25):46
 const P=(a,b,c)=>[cx+scale*(side?b:a),cy+scale*(front||side?-c:b)]
 const line=(a,b,col,dash='')=>'<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+col+'" stroke-width="2" stroke-dasharray="'+dash+'"/>'
 const label=(p,t,c='#153941')=>'<text x="'+p[0]+'" y="'+p[1]+'" text-anchor="middle" font-size="16" font-weight="600" fill="'+c+'">'+t+'</text>'
 let mid=P(0,0,0),cam=P(s.x,G.dist,s.y)
 let body='<rect x="'+(cx-(side?3:G.w*scale/2))+'" y="'+(cy-(front||side?G.h*scale/2:3))+'" width="'+(side?6:G.w*scale)+'" height="'+(front||side?G.h*scale:6)+'" fill="#90ada6" stroke="#25444b"/>'
 body+=label([cx,front?23:side?cy-G.h*scale/2-6:26],G.w+' × '+G.h+' см')
 if(!front)body+=line(cam,P(s.x,0,s.y),'#274d58','5 4')
 for(let sign of [-1,1]){
   if(side&&sign===-1)continue
   let p=P(x*sign,y,0),lit=on&&(side||s.light==='both'||s.light===(sign<0?'L':'R')),c=lit?'#c04c20':'#889597'
   if(lit)body+=line(mid,p,c,'5 3')
   body+='<circle cx="'+p[0]+'" cy="'+p[1]+'" r="11" fill="'+c+'"/>'
   body+=label([p[0],p[1]-(side?25:18)],(side?'Свет':sign<0?'Л':'П')+(lit?' · '+(front?x:side?y:G.r)+' см':' выкл.'),c)
 }
 body+='<rect x="'+(cam[0]-15)+'" y="'+(cam[1]-10)+'" width="30" height="20" rx="5" fill="#123746"/><circle cx="'+cam[0]+'" cy="'+cam[1]+'" r="6" fill="#f9f4e5"/>'
 body+=label([Math.min(cam[0],475),cam[1]+33],front?'Камера':G.dist+' см')
 return '<svg viewBox="0 0 560 '+(side?Math.max(170,cy+G.h*scale/2+48):316)+'" role="img" aria-label="Проекция расположения оборудования"><defs><pattern id="grid'+v+'" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0 H0 V20" fill="none" stroke="#dae5de"/></pattern></defs><rect width="100%" height="100%" fill="url(#grid'+v+')"/>'+body+'</svg>'
}
function record(i){return book[i]??=( {log:[]} )}
function exposure(i){
 let r=record(i),s=steps[i]
 if(r.lock!=null||r.current!=null)return r.lock??r.current
 if(s.base!=null)return exposure(s.base)
 if((i===4||i===6)&&record(2).lock!=null)return Math.min(times.length-1,record(2).lock+(i===4?3:5))
 return s.idx
}
function settings(i){
 let s=steps[i]
 return '<div class="params">M　·　'+s.f+' мм　·　f/'+G.a+'　·　ISO 100'+(i?'　·　'+fmt(times[exposure(i)])+' с':'')+'</div><p>NEF + JPEG Fine · VR выкл. · MF · таймер 2 с · авто-ISO выкл. '+(i>=2?'850R · фиксированный ББ «Солнце» · D-Lighting выкл.':'Без ИК-фильтра.')+'</p>'
}
function render(){
 const s=steps[pos],r=record(pos)
 $('progress').textContent=steps.filter((_,i)=>record(i).done).length+' / '+steps.length
 $('list').innerHTML=steps.map((s,i)=>'<button class="'+(pos===i?'on':'')+'" data-pos="'+i+'">'+(record(i).done?'✓':i+1)+'　'+s.name+'</button>').join('')
 $('step').innerHTML='<small>ШАГ '+(pos+1)+' / '+steps.length+'　·　'+s.shots+' КАДР.</small><h2>'+s.name+'</h2>'+settings(pos)+'<p>'+s.action+'</p>'+(pos&&pos!==9?'<button class="cta" id="check">Проверить гистограмму →</button><p>'+(r.lock!=null?'Выдержка закреплена':'Проверьте выдержку на пробе')+'</p>':'')
 $('drawing').innerHTML=diagram(s,$('projection').selectedIndex)
 $('placement').innerHTML=placement(s)
 $('prev').disabled=pos===0
 $('next').textContent=pos===steps.length-1?'Завершить серию':'Готово, далее →'
 $('files').value=r.files||''
 persist()
}
function go(n){
 if(n&&!$('setup').reportValidity())return
 tab=n
 ;['prep','walk','meter'].forEach((id,i)=>$(id).hidden=i!==n)
 document.querySelectorAll('nav button').forEach((b,i)=>b.classList.toggle('on',i===n))
 if(n===2){$('phase').value=pos&&pos!==9?pos:2;resetTrial()}
 if(n===1)render()
 window.scrollTo(0,0)
}
document.addEventListener('click',e=>{
 let b=e.target
 if(b.dataset.tab!=null)go(+b.dataset.tab)
 if(b.dataset.pos!=null){pos=+b.dataset.pos;go(1)}
 if(b.id==='check')go(2)
})
$('prev').onclick=()=>{pos--;go(1)}
$('next').onclick=()=>{record(pos).done=true;if(pos<steps.length-1)pos++;else alert('Этапы отмечены. Проверьте пропуски в списке и скачайте журнал.');go(1)}
$('files').oninput=e=>{record(pos).files=e.target.value;persist()}
$('clear').onclick=()=>{if(confirm('Очистить отметки и историю этой серии?')){book={};pos=0;render()}}
$('view').onchange=()=>{$('scheme').innerHTML=diagram(steps[2],$('view').selectedIndex)}
$('projection').onchange=render
$('setup').onsubmit=e=>e.preventDefault()
$('setup').onchange=e=>{
 if(!$('setup').reportValidity())return
 if(Object.values(book).some(r=>r.done||r.files||r.log.length)&&!confirm('Изменение схемы начнёт новую серию. Предыдущий журнал будет очищен. Продолжить?')){
   e.target.value=JSON.parse(localStorage.irLab).cfg[e.target.id];return
 }
 book={};pos=0;calculate()
}
$('download').onclick=()=>{
 const blob=new Blob([JSON.stringify({geometry:G,medium:$('medium').value,finish:$('finish').value,steps:steps.map((s,i)=>({...s,...record(i),seconds:times[exposure(i)],lampXY:lamp(s)}))},null,2)],{type:'application/json'})
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ir-session.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
$('print').onclick=()=>{
 $('paper').innerHTML='<h2>Nikon D3200 · '+G.w+' × '+G.h+' см · ISO 100 · f/'+G.a+'</h2>'+diagram(steps[2],0)+steps.map((s,i)=>'<div><b>□ '+(i+1)+'. '+s.name+' · '+s.f+' мм · '+fmt(times[exposure(i)])+' с · ×'+s.shots+'</b>'+placement(s)+'<p>'+s.action+'</p></div>').join('')
 print()
}
calculate();go(0)
if('serviceWorker' in navigator&&location.protocol!=='file:')navigator.serviceWorker.register('./sw.js').then(()=>navigator.serviceWorker.ready).then(()=>{$('online').textContent='Доступно офлайн'}).catch(()=>{$('online').textContent='Без офлайн-кеша'})
