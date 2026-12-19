"""Pack the static guide into a local HTML file including OCR worker and data."""
import base64
from pathlib import Path

site = Path(__file__).parent / 'docs'
def read(name):
    return (site/name).read_text(encoding='utf-8')

def encoded(name):
    return base64.b64encode((site/'vendor'/name).read_bytes()).decode()

html = read('index.html').replace('<link rel="stylesheet" href="style.css">',
                                  '<style>'+read('style.css')+'</style>')
for name in ['vendor/tesseract.min.js','vendor/lite.umd.js','light.js','app.js','meter.js']:
    content = read(name)
    if name=='meter.js':
        content = """
function unpack(raw){return Uint8Array.from(atob(raw),c=>c.charCodeAt(0))}
function workerBlob(core,raw){return URL.createObjectURL(new Blob([unpack(core),'\\n;\\n',unpack(raw)],{type:'application/javascript'}))}
const engine={
 workerPath:workerBlob('%s','%s'),corePath:'embedded.js',cacheMethod:'none',workerBlobURL:false
}
const languages=[{code:'eng',data:unpack('%s')}]
""" % (encoded('tesseract-core-lstm.wasm.js'),encoded('worker.min.js'),encoded('eng.traineddata.gz')) + content
        start=content.index('await Tesseract.createWorker(')
        content=content[:start]+'await Tesseract.createWorker(languages,1,engine)'+content[content.index(chr(10),start):]
    html=html.replace(f'<script src="{name}"></script>','<script>'+content.replace('</script','<\\/script')+'</script>')
dest=site.parent/'private'/'IR-Nikon.html'
dest.parent.mkdir(exist_ok=True)
dest.write_text(html,encoding='utf-8')
print(dest)
