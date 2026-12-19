"""Local editor for a single painting photograph."""
import argparse
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk
from calibration import corners, identity, load_profile, measurement, project, transform, uncertainty_grid
from boundary import preview, rescale, single


def read_image(path):
    if path.suffix.lower()=='.nef':
        from series_bounds import from_bytes
        return from_bytes(path.name,path.read_bytes(),True)
    image = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError('Нужен читаемый NEF, PNG, JPEG или TIFF')
    return image


class Editor:
    def __init__(self, root, image, output, size=None):
        self.root, self.image, self.output = root, image, output
        h, w = image.shape[:2]
        self.limit = np.array([w-1,h-1])
        self.photo = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        saved = load_profile(output, image) if output.exists() else {}
        self.auto = None
        self.score = self.auto_sigma = None
        self.find(size or saved.get('size_mm'))
        self.segment = list(np.array(saved.get('segment_px', []), float))
        self.active = 0
        self.drag = False
        self.points = np.array(saved.get('corners', self.initial()), float)
        root.title('IR Painting Lab  ·  Калибровка  ·  '+output.name)
        root.geometry(f'{min(root.winfo_screenwidth()-40,1380)}x{min(root.winfo_screenheight()-90,900)}')
        panel = ttk.Frame(root, padding=10)
        panel.pack(side='right', fill='y')
        self.canvas = tk.Canvas(root, bg='#14242c', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.fields = []
        self.status = tk.StringVar(value='Загружен профиль' if saved else self.hint())
        ttk.Label(panel, textvariable=self.status, wraplength=295).pack(anchor='w')
        dims = size or saved.get('size_mm', ['', ''])
        errors = saved.get('sigma', [.5,.5,self.auto_sigma or 2,1])
        for name, value in zip(['Ширина, мм','Высота, мм','σ ширины, мм','σ высоты, мм',
                                'σ угла по каждой оси, px','σ точки отрезка, px'], [*dims,*errors]):
            row = ttk.Frame(panel)
            row.pack(fill='x', pady=1)
            ttk.Label(row, text=name).pack(side='left')
            var = tk.StringVar(value=str(value))
            self.fields.append(var)
            ttk.Entry(row, width=10, textvariable=var).pack(side='right')
            var.trace_add('write', lambda *_: self.draw())
        row = ttk.Frame(panel)
        row.pack(fill='x', pady=4)
        ttk.Button(row, text='Автоконтур', command=self.reset).pack(side='left')
        ttk.Button(row, text='Следующий угол A', command=self.rotate).pack(side='left')
        self.measure = tk.BooleanVar()
        tools = ttk.Frame(panel)
        tools.pack(fill='x')
        ttk.Checkbutton(tools, text='Измерить отрезок',
                        variable=self.measure, command=self.mode).pack(side='left')
        ttk.Button(tools, text='Убрать отрезок', command=self.clear).pack(side='right')
        actions = ttk.Frame(panel)
        actions.pack(fill='x')
        ttk.Button(actions, text='Сохранить', command=self.save).pack(side='left')
        ttk.Button(actions, text='Карта погрешности', command=self.map_window).pack(side='right')
        self.result = tk.StringVar()
        ttk.Label(panel, textvariable=self.result, wraplength=290, foreground='#075a68',
                  font=('Segoe UI',10,'bold')).pack(anchor='w', pady=4)
        ttk.Label(panel, text='A — верхний левый угол картины. Далее по часовой стрелке. '
                  'Тяните точки мышью, уточняйте стрелками. Для отрезка выберите две точки. Введите свои σ. '
                  'Оценка не учитывает дисторсию, рельеф и ошибки совмещения.',
                  wraplength=290).pack(anchor='w')
        self.loupe = tk.Canvas(panel, width=280, height=132, highlightthickness=0)
        self.loupe.pack(pady=4)
        self.canvas.bind('<Configure>', self.resize)
        self.canvas.bind('<Button-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.move)
        self.canvas.bind('<ButtonRelease-1>', lambda _: setattr(self, 'drag', False))
        for key, delta in [('Left',(-1,0)),('Right',(1,0)),('Up',(0,-1)),('Down',(0,1))]:
            self.canvas.bind('<'+key+'>', lambda e,d=delta: self.nudge(d))

    def find(self, size):
        gray = preview(self.image)
        result = single(gray,size)
        self.auto = self.score = self.auto_sigma = None
        if result:
            q,self.score,sigma = result
            self.auto = rescale(q,gray.shape,self.image.shape)
            self.auto_sigma = round(sigma*max(self.image.shape[:2])/max(gray.shape),2)

    def hint(self):
        return (f'Поддержка контура {self.score:.2f} / 1. Проверьте углы' if self.auto is not None else
                'Нет надёжного контура. Для фрагмента используйте регистрацию серии')

    def map_window(self):
        try:
            profile = self.profile()
            grid = uncertainty_grid(self.points,profile['size_mm'],profile['sigma'])
        except (ValueError,np.linalg.LinAlgError) as error:
            return messagebox.showerror('Калибровка',str(error))
        win = tk.Toplevel(self.root)
        win.title('Неопределённость координат')
        ttk.Label(win,text='σ положения, мм · от A вправо и вниз по картине · темнее = больше').pack()
        canvas = tk.Canvas(win,width=576,height=342)
        canvas.pack()
        for (j,i),value in np.ndenumerate(grid):
            strength = (value-grid.min())/max(np.ptp(grid),1e-10)
            color = '#%02x%02x%02x'%tuple((np.array([220,245,242])-strength*[194,164,151]).astype(int))
            x,y=i*64,j*38
            canvas.create_rectangle(x,y,x+64,y+38,fill=color,outline='white')
            canvas.create_text(x+32,y+19,text=f'{value:.3g}',fill='white' if strength>.63 else 'black')

    def initial(self):
        if self.auto is not None:
            return self.auto.copy()
        return self.limit * np.array([[.1,.1],[.9,.1],[.9,.9],[.1,.9]])

    def reset(self):
        try:
            size = [float(v.get().replace(',','.')) for v in self.fields[:2]]
        except ValueError:
            size = None
        self.find(size if size and np.isfinite(size).all() and min(size)>0 else None)
        if self.auto_sigma:
            self.fields[4].set(str(self.auto_sigma))
        self.points = self.initial()
        self.status.set(self.hint())
        self.measure.set(False)
        self.mode()

    def rotate(self):
        self.points = np.roll(self.points, -1, axis=0)
        self.measure.set(False)
        self.mode()

    def clear(self):
        self.segment.clear()
        self.mode()

    def mode(self):
        self.active = 0
        self.drag = False
        self.canvas.focus_set()
        self.draw()

    def resize(self, event):
        ratio = min(event.width/self.photo.width, event.height/self.photo.height)
        size = np.maximum(1, np.round(np.array(self.photo.size)*ratio)).astype(int)
        self.scale = size/np.array(self.photo.size)
        self.offset = ([event.width,event.height]-size)/2 + (self.scale-1)/2
        self.preview = ImageTk.PhotoImage(self.photo.resize(tuple(size), Image.Resampling.LANCZOS))
        self.draw()

    def group(self):
        return self.segment if self.measure.get() else self.points

    def press(self, event):
        self.canvas.focus_set()
        group = self.group()
        pos = np.array([event.x,event.y])
        if len(group):
            dist = np.linalg.norm(np.array(group)*self.scale+self.offset-pos, axis=1)
            self.active = int(dist.argmin())
            if min(dist) <= 16:
                self.drag = True
                self.draw()
                return
        if self.measure.get():
            if len(group) == 2:
                group.clear()
            self.active = len(group)
            group.append(np.zeros(2))
            self.drag = True
            self.move(event)

    def move(self, event):
        if self.drag:
            self.group()[self.active] = np.clip(([event.x,event.y]-self.offset)/self.scale,0,self.limit)
            self.draw()

    def nudge(self, delta):
        group = self.group()
        if len(group):
            group[self.active] = np.clip(group[self.active]+delta,0,self.limit)
            self.draw()

    def profile(self):
        values = [float(v.get().replace(',','.')) if v.get().strip() else np.nan for v in self.fields]
        dims, errors = values[:2], values[2:]
        p = corners(self.points, self.image.shape)
        matrix = transform(p, dims)
        if not np.isfinite(errors).all() or min(errors)<0:
            raise ValueError('Укажите неотрицательные σ')
        mid = project(np.linalg.inv(matrix), [np.array(dims)/2])[0]
        axes = project(matrix, [mid,mid+[1,0],mid+[0,1]])
        step = np.linalg.norm(axes[1:]-axes[0],axis=1)
        data = dict(version=1, shape=list(self.image.shape), corners=p.tolist(), size_mm=dims,
                    sigma=errors, pixel_to_mm=matrix.tolist(), center_mm_per_px=step.tolist())
        if len(self.segment)==2:
            if any(cv.pointPolygonTest(p.astype('f'),tuple(pt),False)<0 for pt in self.segment):
                raise ValueError('Отрезок должен лежать внутри картины')
            length, u = measurement(p, dims, self.segment, errors)
            data.update(segment_px=np.array(self.segment).tolist(), length_mm=length, sigma_mm=u)
        return data

    def draw(self):
        if not hasattr(self, 'preview'):
            return
        c = self.canvas
        c.delete('all')
        c.create_image(*np.round(self.offset), anchor='nw', image=self.preview)
        for group, labels, color in [(self.points,'ABCD','#44ffe3'),(self.segment,'12','#ffba43')]:
            if not len(group):
                continue
            xy = np.array(group)*self.scale+self.offset
            if len(group)>1:
                line = np.vstack([xy,xy[0]]) if len(group)==4 else xy
                c.create_line(*line.ravel(),fill=color,width=2)
            for i,(x,y) in enumerate(xy):
                active = group is self.group() and self.active==i
                c.create_oval(x-10,y-10,x+10,y+10,fill='white' if active else color)
                c.create_text(x,y,text=labels[i],fill='black')
        self.loupe.delete('all')
        if len(self.group()):
            x,y = np.rint(self.group()[self.active]).astype(int)
            crop = self.photo.crop((x-35,y-16,x+36,y+17))
            self.zoom = ImageTk.PhotoImage(crop.resize((284,132), Image.Resampling.NEAREST))
            self.loupe.create_image(140,66,image=self.zoom)
            self.loupe.create_line(140,0,140,132,fill='#ff6633')
            self.loupe.create_line(0,66,280,66,fill='#ff6633')
        try:
            data = self.profile()
            x,y = data['center_mm_per_px']
            msg = f'Центр X / Y · {x:.5f} / {y:.5f} мм/px'
            if 'length_mm' in data:
                msg += f"\nОтрезок {data['length_mm']:.3f} мм\nРасчётная σ {data['sigma_mm']:.3f} мм"
            self.result.set(msg)
        except (ValueError,np.linalg.LinAlgError) as error:
            self.result.set(str(error))

    def save(self):
        try:
            data = self.profile()
            if self.output.exists() and not messagebox.askyesno('Подтверждение','Обновить сохранённый профиль?'):
                return
            data['sha256'] = identity(self.image)
            data['position_sigma_mm'] = uncertainty_grid(self.points,data['size_mm'],data['sigma']).tolist()
            self.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
            messagebox.showinfo('Калибровка', 'Профиль сохранён\n'+str(self.output))
        except (ValueError, OSError, np.linalg.LinAlgError) as error:
            messagebox.showerror('Калибровка',str(error))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('image', type=Path)
    cli.add_argument('--mm', type=float, nargs=2, metavar=('WIDTH','HEIGHT'))
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    window = tk.Tk()
    Editor(window, read_image(args.image), args.output or args.image.with_suffix('.calibration.json'), args.mm)
    window.mainloop()
