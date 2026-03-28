from importlib.util import source_hash

from ultralytics import YOLO
import cv2
from PIL import Image, ImageTk
import tkinter as tk
import time
import tkinter.ttk as ttk
def load_model() -> YOLO:
    return YOLO(r"D:\Downloads\exp.onnx")
def load_img(path:str) -> Image.Image: return cv2.imread(path)
def find_thing_with_id(model: YOLO, img: Image.Image, id: str) -> list[list[tuple[int]]]:
    final_list = []
    results = model.predict(source=img)
    for result in results:
        if result.boxes != None:
            for box in result.boxes:
                if model.names[int(box.cls)] == id:
                    x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                    final_list.append([(x1, y1), (x2, y2)])
    return final_list
model = load_model()
translation = {
    "插头": "charger",
    "耳机": "headphone",
    "智能手机": "smart_phone",
    "智能手表": "smart_watch",
    "Charger": "charger",
    "Headphone": "headphone",
    "Smart Phone": "smart_phone",
    "Smart Watch": "smart_watch",
}
capture = cv2.VideoCapture(0)
win = tk.Tk()
win.geometry("500x700")
win.title("MemAid v1.0.0")
win.resizable(False, False)
tk.Label(win, text="MemAid v1.0.0", font=("微软雅黑", 30)).place(x=250, y=30, anchor="center")
entry = ttk.Entry(win, width=20, font=("微软雅黑", 20))
entry.place(x=250, y=100, anchor="center")
namelist = model.names.values()
updated = True
# source = cv2.imread(r"E:\My First Project-Folder- Original - Auto Label.coco\train\001_01_png.rf.vvstqEe5YHOtWk0DbYJO.png")
ret, source = capture.read()
source = cv2.flip(source, 1)
photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB)).resize((500, 500)))
tk.Label(win, image=photo).place(x=0, y=700, anchor="sw")
while True:
    ret, source = capture.read()
    source = cv2.flip(source, 1)
    cv2.waitKey(50)
    try:
        id = translation[entry.get()]
    except:
        id = ""
    if id in namelist:
        # source = cv2.imread(r"E:\My First Project-Folder- Original - Auto Label.coco\train\001_01_png.rf.vvstqEe5YHOtWk0DbYJO.png")
        new = find_thing_with_id(model, source, id)
        for i in new:
            cv2.rectangle(source,i[0], i[1],(0,255,0), 2)
        # photo = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
        # photo = photo.resize((500, int(500/photo.width*photo.height)))
        # photo = ImageTk.PhotoImage(photo)
        # tk.Label(win, image=photo).place(x=0, y=700, anchor="sw")
    photo = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
    photo = photo.resize((500, int(500/photo.width*photo.height)))
    photo = ImageTk.PhotoImage(photo)
    tk.Label(win, image=photo).place(x=0, y=700, anchor="sw")
    win.update()