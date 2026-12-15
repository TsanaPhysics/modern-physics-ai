# turns every chNN-*.py into a Colab-ready notebook in ../notebooks
import glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
BOOK = "ประกอบหนังสือ *ฟิสิกส์ยุคใหม่กับปัญญาประดิษฐ์* ภาค 2 โดย ชีวะ ทัศนา"
INFO = {
 "ch06-planck": ("สเปกตรัมในตัวเลข", "หาอุณหภูมิที่ทำให้สัดส่วนแสงที่ตาเห็นสูงที่สุด"),
 "ch06-learn-t": ("เครื่องหาอุณหภูมิเตา", "เพิ่มความคลาดเคลื่อนจาก 0.02 เป็น 0.2 แล้วดูว่าข้อมูลทดสอบยังแยกวีนกับแพลงก์ออกไหม"),
 "ch07-photons": ("นับโฟตอน", "เปลี่ยน `work` เป็น 4.31 (สังกะสี) แสงใดยังทำให้อิเล็กตรอนหลุดได้"),
 "ch07-learn-h": ("เครื่องที่บอกความไม่แน่ใจ", "เพิ่มข้อมูลจาก 8 เป็น 32 จุด (แก้เลข 8 ให้ครบทุกที่) ค่าหลัง +- ลดลงกี่เท่า"),
 "ch08-dots": ("อิเล็กตรอนทีละตัว", "แทนที่ `cos(5*pi*x)**2` ด้วย `0.5` เพื่อดูจอที่ไม่มีการแทรกสอด"),
 "ch08-learn-lambda": ("เครื่องหาความยาวคลื่นจากจุดบนจอ", "ลดจำนวนจุดจาก 200 เป็น 20 คำตอบยังใกล้ 5.36 ไหม"),
 "ch09-conv": ("คอนโวลูชันด้วยมือ", "ออกแบบ `kernel` ที่ตอบสนองกับริ้วห่างกัน 6 ช่อง"),
 "ch09-cnn": ("โครงข่ายสองแบบ", "เพิ่มตัวอย่างฝึกจาก 400 เป็น 4000 โครงข่ายธรรมดาไล่ทันไหม"),
 "ch09-ceiling": ("เพดานที่ฟิสิกส์ตั้งไว้", "ฝึกด้วยริ้วแคบร่วมด้วย โดยเปลี่ยน `lo=6.0` ใน `make` เป็น 3.0 และเปลี่ยน `linspace(6, 12, 49)` เป็น `linspace(3, 12, 73)` ให้เพดานคิดจากริ้วช่วงเดียวกัน แล้วดูสองบรรทัดสุดท้าย"),
}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
screen = open(os.path.join(here, "screen.py")).read().strip()
for path in sorted(glob.glob(os.path.join(here, "ch0*.py"))):
    name = os.path.basename(path)[:-3]
    title, task = INFO[name]
    src = open(path).read().strip()
    cells = [md(f"# บทที่ {int(name[2:4])} {title}\n{BOOK}")]
    if "from screen import" in src:               # notebooks carry the simulator themselves
        src = "\n".join(l for l in src.split("\n") if not l.startswith("from screen import"))
        cells += [md("ช่องนี้สร้างจอจำลอง ต้องรันก่อน"), code(screen)]
    cells += [code(src), md(f"## ลองเปลี่ยนแล้วสังเกต\n{task}")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    json.dump(nb, open(os.path.join(here, "..", "notebooks", name + ".ipynb"), "w"), ensure_ascii=False, indent=1)
