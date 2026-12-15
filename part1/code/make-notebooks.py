# turns every chNN-*.py into a Colab-ready notebook in ../notebooks
import glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
BOOK = "ประกอบหนังสือ *ฟิสิกส์ยุคใหม่กับปัญญาประดิษฐ์* ภาค 1 โดย ชีวะ ทัศนา"
INFO = {
 "ch01-race": ("แข่งว่ายน้ำหลายรอบ", "จะเกิดอะไรขึ้นถ้าให้น้ำไหลเร็วกว่าที่ว่ายได้"),
 "ch01-learn-u": ("เครื่องหาความเร็วรถไฟ", "เปลี่ยน `rate` เป็น 0.9, 1.0 และ 1.1 (ดูแบบฝึกหัดข้อ 11)"),
 "ch02-muon": ("มิวออนหนึ่งล้านตัว", "เปลี่ยนความสูงเป็น 15,000 เมตร แล้วหาว่าต้องเร็วแค่ไหนจึงจะเหลือเกินครึ่ง"),
 "ch02-learn-gamma": ("เครื่องหาตัวประกอบเวลายืด", "ลดจำนวนมิวออนจาก 10000 เป็น 100 (แก้สองที่) แล้วเปลี่ยน `rate` เป็น 20"),
 "ch03-boost": ("จรวดแปดท่อน", "เปลี่ยน `step` เป็น 0.9 ต้องใช้กี่ท่อนจึงเกิน 0.999c แล้วลอง 0.0001 โดยเพิ่มทศนิยมที่พิมพ์"),
 "ch03-neuron": ("นิวรอนตัวเดียวเรียนบวกความเร็ว", "เพิ่ม `steps` เป็น 50000 แบบที่ป้อนความเร็วดีขึ้นไหม"),
 "ch04-lhc": ("โปรตอนห้าด่านที่เซิร์น", "เปลี่ยน `m` เป็น 0.000511 เพื่อดูอิเล็กตรอนที่พลังงานเท่ากัน"),
 "ch04-classify": ("เครื่องแยกอนุภาค", "แก้ความคลาดเคลื่อนของเวลาใน `make` จาก 0.01 เป็น 0.03 แบบไหนแย่ลงมากกว่า"),
 "ch05-deep": ("โครงข่ายลึกแยกอนุภาค", "ตัด `nn.Tanh()` ออกทั้งสองตัว ความแม่นยำกลับไปใกล้แบบเส้นตรงไหม"),
 "ch05-extrapolate": ("ถามเครื่องนอกห้องเรียน", "ขยายช่วงฝึกเป็น 0.98 แล้วลองให้เครื่องเรียน `1/gamma**2` แทน"),
 "ch05-pinn": ("ฟิสิกส์ในฟังก์ชันสูญเสีย", "เปลี่ยน `life` เฉพาะในบรรทัด `J = J + ...` เป็น 2.20 แล้วพิมพ์ค่า J ตอนจบ"),
}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
particles = open(os.path.join(here, "particles.py")).read().strip()
for path in sorted(glob.glob(os.path.join(here, "ch0*.py"))):
    name = os.path.basename(path)[:-3]
    title, task = INFO[name]
    src = open(path).read().strip()
    cells = [md(f"# บทที่ {int(name[2:4])} {title}\n{BOOK}")]
    if "from particles import make\n" in src:      # notebooks carry the simulator themselves
        src = src.replace("from particles import make\n", "")
        cells += [md("ช่องนี้สร้างอนุภาคจำลอง ต้องรันก่อน"), code(particles)]
    cells += [code(src), md(f"## ลองเปลี่ยนแล้วสังเกต\n{task}")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    json.dump(nb, open(os.path.join(here, "..", "notebooks", name + ".ipynb"), "w"), ensure_ascii=False, indent=1)
