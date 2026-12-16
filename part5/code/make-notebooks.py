# turns every chNN-*.py into a Colab-ready notebook in ../notebooks
import glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
BOOK = "ประกอบหนังสือ *ฟิสิกส์ยุคใหม่กับปัญญาประดิษฐ์* ภาค 5 โดย ชีวะ ทัศนา"
INFO = {
 "ch20-quarks": ("นับแบบที่ประกอบได้", "เปลี่ยน `\"uds\"` เป็น `\"udsc\"` และเพิ่ม `\"c\": 2/3` ใน `Q` จะมีทั้งหมดกี่แบบ"),
 "ch20-learn-laws": ("เครื่องที่อ่านรายการปฏิกิริยา", "ลบ `Lambda > p pi-; ` ออกจาก `WEAK` จำนวนกฎที่พบเปลี่ยนไหม แล้วถ้าลบ `K0 > pi+ pi-; ` กับ `Xi- > Lambda pi-; ` ด้วยล่ะ"),
 "ch21-higgs-field": ("กลิ้งลงจากยอด", "เปลี่ยน 0.001 เป็นเลขที่เล็กลงอีกล้านเท่า จุดจบเปลี่ยนไหม แล้วจำนวนก้าวล่ะ"),
 "ch21-learn-symmetry": ("ดิบกับไม่แปรเปลี่ยน", "ใน `train` เปลี่ยน `events(n)` เป็น `events(n, True)` ให้เครื่องเห็นการชนที่กำลังเคลื่อนที่ด้วย ช่องไหนของตารางดีขึ้น ช่องไหนแย่ลง"),
 "ch22-mass": ("ชั่งอนุภาคจากข้อมูลจริง", "เพิ่มช่วง 3.6 ถึง 3.8 ในรายการ จะพบอนุภาคที่หนักกว่าเจไซเล็กน้อย"),
 "ch22-learn-higgs": ("เลื่อนเกณฑ์หาฮิกส์", "เปลี่ยน `0.05*b` เป็น `0.01*b` เมื่อรู้พื้นหลังดีขึ้นห้าเท่า เกณฑ์ไหนดีที่สุด"),
 "ch23-oscillate": ("เดินออกห่างจากเครื่องปฏิกรณ์", "ตั้ง `D21 = 0` แล้วดูแถว 52.5 กิโลเมตร"),
 "ch23-learn-angle": ("หนึ่งตัวเลขหรือเก้าสิบช่อง", "เปลี่ยนมุมจริง `33.6` เป็น 45 ยังมีคำตอบสองตัวไหม"),
 "ch24-scan": ("เครื่องล่ายอด", "ลด `limit=5` เป็น 3 รายชื่อยาวขึ้นเท่าไร ตัวที่เพิ่มมาน่าเชื่อไหม"),
 "ch24-no-label": ("ช่วงที่มีของกับช่วงที่ว่าง", "เปลี่ยนช่วงว่าง 13.5 ถึง 14.5 เป็นช่วงอื่นที่ไม่มีอนุภาค ชุด `safe` ยังเงียบไหม"),
}
WEB = "https://raw.githubusercontent.com/TsanaPhysics/modern-physics-ai/main/part5/code/"
NEEDS = {"ch22-mass": ["cms-dimuon.csv.gz"], "ch22-learn-higgs": ["atlas-higgs.csv.gz"],
         "ch24-scan": ["cms-dimuon.csv.gz"], "ch24-no-label": ["cms-dimuon.csv.gz"]}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
for path in sorted(glob.glob(os.path.join(here, "ch2[0-4]*.py"))):
    name = os.path.basename(path)[:-3]
    title, task = INFO[name]
    src = open(path).read().strip()
    cells = [md(f"# บทที่ {int(name[2:4])} {title}\n{BOOK}")]
    if name in NEEDS:                  # files that this notebook reads
        cells += [md("ช่องแรกดาวน์โหลดไฟล์ที่ต้องใช้ ถ้ายังไม่มี"),
                  code(f"import os, urllib.request\nfor f in {NEEDS[name]}:\n    if not os.path.exists(f):\n"
                       f"        urllib.request.urlretrieve(\"{WEB}\" + f, f)")]
    cells += [code(src), md(f"## ลองเปลี่ยนแล้วสังเกต\n{task}")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    json.dump(nb, open(os.path.join(here, "..", "notebooks", name + ".ipynb"), "w"), ensure_ascii=False, indent=1)
