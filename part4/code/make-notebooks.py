# turns every chNN-*.py into a Colab-ready notebook in ../notebooks
import glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
BOOK = "ประกอบหนังสือ *ฟิสิกส์ยุคใหม่กับปัญญาประดิษฐ์* ภาค 4 โดย ชีวะ ทัศนา"
INFO = {
 "ch15-drop": ("ห้าตัวเลขของหยดของเหลว", "ตัดพจน์จับคู่ออก โดยลบ `, even/A**0.5` และลบ `\"pairs\"` ค่าพลาดเพิ่มขึ้นมากไหม"),
 "ch15-learn-rest": ("เครื่องเรียนส่วนที่สูตรพลาด", "ในบรรทัด `heavy` เปลี่ยน `Z >= 90` เป็น `Z >= 80` เพื่อซ่อนตะกั่วและเพื่อนบ้าน (ป้ายในตารางยังพิมพ์ 90) สูตรรวมกับเครื่องยังชนะสูตรเปล่าไหม"),
 "ch16-decay": ("อะตอมทอยลูกเต๋า", "เปลี่ยนเลขใน `default_rng` แล้วรันใหม่หลายครั้ง แถวของ 100 อะตอมแกว่งแค่ไหน แถวของหมื่นอะตอมล่ะ"),
 "ch16-learn-age": ("เครื่องหาอายุที่บอกบวกลบ", "เปลี่ยนการปนเปื้อนจาก `young=0.01` เป็น 0.001 ช่วงยังใช้ได้ถึงอายุเท่าไร"),
 "ch17-energy": ("พลังงานของปฏิกิริยา", "เพิ่ม `\"C-12 + C-12 -> Mg-24\": (2*[(6, 6)], [(12, 12)])` ได้พลังงานไหม"),
 "ch17-learn-control": ("เครื่องคุมพลาสมา", "เพิ่มแรงขดลวด `PUSH` เป็น 1000 ขอบเขตที่คุมได้ขยับไปที่เท่าไร (เพิ่มเลข 7.0 กับ 9.0 ในรายการระยะด้วย)"),
 "ch18-sunlight": ("เพดานของเซลล์สุริยะ", "เปลี่ยน `flux(5772)` เป็น `flux(3000)` แล้วดูคอลัมน์ไฟฟ้า ช่องว่างแบบไหนดีที่สุดสำหรับดาวแคระแดง"),
 "ch18-learn-next": ("เครื่องเลือกการทดลองถัดไป", "เปลี่ยน `2*doubt` เป็น `0*doubt` เครื่องที่ไม่เคยสงสัยชนะการสุ่มไหมเมื่อทดลอง 40 ครั้ง"),
 "ch19-magic": ("หาเลขมหัศจรรย์จากข้อมูล", "เปลี่ยน `smooth=3.0` เป็น 0.3 แล้วเป็น 30 ยอดใดอยู่ครบทุกครั้ง"),
 "ch19-shuffle": ("สลับป้ายแล้วถามใหม่", "เปลี่ยน `0.5` ใน `half` เป็น 0.8 ให้ฝึกจากข้อมูลมากขึ้น สองแถวแยกกันชัดขึ้นไหม"),
}
WEB = "https://raw.githubusercontent.com/TsanaPhysics/modern-physics-ai/main/part4/code/"
NEEDS = {"ch15-drop": ["nuclei.csv"], "ch15-learn-rest": ["nuclei.csv"], "ch17-energy": ["nuclei.csv"],
         "ch18-learn-next": ["ch18-sunlight.py"], "ch19-magic": ["nuclei.csv"],
         "ch19-shuffle": ["nuclei.csv", "ch19-magic.py"]}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
for path in sorted(glob.glob(os.path.join(here, "ch1[5-9]*.py"))):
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
