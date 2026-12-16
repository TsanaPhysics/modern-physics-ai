# turns every chNN-*.py into a Colab-ready notebook in ../notebooks
import glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
BOOK = "ประกอบหนังสือ *ฟิสิกส์ยุคใหม่กับปัญญาประดิษฐ์* ภาค 6 โดย ชีวะ ทัศนา"
INFO = {
 "ch25-hubble": ("วัดการขยายด้วยข้อมูลจริง", "เปลี่ยน 0.08 เป็น 0.5 ค่า H ลดลงเท่าไร ทำไมเส้นตรงจึงใช้ไม่ได้กับของไกล"),
 "ch25-learn-formula": ("สองหมื่นสูตร", "เปลี่ยน `z < 0.8` เป็น `z < 0.1` เครื่องยังเลือกสูตรเดิมไหม"),
 "ch26-firas": ("วัดไข้เอกภพ", "ในสูตร `glow` เปลี่ยน `f**3` เป็น `f**2.99` ความผิดรวมโตขึ้นกี่เท่า"),
 "ch26-learn-helium": ("ถามหกสิบครั้ง ตอบได้ล้านครั้ง", "เปลี่ยน `[5., 10.]` เป็น `[12., 10.]` ตัวแทนตอบที่สิบชนิดถูกขึ้นไหม"),
 "ch27-worlds": ("ให้ข้อมูลเลือกเอกภพ", "ลองสสาร 0.3 กับ Lambda 0.9 ซูเปอร์โนวายอมรับที่ว่างโค้งได้แค่ไหน"),
 "ch27-learn-freedom": ("สอบด้วยข้อมูลที่ซ่อนไว้", "เปลี่ยน `manual_seed(7)` เป็นเลขอื่น ลำดับของสามแบบเปลี่ยนไหม"),
 "ch28-simulate": ("เรียนจากเอกภพจำลอง", "ฝึกด้วยเอกภพ 2,000 แห่ง โดยเปลี่ยน `train()` เป็น `train(n=2000)` คำตอบจริงอยู่ในช่วงกี่เปอร์เซ็นต์"),
 "ch28-mismatch": ("ฝึกในโลกสะอาด ใช้ในโลกจริง", "เปลี่ยน `size * z` เป็น `size * z**2` เครื่อง `wise` ยังช่วยได้ไหม"),
}
WEB = "https://raw.githubusercontent.com/TsanaPhysics/modern-physics-ai/main/part6/code/"
SN = "supernovae.csv"
NEEDS = {"ch25-hubble": [SN], "ch25-learn-formula": [SN], "ch26-firas": ["firas.csv"], "ch27-worlds": [SN],
         "ch27-learn-freedom": [SN, "bao.csv"], "ch28-simulate": [SN], "ch28-mismatch": [SN, "ch28-simulate.py"]}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
for path in sorted(glob.glob(os.path.join(here, "ch2[5-8]*.py"))):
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
