# turns every chNN-*.py into a Colab-ready notebook in ../notebooks
import glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
BOOK = "ประกอบหนังสือ *ฟิสิกส์ยุคใหม่กับปัญญาประดิษฐ์* ภาค 3 โดย ชีวะ ทัศนา"
INFO = {
 "ch10-packet": ("กลุ่มคลื่นที่แผ่ออก", "เปลี่ยนความกว้างเริ่มต้นจาก `0.5**2` เป็น `0.25**2` กลุ่มที่แคบกว่าแผ่ช้าลงหรือเร็วขึ้น"),
 "ch10-learn-step": ("เครื่องเรียนกฎการเดินของคลื่น", "ลดสัญญาณรบกวนจาก 0.02 เป็น 0.002 แล้วดูว่าต้องเดินกี่ก้าวผลรวมจึงเริ่มเพี้ยน"),
 "ch11-levels": ("ระดับพลังงานของบ่อสามแบบ", "เพิ่มบ่อคู่ใน `wells` ด้วยบรรทัด `\"two wells\": np.where((abs(x) > 0.05) & (abs(x) < 0.55), 0, 25.0)` ระดับพลังงานจับเป็นคู่ไหม"),
 "ch11-learn-energy": ("หาระดับพลังงานโดยไม่มีข้อมูล", "เปลี่ยน `U` เป็น `0.5*90.5*x**2` (สปริง) แล้วเทียบกับผลของ ch11-levels"),
 "ch12-alpha": ("ครึ่งชีวิตจากการทะลุ", "เพิ่มพลังงานของทอเรียมจาก 4.08 เป็น 4.58 ครึ่งชีวิตสั้นลงกี่เท่า"),
 "ch12-learn-barrier": ("ย้อนหากำแพงจากกระแส", "ลดความคลาดเคลื่อนจาก 0.05 เป็น 0.01 ช่วงพลังงานแคบดีขึ้นกี่เท่า และไล่ทันช่วงกว้างที่ยังคลาดเคลื่อน 0.05 ไหม"),
 "ch13-lines": ("เส้นสีของไฮโดรเจน", "เปลี่ยน `2**2` เป็น `1**2` และตั้ง `AIR = 1` เพื่อหาเส้นชุดไลมันในสุญญากาศ (คอลัมน์ measured ใช้เทียบไม่ได้แล้ว)"),
 "ch13-xray": ("เครื่องของโมสลีย์", "ใส่ 22.163 ซึ่งเป็นเงิน แล้วลองเลขของคุณเอง"),
 "ch13-learn-lamps": ("เครื่องอ่านธาตุในหลอดไฟ", "เปลี่ยน `blur=2.0` เป็น 6.0 เหมือนใช้เครื่องวัดที่หยาบลง ธาตุใดเสียมากที่สุด"),
 "ch14-walk": ("นักเดินสุ่มในไฮโดรเจน", "ลองค่า `a` เป็น 0.9 และ 1.1 พลังงานแทบไม่เปลี่ยน แต่ความกระจายบอกอะไร"),
 "ch14-helium": ("โครงข่ายแก้อะตอมฮีเลียม", "ทำไอออน H- โดยเปลี่ยน `-2*(a + b)` เป็น `-(a + b)` และ `- 2/a - 2/b` เป็น `- 1/a - 1/b` พลังงานต่ำกว่า -13.61 ของไฮโดรเจนเปล่าไหม"),
}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
for path in sorted(glob.glob(os.path.join(here, "ch1*.py"))):
    name = os.path.basename(path)[:-3]
    title, task = INFO[name]
    src = open(path).read().strip()
    cells = [md(f"# บทที่ {int(name[2:4])} {title}\n{BOOK}")]
    cells += [code(src), md(f"## ลองเปลี่ยนแล้วสังเกต\n{task}")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    json.dump(nb, open(os.path.join(here, "..", "notebooks", name + ".ipynb"), "w"), ensure_ascii=False, indent=1)
