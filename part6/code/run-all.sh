#!/bin/bash
# รันโค้ดทุกไฟล์ เก็บผลลัพธ์ที่หนังสือใช้ แล้วสร้างข้อมูลกราฟและสมุดโค้ดใหม่
# ใช้ Python ตัวอื่นได้ เช่น  PYTHON=~/venv/bin/python ./run-all.sh   (ต้องมี numpy และ torch)
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
for f in ch2[5-8]*.py; do echo "run $f"; "$PY" "$f" > "output/${f%.py}.txt"; done
"$PY" make-figures.py
"$PY" make-notebooks.py
rm -rf __pycache__
