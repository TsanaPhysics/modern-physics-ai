#!/bin/bash
# สร้าง PDF ทั้งสองรุ่นลงโฟลเดอร์ pdf/  (ต้องมี TeX Live และฟอนต์ Sarabun)
# ไฟล์ชั่วคราวอยู่ใน build/ ซึ่งลบทิ้งได้   ใช้:  ./build.sh
set -e
cd "$(dirname "$0")"; ROOT="$PWD"
NAME="$(date +%F)-ฟิสิกส์ยุคใหม่กับปัญญาประดิษฐ์-ภาค2"
mkdir -p build pdf; cd latex
for v in print screen; do
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -silent -outdir="$ROOT/build" "main-$v.tex"
done
cp "$ROOT/build/main-print.pdf" "$ROOT/pdf/$NAME-พิมพ์.pdf"
cp "$ROOT/build/main-screen.pdf" "$ROOT/pdf/$NAME-อ่านบนจอ.pdf"
echo "เสร็จแล้ว ดูใน pdf/"
