# each stage adds 0.5c relative to the last one
step = 0.5
v = 0.0
print("stage  Galileo  Einstein")
for n in range(1, 9):
    v = (v + step) / (1 + v * step)
    print(f"{n:5d} {n * step:8.1f} {v:9.5f}")
