import math

# swim there and back: along the river / across it
L, c = 100.0, 5.0      # m, m/s (swimmer)
print("u (m/s)  along (s)  across (s)  ratio")
for u in (0.0, 1.0, 2.0, 3.0, 4.0, 4.9):
    along = L / (c + u) + L / (c - u)
    across = 2 * L / math.sqrt(c**2 - u**2)
    row = f"{u:7.1f} {along:10.1f} {across:11.1f}"
    print(row, f"{along / across:6.2f}")
