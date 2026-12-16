from itertools import combinations_with_replacement as pick
Q = {"u": 2/3, "d": -1/3, "s": -1/3}           # electric charge

seen = {(2, 0): "Delta++", (1, 0): "Delta+", (0, 0): "Delta0",
        (-1, 0): "Delta-", (1, -1): "Sigma*+", (0, -1): "Sigma*0",
        (-1, -1): "Sigma*-", (0, -2): "Xi*0", (-1, -2): "Xi*-"}

print("quarks  charge  strangeness  known in 1962")
for trio in pick("uds", 3):
    charge = round(sum(Q[q] for q in trio))
    strange = -trio.count("s")
    print(f"{''.join(trio):6s}{charge:+7d}{strange:12d}     ",
          seen.get((charge, strange), "??? not seen yet"))
