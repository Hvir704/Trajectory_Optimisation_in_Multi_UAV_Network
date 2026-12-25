"""Numbers of stations_v1.tex that no report file holds: distinct band maps (slices interchangeable) for S = 12, all and with uploads at every station.   python twc/paper/stations/stations_numbers.py"""
from math import comb
for G in (3, 4, 5): print(G, f"all {comb(3**G + 11, 12):.2e}, with uploads everywhere {sum((-1)**j * comb(G, j) * comb(3**(G-j) * 2**j + 11, 12) for j in range(G + 1)):.2e}")
