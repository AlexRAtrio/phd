import os
import codecs
from tqdm import tqdm

server_poems = [f"../server_logs/{f}" for f in os.listdir("../server_logs") if f[0] != "."]
andrei_poems = [f"../andrei_logs/{f}" for f in os.listdir("../andrei_logs") if f[0] != "."]
local_poems = [f"../logs/{f}" for f in os.listdir("../logs") if f[0] != "."]

print(len(server_poems), len(andrei_poems), len(local_poems))

all_poems = server_poems + andrei_poems + local_poems

print(len(all_poems))

utf8_errors = []
for pos, filename in tqdm(enumerate(all_poems)):
	try:
		with codecs.open(filename, "r",) as f:
			raw = f.read()
	except:
		utf8_errors.append(filename)
	with codecs.open(f"../safecopy_all_poems/{pos}.txt", "w", "utf-8") as f:
		f.write(raw)
		
print(len(utf8_errors))

print("\n".join(utf8_errors))

"""
39224 1800 326
41350
41350it [00:02, 16654.37it/s]
13
../andrei_logs/503.txt
../andrei_logs/633.txt
../andrei_logs/634.txt
../andrei_logs/253.txt
../andrei_logs/515.txt
../andrei_logs/340.txt
../andrei_logs/180.txt
../andrei_logs/395.txt
../andrei_logs/190.txt
../andrei_logs/122.txt
../andrei_logs/216.txt
../andrei_logs/595.txt
../andrei_logs/203.txt
"""
