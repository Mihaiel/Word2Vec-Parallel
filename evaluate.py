# Measures the quality of out/W.bin (needs numpy).
#
#   Word analogy: "a b c d" is correct if the word closest to b - a + c is d
#                 (only the 30000 most frequent words are searched).
#   WS-353:       Spearman correlation between cosine similarity and
#                 human similarity scores.
#
# Usage: python3 evaluate.py data/questions-words.txt data/ws353.csv
# For me specifically: ~/.venvs/manim/bin/python evaluate.py data/questions-words.txt data/ws353.csv

import sys
import numpy as np

TOP = 30000

# load words and vectors
f = open("data/generated/vocab.txt")
n = int(f.readline())
words = []
for line in f:
    words.append(line.split()[0])
f.close()

W = np.fromfile("out/W.bin", dtype=np.float32).reshape(n, -1)
W = W / np.linalg.norm(W, axis=1, keepdims=True)   # unit length -> dot = cosine

ids = {}
for i in range(n):
    ids[words[i]] = i

# We evaluate it based off word analogy wich cosine similarity
# which is the difference in angle between the chosen vectors
# We then get +1 if they are absolutely identical or -1 if they are completely different and
# not similar at atll. 
# SCALE: [-1, +1]

# ---- word analogy ----
correct = 0
tried = 0
for line in open(sys.argv[1]):
    if line.startswith(":"):
        continue
    a, b, c, d = line.lower().split()
    if a not in ids or b not in ids or c not in ids or d not in ids:
        continue
    a, b, c, d = ids[a], ids[b], ids[c], ids[d]
    if max(a, b, c, d) >= TOP:
        continue
    query = W[b] - W[a] + W[c]
    scores = W[:TOP] @ query
    scores[a] = scores[b] = scores[c] = -1e9   # the answer must be a new word
    if np.argmax(scores) == d:
        correct += 1
    tried += 1
print("analogy accuracy: %.2f %% (%d of %d questions)" % (100.0 * correct / tried, correct, tried))

# We use the popular Benchmark WS-353 which is a dataset of 353 word PAIRS where HUMANS
# wrote and ranked how similar words are, on a scale of 0-10
# SCALE: [0, 10]

# ---- WS-353 ----
human = []
model = []
for line in open(sys.argv[2]):
    parts = line.strip().replace("\t", ",").split(",")
    if len(parts) < 3 or parts[0].lower() not in ids or parts[1].lower() not in ids:
        continue
    human.append(float(parts[2]))
    model.append(W[ids[parts[0].lower()]] @ W[ids[parts[1].lower()]])

# Spearman = correlation of the ranks
human_rank = np.argsort(np.argsort(human))
model_rank = np.argsort(np.argsort(model))
print("WS-353 spearman:  %.3f (%d pairs)" % (np.corrcoef(human_rank, model_rank)[0, 1], len(human)))
