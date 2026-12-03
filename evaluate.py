# Measures the quality of out/W.bin (needs numpy).
#
#   Word analogy: "a b c d" is correct if the word closest to b - a + c is d
#                 (only the 30000 most frequent words are searched).
#   WS-353:       Spearman correlation between cosine similarity and
#                 human similarity scores.
#
# Usage: python3 evaluate.py data/questions-words.txt data/ws353.csv [label]
# The results are also appended to out/results.txt
# For me specifically: ~/.venvs/manim/bin/python evaluate.py data/questions-words.txt data/ws353.csv

import sys
import numpy as np

TOP = 30000

# Load the generated vocabulary
f = open("data/generated/vocab.txt")
n = int(f.readline())
words = []
for line in f:
    words.append(line.split()[0])
f.close()

# Read the output embeddings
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

# We basically grab the words from /data/questions-words.txt which are 4 words per row (a,b,c,d)
# We then create a query, where we take the trained word vector W
# query = W[b] - W[a] + W[c]
# And then grab the closes other vector that might land there
# If the grabbed one equals c, then it's correct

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

# The only thing compared is the order. Do the pairs line up the same way?

# All pairs from the ws353 get a ranking, based on how high the pair was rated [0, 10]
# money/cash -> ranking 3
# tiger/cat -> ranking 2
# cup/coffe -> ranking 1
# ... and so on
# Same thing does our model as well
# Then we just compare if they end up kind of the same way 
# So: 
# Humans: money/cash (ranked higher than) > tiger/cat > cup/coffee > king/cabbage
# Model: money/cash (ranked higher than) > cup/coffee > tiger/cat > king/cabbage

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
spearman = np.corrcoef(human_rank, model_rank)[0, 1]
print("WS-353 spearman:  %.3f (%d pairs)" % (spearman, len(human)))

# ---- add the quality numbers to the shared results file ----
# Run this right after the training run it belongs to. The optional 3rd argument
# is a label for the version, e.g.: python3 evaluate.py data/questions-words.txt data/ws353.csv seq
label = "unlabeled"
if len(sys.argv) > 3:
    label = sys.argv[3]

f = open("out/results.txt", "a")
f.write("quality (%s):\n" % label)
f.write("analogy:    %.2f %%   (%d of %d)\n" % (100.0 * correct / tried, correct, tried))
f.write("ws353:      %.3f     (%d pairs)\n\n" % (spearman, len(human)))
f.close()
