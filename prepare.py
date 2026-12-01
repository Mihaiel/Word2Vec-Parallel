# Turns a plain text file into the two files the C/CUDA trainers read:
#   data/generated/vocab.txt   first line: number of words, then "word count" per line
#   data/generated/corpus.bin  the text as int32 word ids
#
# Usage: python3 prepare.py data/text8

import sys
import re
import math
import random
import array

MIN_COUNT = 5    # drop words that appear less often than this
SAMPLE = 1e-4    # subsampling of frequent words ("the", "of", ...)

# read the whole file into one string
f = open(sys.argv[1])
content = f.read()
f.close()

# normalise: make everything lowercase
content = content.lower()

# tokenize: a word is a run of letters a-z; spaces, digits and punctuation between words are dropped
text = re.findall("[a-z]+", content)

# frequency of every word: how often it appears in the text
frequency = {}
for w in text:
    if w in frequency:
        frequency[w] += 1
    else:
        frequency[w] = 1

# keep frequent enough words, most frequent first (id 0 = most frequent)
pairs = []
for w in frequency:
    if frequency[w] >= MIN_COUNT:
        pairs.append((frequency[w], w))
pairs.sort(reverse=True)

ids = {}
total = 0
for i in range(len(pairs)):
    count, w = pairs[i]
    ids[w] = i
    total += count

# convert the text to ids; randomly drop some occurrences of very
# frequent words (same formula as word2vec.c)
random.seed(1)
corpus = []
for w in text:
    if w not in ids:
        continue
    keep = (math.sqrt(frequency[w] / (SAMPLE * total)) + 1) * (SAMPLE * total) / frequency[w]
    if keep < random.random():
        continue
    corpus.append(ids[w])

# the vocab contains pretty much 2 things at the same time:
# 1. it contains the frequency of every word as long as freq > MIN_COUNT
# 2. every row represents the words actual mapping to an index ID
# so the -> 0, king -> 1, rules -> 2 ... and so on

f = open("data/generated/vocab.txt", "w")
f.write(str(len(pairs)) + "\n")
for count, w in pairs:
    f.write(w + " " + str(count) + "\n")
f.close()

# corpus.bin is the same text (text8) that we just processed, but now instead of actual text
# only the number so "the king and the queen ruled..." => "0 1 2 0 3 4..."
f = open("data/generated/corpus.bin", "wb")
array.array("i", corpus).tofile(f)
f.close()

print("words in text:   ", len(text))
print("vocabulary size: ", len(pairs))
print("tokens kept:     ", len(corpus))
