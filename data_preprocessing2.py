import json
import nltk
import os
from collections import Counter
import pickle

nltk.download('punkt')
nltk.download('wordnet')

CAPTIONS_PATH = os.path.join( "data", "coco2017", "annotations_trainval2017", "annotations", "captions_train2017.json")
if not os.path.isfile(CAPTIONS_PATH):
    raise FileNotFoundError(f"Could not find {CAPTIONS_PATH}. Please check your dataset setup.")

with open(CAPTIONS_PATH, 'r', encoding='utf-8') as f:
    captions_data = json.load(f)

captions = []
for annot in captions_data.get('annotations', []):
    caption = annot.get('caption')
    if caption is not None:
        tokens = nltk.tokenize.word_tokenize(caption.lower())
        captions.append(tokens)

word_counts = Counter()
for tokens in captions:
    word_counts.update(tokens)

threshold = 3  # Lowered threshold for vocabulary
words = [word for word, count in word_counts.items() if count >= threshold]

special_tokens = ['<pad>', '<start>', '<end>', '<unk>']
words = special_tokens + [w for w in words if w not in special_tokens]

word2idx = {word: idx for idx, word in enumerate(words)}
idx2word = {idx: word for word, idx in word2idx.items()}

with open('word2idx.pkl', 'wb') as f:
    pickle.dump(word2idx, f)
with open('idx2word.pkl', 'wb') as f:
    pickle.dump(idx2word, f)
