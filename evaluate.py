import os
import torch
from torchvision import transforms
import pickle
import json
from collections import defaultdict
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

# For CIDEr, ROUGE
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

# Ensure NLTK data is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

from dataset1 import CocoCaptionDataset
from encoder import EncoderCNN
from decoder2 import DecoderRNN

# Load vocabulary
with open('word2idx.pkl', 'rb') as f:
    word2idx = pickle.load(f)
with open('idx2word.pkl', 'rb') as f:
    idx2word = pickle.load(f)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Image transform (same as validation)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load COCO val2017 annotations
with open('data/coco2017/annotations_trainval2017/annotations/captions_val2017.json', 'r') as f:
    captions_data = json.load(f)
annotations = captions_data['annotations']

# Build a dictionary: image_id -> list of untokenized captions (for METEOR)
image_id_to_captions = defaultdict(list)
for ann in annotations:
    caption = ann['caption'].strip()  # Untokenized, original
    image_id_to_captions[ann['image_id']].append(caption)

# Use all val2017 images for evaluation
val_dataset = CocoCaptionDataset(
    image_folder='data/coco2017/val2017/val2017',
    annotations=annotations,
    word2idx=word2idx,
    transform=transform,
    augment=False
)

def collate_fn(batch):
    images, captions = zip(*batch)
    images = torch.stack(images)
    captions = pad_sequence(captions, batch_first=True, padding_value=word2idx['<pad>'])
    return images, captions

val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# Load models
embed_size = 256
hidden_size = 512
feature_dim = 256
vocab_size = len(word2idx)

encoder = EncoderCNN(encoded_image_size=14, feature_dim=feature_dim).to(device)
decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers=1, feature_dim=feature_dim).to(device)

encoder.load_state_dict(torch.load('encoder_best1.pth', map_location=device))
decoder.load_state_dict(torch.load('decoder_best1.pth', map_location=device))
encoder.eval()
decoder.eval()

def beam_search_caption(encoder, decoder, image, word2idx, idx2word, beam_size=3, max_len=20):
    with torch.no_grad():
        features = encoder(image)
        sequences = [[[], 0.0, None, None]]  # [tokens, score, h, c]
        for _ in range(max_len):
            all_candidates = []
            for seq, score, h, c in sequences:
                if len(seq) > 0 and seq[-1] == word2idx['<end>']:
                    all_candidates.append((seq, score, h, c))
                    continue
                input_word = torch.tensor([[seq[-1]]] if seq else [[word2idx['<start>']]]).to(device)
                embeddings = decoder.embed(input_word).squeeze(1)
                if h is None or c is None:
                    mean_features = features.mean(dim=1)
                    h = decoder.init_h(mean_features)
                    c = decoder.init_c(mean_features)
                attn_weights = decoder.attention(features, h)
                context = (features * attn_weights.unsqueeze(2)).sum(dim=1)
                lstm_input = torch.cat([embeddings, context], dim=1)
                h, c = decoder.lstm(lstm_input, (h, c))
                output = decoder.linear(decoder.dropout(h))
                log_probs = torch.nn.functional.log_softmax(output, dim=1)
                top_k_probs, top_k_indices = torch.topk(log_probs, beam_size)
                for i in range(beam_size):
                    candidate_seq = seq + [top_k_indices[0][i].item()]
                    candidate_score = score + top_k_probs[0][i].item()
                    all_candidates.append((candidate_seq, candidate_score, h, c))
            ordered = sorted(all_candidates, key=lambda tup: tup[1], reverse=True)
            sequences = ordered[:beam_size]
        best_seq = sequences[0][0]
        caption = [idx2word.get(idx, '') for idx in best_seq if idx not in [word2idx['<start>'], word2idx['<end>'], word2idx['<pad>']]]
        return caption

print("Evaluating BLEU, METEOR, CIDEr, and ROUGE on validation set...")

references = []
hypotheses = []
meteor_scores = []
res = {}
gts = {}

smoothie = SmoothingFunction().method4

for i, (images, captions) in tqdm(enumerate(val_loader), total=len(val_loader)):
    images = images.to(device)
    predicted_caption = beam_search_caption(encoder, decoder, images, word2idx, idx2word, beam_size=3)
    image_id = annotations[i]['image_id']
    ref_captions = image_id_to_captions[image_id]  # Untokenized

    # BLEU expects: list of lists of tokens (references), list of tokens (hypothesis)
    references.append([nltk.word_tokenize(ref.lower()) for ref in ref_captions])
    hypotheses.append(predicted_caption)

    # For COCOEvalCap
    res[str(image_id)] = [" ".join(predicted_caption)]
    gts[str(image_id)] = ref_captions

    # METEOR expects: list of untokenized reference strings, and a single untokenized candidate string
    try:
        meteor = meteor_score(ref_captions, " ".join(predicted_caption))
        meteor_scores.append(meteor)
    except Exception as e:
        meteor_scores.append(0.0)

# BLEU Scores
bleu_scores = {
    1: corpus_bleu(references, hypotheses, weights=(1.0,), smoothing_function=smoothie),
    2: corpus_bleu(references, hypotheses, weights=(0.5, 0.5), smoothing_function=smoothie),
    3: corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33), smoothing_function=smoothie),
    4: corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie),
}

print("\n--- BLEU Scores ---")
for n in range(1, 5):
    print(f"BLEU-{n} (smoothed): {bleu_scores[n]:.4f}")

# METEOR
avg_meteor = sum(meteor_scores) / len(meteor_scores) if meteor_scores else 0.0
print(f"Average METEOR score: {avg_meteor:.4f}")

# CIDEr
cider_scorer = Cider()
cider_score, _ = cider_scorer.compute_score(gts, res)
print(f"CIDEr: {cider_score:.4f}")

# ROUGE-L
rouge_scorer = Rouge()
rouge_score, _ = rouge_scorer.compute_score(gts, res)
print(f"ROUGE-L: {rouge_score:.4f}")

print("Evaluation complete.")
