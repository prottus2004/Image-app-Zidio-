import torch
from torchvision import transforms
from PIL import Image
import pickle
from encoder import EncoderCNN
from decoder2 import DecoderRNN

# Load vocabulary
with open('word2idx.pkl', 'rb') as f:
    word2idx = pickle.load(f)
with open('idx2word.pkl', 'rb') as f:
    idx2word = pickle.load(f)

# Image preprocessing (must match training)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load models
feature_dim = 256
embed_size = 256
hidden_size = 512
vocab_size = len(word2idx)

encoder = EncoderCNN(encoded_image_size=14, feature_dim=feature_dim).to(device)
decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers=1, feature_dim=feature_dim, dropout=0.2).to(device)

# Load best weights (choose the best checkpoint based on validation/quality)
encoder.load_state_dict(torch.load('encoder_best2.pth', map_location=device))
decoder.load_state_dict(torch.load('decoder_best2.pth', map_location=device))

encoder.eval()
decoder.eval()

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    return image.unsqueeze(0).to(device)  # [1, 3, 224, 224]

def beam_search_caption(encoder, decoder, image, word2idx, idx2word, beam_size=3, max_len=20):
    with torch.no_grad():
        features = encoder(image)
        sequences = [[[], 0.0, None, None]]
        for _ in range(max_len):
            all_candidates = []
            for seq, score, h, c in sequences:
                if len(seq) > 0 and seq[-1] == word2idx['<end>']:
                    all_candidates.append((seq, score, h, c))
                    continue
                input_word = torch.tensor([[seq[-1]]] if seq else [[word2idx['<start>']]]).to(image.device)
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
            sequences = sorted(all_candidates, key=lambda tup: tup[1], reverse=True)[:beam_size]
        best_seq = sequences[0][0]
        caption = [idx2word.get(idx, '') for idx in best_seq if idx not in [word2idx['<start>'], word2idx['<end>'], word2idx['<pad>']]]
        return ' '.join(caption)

def generate_caption(image_path):
    image = preprocess_image(image_path)
    caption = beam_search_caption(encoder, decoder, image, word2idx, idx2word, beam_size=5, max_len=30)
    return caption

# Example usage:
if __name__ == "__main__":
    img_path = "YOUR_IMAGE_PATH.jpg"
    print("Caption:", generate_caption(img_path))
