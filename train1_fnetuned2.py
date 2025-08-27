import os
import nltk
nltk.download('punkt')
nltk.download('wordnet')
nltk.data.path.append(os.path.join(os.path.expanduser("~"), "nltk_data"))

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import json
import pickle
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from tqdm import tqdm

from dataset1 import CocoCaptionDataset
from encoder import EncoderCNN
from decoder2 import DecoderRNN

def collate_fn(batch):
    images, captions = zip(*batch)
    images = torch.stack(images)
    captions_padded = pad_sequence(captions, batch_first=True, padding_value=0)
    return images, captions_padded, [len(cap) for cap in captions]

def scheduled_sampling_prob(epoch, num_epochs):
    return max(0.5 * (1 - epoch / num_epochs), 0.20)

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
        return caption

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    with open(r'data/coco2017/annotations_trainval2017/annotations/captions_train2017.json', 'r') as f:
        captions_data = json.load(f)
    train_annotations = captions_data['annotations']

    with open(r'data/coco2017/annotations_trainval2017/annotations/captions_val2017.json', 'r') as f:
        val_captions_data = json.load(f)
    val_annotations = val_captions_data['annotations']

    with open('word2idx.pkl', 'rb') as f:
        word2idx = pickle.load(f)
    with open('idx2word.pkl', 'rb') as f:
        idx2word = pickle.load(f)

    train_dataset = CocoCaptionDataset(
        image_folder='data/coco2017/train2017',
        annotations=train_annotations,
        word2idx=word2idx,
        transform=transform,
        augment=True
    )
    val_dataset = CocoCaptionDataset(
        image_folder='data/coco2017/val2017/val2017',
        annotations=val_annotations,
        word2idx=word2idx,
        transform=transform,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True,
        collate_fn=collate_fn, pin_memory=True,
        num_workers=10, persistent_workers=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=32, shuffle=False,
        collate_fn=collate_fn, pin_memory=True,
        num_workers=10, persistent_workers=False
    )

    embed_size = 256
    hidden_size = 512
    feature_dim = 256
    vocab_size = len(word2idx)

    # 1. Reduce dropout to 0.2
    decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers=1, feature_dim=feature_dim, dropout=0.2
    ).to(device)
    encoder = EncoderCNN(encoded_image_size=14, feature_dim=feature_dim).to(device)

    # 3. Freeze encoder (fine-tune only decoder)
    for param in encoder.parameters():
        param.requires_grad = False

    criterion = nn.CrossEntropyLoss(ignore_index=word2idx['<pad>'])
    # Only decoder parameters will be optimized
    params = list(decoder.parameters())
    # 2. Increase learning rate to 3e-4    
    optimizer = optim.Adam(params, lr=3e-4)    

    num_epochs = 60
    patience = 5
    start_epoch = 0
    best_val_loss = float('inf')
    best_bleu4 = 0.0
    no_improve_bleu = 0
    epochs_no_improve = 0

    # Resume logic
    if os.path.exists('encoder_best2.pth') and os.path.exists('decoder_best2.pth'):
        print("Loading best validation model weights...")
        encoder.load_state_dict(torch.load('encoder_best2.pth', map_location=device))
        decoder.load_state_dict(torch.load('decoder_best2.pth', map_location=device))
    elif os.path.exists('encoder_best_quality.pth') and os.path.exists('decoder_best_quality.pth'):
        print("Loading best BLEU-4 quality model weights...")
        encoder.load_state_dict(torch.load('encoder_best_quality.pth', map_location=device))
        decoder.load_state_dict(torch.load('decoder_best_quality.pth', map_location=device))
    elif os.path.exists('checkpoint.pth'):
        print("Loading last checkpoint weights (no best weights found)...")
        checkpoint = torch.load('checkpoint.pth', map_location=device)
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        decoder.load_state_dict(checkpoint['decoder_state_dict'])

    # Always restore optimizer and epoch from checkpoint if available
    if os.path.exists('checkpoint.pth'):
         checkpoint = torch.load('checkpoint.pth', map_location=device)
         # DO NOT load optimizer state dict if parameter groups have changed!
         print("WARNING: Not loading optimizer state dict due to parameter group mismatch (fine-tuning only decoder).")
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    epochs_no_improve = checkpoint['epochs_no_improve']

    scaler = torch.amp.GradScaler("cuda")

    for epoch in range(start_epoch, num_epochs):
        encoder.eval()  # Keep encoder in eval mode (frozen)
        decoder.train()
        total_loss = 0
        ss_prob = scheduled_sampling_prob(epoch, num_epochs)
        for i, (images, captions, lengths) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            captions = captions.to(device, non_blocking=True)
            with torch.no_grad():
                features = encoder(images)
            decoder_input = captions[:, :-1]
            outputs = decoder(features, decoder_input)
            targets = captions[:, 1:outputs.size(1)+1]
            with torch.amp.autocast("cuda"):
                loss = criterion(outputs.reshape(-1, outputs.size(2)), targets.reshape(-1))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            if (i+1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        avg_loss = total_loss / len(train_loader)

        # Validation loss
        encoder.eval()
        decoder.eval()
        avg_val_loss = 0
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for images, captions, lengths in val_loader:
                images = images.to(device, non_blocking=True)
                captions = captions.to(device, non_blocking=True)
                features = encoder(images)
                outputs = decoder(features, captions[:, :-1])
                targets = captions[:, 1:outputs.size(1)+1]
                loss = criterion(outputs.reshape(-1, outputs.size(2)), targets.reshape(-1))
                avg_val_loss += loss.item()
        avg_val_loss /= len(val_loader)

        print(f"Epoch [{epoch+1}/{num_epochs}] finished. Avg Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        for param_group in optimizer.param_groups:
            print(f"Current learning rate: {param_group['lr']:.6f}")

        # Evaluate BLEU-4 every 5 epochs for quality monitoring
        if (epoch + 1) % 5 == 0:
            references = []
            hypotheses = []
            sample_val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True)
            for idx, (images, captions) in enumerate(sample_val_loader):
                if idx >= 100:
                    break
                images = images.to(device)
                pred_caption = beam_search_caption(encoder, decoder, images, word2idx, idx2word, beam_size=3)
                ref = [nltk.word_tokenize(val_annotations[idx]['caption'].lower())]
                references.append([ref[0]])
                hypotheses.append(pred_caption)
            smoothie = SmoothingFunction().method4
            bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
            print(f"BLEU-4 on 100 val samples: {bleu4:.4f}")

            print("Sample generated captions:")
            for i in range(5):
                print(f"GT: {val_annotations[i]['caption']}")
                print(f"PR: {' '.join(hypotheses[i])}")
                print("-" * 40)

            if bleu4 > best_bleu4:
                best_bleu4 = bleu4
                no_improve_bleu = 0
                torch.save(encoder.state_dict(), 'encoder_best_quality.pth')
                torch.save(decoder.state_dict(), 'decoder_best_quality.pth')
                print("Quality checkpoint saved (BLEU-4 improved)!")
            else:
                no_improve_bleu += 1
                print(f"No BLEU-4 improvement for {no_improve_bleu} evaluation(s).")
                if no_improve_bleu >= 3:
                    print("Early stopping: BLEU-4 plateaued.")
                    break

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(encoder.state_dict(), 'encoder_best1.pth')
            torch.save(decoder.state_dict(), 'decoder_best1.pth')
            print("Validation loss improved, model saved!")
        else:
            epochs_no_improve += 1
            print(f"No improvement in validation loss for {epochs_no_improve} epoch(s).")
            if epochs_no_improve >= patience:
                print("Early stopping triggered.")
                break

        torch.save({
            'epoch': epoch,
            'encoder_state_dict': encoder.state_dict(),
            'decoder_state_dict': decoder.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'epochs_no_improve': epochs_no_improve
        }, 'checkpoint.pth')

    print("Training complete!")

if __name__ == "__main__":
    main()
