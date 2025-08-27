import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import json
import pickle
from tqdm import tqdm

from dataset1 import CocoCaptionDataset
from encoder import EncoderCNN
from decoder2 import DecoderRNN

# --- Data Augmentation ---
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def collate_fn(batch):
    images, captions = zip(*batch)
    images = torch.stack(images)
    captions_padded = pad_sequence(captions, batch_first=True, padding_value=0)
    return images, captions_padded, [len(cap) for cap in captions]

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True

    # --- Load Data ---
    with open('data/coco2017/annotations_trainval2017/annotations/captions_train2017.json', 'r') as f:
        captions_data = json.load(f)
    train_annotations = captions_data['annotations']

    with open('data/coco2017/annotations_trainval2017/annotations/captions_val2017.json', 'r') as f:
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
        num_workers=8, persistent_workers=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=32, shuffle=False,
        collate_fn=collate_fn, pin_memory=True,
        num_workers=8, persistent_workers=False
    )

    # --- Model Setup ---
    embed_size = 256
    hidden_size = 512
    feature_dim = 256
    vocab_size = len(word2idx)

    encoder = EncoderCNN(encoded_image_size=14, feature_dim=feature_dim).to(device)
    decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers=1, feature_dim=feature_dim, dropout=0.4).to(device)

    # --- Unfreeze last encoder block for fine-tuning ---
    for name, param in encoder.resnet.named_parameters():
        if "layer4" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    params = list(decoder.parameters()) + list(filter(lambda p: p.requires_grad, encoder.parameters()))
    optimizer = optim.Adam(params, lr=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    criterion = nn.CrossEntropyLoss(ignore_index=word2idx['<pad>'])

    num_epochs = 60
    patience = 8
    start_epoch = 0
    best_val_loss = float('inf')
    epochs_no_improve = 0

    # --- Resume logic ---
    checkpoint_path = 'checkpoint_tuned.pth'
    encoder_best_path = 'encoder_best2.pth'
    decoder_best_path = 'decoder_best2.pth'
    encoder_tuned_path = 'encoder_tuned.pth'
    decoder_tuned_path = 'decoder_tuned.pth'

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        decoder.load_state_dict(checkpoint['decoder_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        epochs_no_improve = checkpoint['epochs_no_improve']
        print(f"Resumed from checkpoint at epoch {start_epoch}")
    elif os.path.exists(encoder_best_path) and os.path.exists(decoder_best_path):
        encoder.load_state_dict(torch.load(encoder_best_path, map_location=device))
        decoder.load_state_dict(torch.load(decoder_best_path, map_location=device))
        print("Loaded best model weights for encoder and decoder.")
    else:
        print("Starting training from scratch.")

    scaler = torch.amp.GradScaler("cuda")

    for epoch in range(start_epoch, num_epochs):
        encoder.train()
        decoder.train()
        total_loss = 0

        for images, captions, lengths in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            images = images.to(device, non_blocking=True)
            captions = captions.to(device, non_blocking=True)
            decoder_input = captions[:, :-1]
            targets = captions[:, 1:decoder_input.size(1)+1]

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                features = encoder(images)
                outputs = decoder(features, decoder_input)
                loss = criterion(outputs.reshape(-1, outputs.size(2)), targets.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # --- Validation ---
        encoder.eval()
        decoder.eval()
        avg_val_loss = 0
        with torch.no_grad(), torch.cuda.amp.autocast():
            for images, captions, lengths in val_loader:
                images = images.to(device, non_blocking=True)
                captions = captions.to(device, non_blocking=True)
                decoder_input = captions[:, :-1]
                targets = captions[:, 1:decoder_input.size(1)+1]
                features = encoder(images)
                outputs = decoder(features, decoder_input)
                loss = criterion(outputs.reshape(-1, outputs.size(2)), targets.reshape(-1))
                avg_val_loss += loss.item()
        avg_val_loss /= len(val_loader)
        scheduler.step(avg_val_loss)

        print(f"Epoch [{epoch+1}/{num_epochs}] finished. Avg Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # --- Checkpointing ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(encoder.state_dict(), encoder_tuned_path)
            torch.save(decoder.state_dict(), decoder_tuned_path)
            print("Validation loss improved, model saved as encoder_tuned/decoder_tuned!")
        else:
            epochs_no_improve += 1
            print(f"No improvement in validation loss for {epochs_no_improve} epoch(s).")
            if epochs_no_improve >= patience:
                print("Early stopping triggered.")
                break

        # Always save the latest checkpoint for resuming
        torch.save({
            'epoch': epoch,
            'encoder_state_dict': encoder.state_dict(),
            'decoder_state_dict': decoder.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'epochs_no_improve': epochs_no_improve
        }, checkpoint_path)

    print("Training complete!")

if __name__ == "__main__":
    main()