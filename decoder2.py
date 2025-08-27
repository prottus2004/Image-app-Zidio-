import torch
import torch.nn as nn
class Attention(nn.Module):
    def __init__(self, feature_dim, hidden_dim):
        super(Attention, self).__init__()
        self.hidden_proj = nn.Linear(hidden_dim, feature_dim)
        self.attn = nn.Linear(feature_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, features, hidden):
        # features: [batch, num_pixels, feature_dim]
        # hidden: [batch, hidden_dim]
        hidden_proj = self.hidden_proj(hidden)  # [batch, feature_dim]
        hidden_proj = hidden_proj.unsqueeze(1).expand(-1, features.size(1), -1)
        concat = torch.cat((features, hidden_proj), dim=2)  # [batch, num_pixels, 2*feature_dim]
        energy = torch.tanh(self.attn(concat))  # [batch, num_pixels, hidden_dim]
        attn_weights = self.v(energy).squeeze(2)  # [batch, num_pixels]
        attn_weights = torch.softmax(attn_weights, dim=1)
        return attn_weights

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1, feature_dim=256, dropout=0.4):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTMCell(embed_size + feature_dim, hidden_size)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.attention = Attention(feature_dim, hidden_size)
        self.init_h = nn.Linear(feature_dim, hidden_size)
        self.init_c = nn.Linear(feature_dim, hidden_size)
        self.feature_dim = feature_dim

    def forward(self, features, captions):
        batch_size = features.size(0)
        embeddings = self.embed(captions)  # [batch, seq_len, embed_size]
        mean_features = features.mean(dim=1)  # [batch, feature_dim]
        h = self.init_h(mean_features)  # [batch, hidden_size]
        c = self.init_c(mean_features)  # [batch, hidden_size]
        outputs = []
        seq_len = embeddings.size(1)
        for t in range(seq_len):
            attn_weights = self.attention(features, h)  # [batch, num_pixels]
            context = (features * attn_weights.unsqueeze(2)).sum(dim=1)  # [batch, feature_dim]
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)  # [batch, embed+feature_dim]
            h, c = self.lstm(lstm_input, (h, c))
            output = self.linear(self.dropout(h))  # [batch, vocab_size]
            outputs.append(output.unsqueeze(1))
        outputs = torch.cat(outputs, dim=1)  # [batch, seq_len, vocab_size]
        return outputs          
