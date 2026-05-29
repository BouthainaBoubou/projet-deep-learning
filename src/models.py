

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
#  PARTIE I — MLP (détection de fraude, données tabulaires)
# ============================================================
class MLPFraude(nn.Module):
    """MLP à 2 couches cachées pour la classification binaire de fraude.
    Entrée : 30 caractéristiques. Sortie : 1 logit (sigmoïde appliquée hors du modèle)."""

    def __init__(self, input_dim=30, hidden_1=64, hidden_2=32, output_dim=1):
        super().__init__()
        self.couche_cachee_1 = nn.Linear(input_dim, hidden_1)
        self.couche_cachee_2 = nn.Linear(hidden_1, hidden_2)
        self.couche_sortie = nn.Linear(hidden_2, output_dim)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        x = F.relu(self.couche_cachee_1(x))
        x = self.dropout(x)
        x = F.relu(self.couche_cachee_2(x))
        x = self.dropout(x)
        return self.couche_sortie(x)


# ============================================================
#  PARTIE II — CNN LeNet-5 (classification d'images)
# ============================================================
class LeNet5(nn.Module):
    """LeNet-5 adaptée à Fashion-MNIST (images 1x28x28, 10 classes)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ============================================================
#  PARTIE III — Seq2Seq GRU (traduction EN -> FR)
# ============================================================
class EncoderGRU(nn.Module):
    """Encodeur GRU : lit la phrase source et produit l'état caché."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths):
        emb = self.dropout(self.embedding(src))
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            emb, src_lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, hidden = self.gru(packed)
        outputs, _ = torch.nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden


class DecoderGRU(nn.Module):
    """Décodeur GRU : génère la phrase cible token par token."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, hidden):
        emb = self.dropout(self.embedding(tgt))
        output, hidden = self.gru(emb, hidden)
        return self.fc_out(output.squeeze(1)), hidden


class Seq2Seq(nn.Module):
    """Conteneur encodeur-décodeur."""

    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device