
import os
import re
import json
import torch
import torch.nn.functional as F

from .models import MLPFraude, LeNet5, EncoderGRU, DecoderGRU, Seq2Seq

DEVICE = torch.device("cpu")

# Dossier des modèles, relatif à la racine du projet
_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(_HERE, "..", "models")


# ============================================================
#  PARTIE I — MLP
# ============================================================
def charger_mlp():
    """Charge le MLP de fraude + le scaler. Retourne (model, scaler)."""
    import joblib
    ckpt = torch.load(os.path.join(MODELS_DIR, "mlp_fraud.pth"),
                      map_location=DEVICE, weights_only=False)
    model = MLPFraude(ckpt["input_dim"], ckpt["hidden_1"],
                      ckpt["hidden_2"], ckpt["output_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = joblib.load(os.path.join(MODELS_DIR, "mlp_scaler.pkl"))
    return model, scaler


def predire_fraude(model, scaler, X_brut):
    """X_brut : numpy (n, 30) NON normalisé. Retourne (probas, classes)."""
    import numpy as np
    X_brut = np.asarray(X_brut, dtype="float32")
    if X_brut.ndim == 1:
        X_brut = X_brut.reshape(1, -1)
    X_norm = scaler.transform(X_brut)
    X_t = torch.tensor(X_norm, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        probas = torch.sigmoid(model(X_t)).cpu().numpy().flatten()
    return probas, (probas >= 0.5).astype(int)


# ============================================================
#  PARTIE II — CNN
# ============================================================
CLASSES_FASHION = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def charger_cnn():
    """Charge le CNN LeNet-5. Retourne le model."""
    ckpt = torch.load(os.path.join(MODELS_DIR, "cnn_fashion.pth"),
                      map_location=DEVICE, weights_only=False)
    model = LeNet5(num_classes=ckpt.get("num_classes", 10)).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def preparer_image(pil_image):
    """Prépare une image de vêtement -> tenseur 1x1x28x28 au format
    Fashion-MNIST (fond noir, vêtement clair). Gère photos et échantillons."""
    from torchvision import transforms
    from PIL import ImageOps
    import numpy as np

    img = pil_image.convert("L")
    arr0 = np.array(img).astype(int)

    # Détecter le fond (médiane des bords)
    bords = np.concatenate([arr0[0, :], arr0[-1, :], arr0[:, 0], arr0[:, -1]])
    fond = np.median(bords)
    mask = np.abs(arr0 - fond) > 30

    # Rogner UNIQUEMENT si la marge est grande (vraie photo),
    # pas si l'objet remplit déjà l'image (échantillon Fashion-MNIST)
    if mask.any():
        ys, xs = np.where(mask)
        h, w = arr0.shape
        boite = (ys.max() - ys.min()) * (xs.max() - xs.min())
        if boite < 0.7 * h * w:
            img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    img = img.resize((28, 28))

    # Inverser si le fond est clair (Fashion-MNIST = fond noir)
    arr = np.array(img)
    b2 = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.median(b2) > 127:
        img = ImageOps.invert(img)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    return transform(img).unsqueeze(0).to(DEVICE)

def classer_image(model, pil_image):
    """Retourne (classe_predite, confiance, toutes_les_probas)."""
    x = preparer_image(pil_image)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy().flatten()
    idx = int(probs.argmax())
    return CLASSES_FASHION[idx], float(probs[idx]), probs


# ============================================================
#  PARTIE III — Seq2Seq
# ============================================================
def charger_seq2seq():
    """Charge le traducteur + vocabulaires. Retourne (model, src_vocab, tgt_vocab, inv_tgt)."""
    ckpt = torch.load(os.path.join(MODELS_DIR, "seq2seq_best.pth"),
                      map_location=DEVICE, weights_only=False)
    enc = EncoderGRU(ckpt["src_vocab_size"], ckpt["embed_dim"], ckpt["hidden_dim"],
                     ckpt["num_layers"], ckpt["dropout"])
    dec = DecoderGRU(ckpt["tgt_vocab_size"], ckpt["embed_dim"], ckpt["hidden_dim"],
                     ckpt["num_layers"], ckpt["dropout"])
    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    src_vocab = json.load(open(os.path.join(MODELS_DIR, "en_vocab.json"), encoding="utf-8"))
    tgt_vocab = json.load(open(os.path.join(MODELS_DIR, "fr_vocab.json"), encoding="utf-8"))
    inv_tgt = {v: k for k, v in tgt_vocab.items()}
    return model, src_vocab, tgt_vocab, inv_tgt


def _tokenize(text):
    text = re.sub(r"([.!?,:;])", r" \1 ", text.lower().strip())
    return ['<bos>'] + [t for t in text.split() if t] + ['<eos>']


def _encode(tokens, vocab):
    return [vocab.get(t, vocab['<unk>']) for t in tokens]


def _greedy_decode(model, src, src_len, max_len=25):
    model.eval()
    with torch.no_grad():
        _, hidden = model.encoder(src, src_len)
        dec_input = torch.tensor([[2]]).to(DEVICE)
        out = []
        for _ in range(max_len):
            output, hidden = model.decoder(dec_input, hidden)
            top1 = F.softmax(output, dim=1).argmax(1).item()
            if top1 == 3:
                break
            out.append(top1)
            dec_input = torch.tensor([[top1]]).to(DEVICE)
        return out


def _beam_search_decode(model, src, src_len, beam_width=3, max_len=25):
    model.eval()
    with torch.no_grad():
        _, hidden = model.encoder(src, src_len)
        beams = [(0.0, [2], hidden)]
        for _ in range(max_len):
            cand = []
            for score, seq, h in beams:
                if seq[-1] == 3:
                    cand.append((score, seq, h)); continue
                di = torch.tensor([[seq[-1]]]).to(DEVICE)
                output, nh = model.decoder(di, h)
                logp = F.log_softmax(output, dim=1)
                topk = logp.topk(beam_width)
                for i in range(beam_width):
                    cand.append((score + topk.values[0, i].item(),
                                 seq + [topk.indices[0, i].item()], nh))
            cand.sort(reverse=True, key=lambda x: x[0])
            beams = cand[:beam_width]
            if all(b[1][-1] == 3 for b in beams):
                break
        return beams[0][1][1:-1]


def traduire(model, src_vocab, inv_tgt, phrase_en, methode="beam", beam=3):
    """Traduit une phrase anglaise. methode = 'glouton' ou 'beam'."""
    ids = _encode(_tokenize(phrase_en), src_vocab)
    src = torch.tensor(ids).unsqueeze(0).to(DEVICE)
    src_len = torch.tensor([len(ids)]).to(DEVICE)
    if methode == "glouton":
        seq = _greedy_decode(model, src, src_len)
    else:
        seq = _beam_search_decode(model, src, src_len, beam_width=beam)
    return ' '.join(inv_tgt.get(i, '<unk>') for i in seq)