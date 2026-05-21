import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import warnings
import os
from collections import Counter

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

device = torch.device("cpu")
print(f"✅ Running on CPU")

# ============================================================
# SRU IMPORT
# ============================================================
try:
    from sru import SRU
    print("✅ Using FAST C++ SRU")
except ImportError:
    print("❌ SRU not found. Install: pip install sru")
    exit(1)

# ============================================================
# CHARACTER VOCABULARY
# Full Arabic set — no normalization, original letters preserved
# ============================================================
ARABIC_LETTERS = [
    'ا','ب','ت','ث','ج','ح','خ','د','ذ','ر','ز','س','ش',
    'ص','ض','ط','ظ','ع','غ','ف','ق','ك','ل','م','ن','ه','و','ي',
    'ة','ى','أ','إ','آ','ؤ','ئ',' ',
    'َ','ُ','ِ','ً','ٌ','ٍ','ْ','ّ',
    '،','؛','؟','!','.',',',':','"',"'",'(',')','[',']',
    '0','1','2','3','4','5','6','7','8','9',
]

SPECIAL_TOKENS = ['<PAD>', '<BOS>', '<EOS>', '<UNK>']
VOCAB = SPECIAL_TOKENS + ARABIC_LETTERS
CHAR2ID = {ch: i for i, ch in enumerate(VOCAB)}
ID2CHAR = {i: ch for ch, i in CHAR2ID.items()}
VOCAB_SIZE = len(VOCAB)

PAD_ID   = CHAR2ID['<PAD>']
BOS_ID   = CHAR2ID['<BOS>']
EOS_ID   = CHAR2ID['<EOS>']
UNK_ID   = CHAR2ID['<UNK>']
SPACE_ID = CHAR2ID[' ']

print(f"📚 Character Vocabulary: {VOCAB_SIZE} chars")

# ============================================================
# BUILD WORD VOCABULARY
# Reads raw text — no normalization applied
# ============================================================
def build_word_vocab(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    word_counts = Counter()
    for item in data:
        for word in item['output'].split():
            word_counts[word] += 1

    word_vocab = ['<PAD>', '<UNK>', '<BOS>', '<EOS>'] + [w for w, _ in word_counts.most_common()]
    word2id = {w: i for i, w in enumerate(word_vocab)}
    id2word = {i: w for w, i in word2id.items()}

    print(f"📚 Word Vocabulary: {len(word_vocab)} words")
    return word_vocab, word2id, id2word

WORD_VOCAB, WORD2ID, ID2WORD = build_word_vocab('dataset_comprehensive.json')
WORD_VOCAB_SIZE = len(WORD_VOCAB)
WORD_PAD_ID = WORD2ID['<PAD>']
WORD_BOS_ID = WORD2ID['<BOS>']
WORD_EOS_ID = WORD2ID['<EOS>']
WORD_UNK_ID = WORD2ID['<UNK>']

# ============================================================
# MODEL
# ENCODER: 1 char SRU → word pool → 5 word SRUs → mean context
# DECODER: word embedding + context → norm → fc → logits
#
# HIDDEN=256 keeps CPU training fast while being expressive.
# embed1–embed4 removed: they were unused dead weight in v9.
# Decoder SRUs are UNIDIRECTIONAL (no future token leakage).
# ============================================================
HIDDEN = 256

class ArabicChatSRU(nn.Module):
    def __init__(self):
        super().__init__()

        # --- Encoder: character stage ---
        self.char_embedding = nn.Embedding(VOCAB_SIZE, HIDDEN, padding_idx=PAD_ID)

        self.char_sru = SRU(HIDDEN, HIDDEN // 2, 1, dropout=0.1,
                            bidirectional=True, layer_norm=True)

        # --- Encoder: word stage (bidirectional — sees full input) ---
        self.word_sru1 = SRU(HIDDEN, HIDDEN // 2, 1, dropout=0.1,
                             bidirectional=True, layer_norm=True)
        self.word_sru2 = SRU(HIDDEN, HIDDEN // 2, 1, dropout=0.1,
                             bidirectional=True, layer_norm=True)
        self.word_sru3 = SRU(HIDDEN, HIDDEN // 2, 1, dropout=0.1,
                             bidirectional=True, layer_norm=True)
        self.word_sru4 = SRU(HIDDEN, HIDDEN // 2, 1, dropout=0.1,
                             bidirectional=True, layer_norm=True)
        self.word_sru5 = SRU(HIDDEN, HIDDEN // 2, 1, dropout=0.1,
                             bidirectional=True, layer_norm=True)

        # --- Decoder (unidirectional — causal, safe for generation) ---
        self.word_embedding = nn.Embedding(WORD_VOCAB_SIZE, HIDDEN, padding_idx=WORD_PAD_ID)

        # Unidirectional: output_size = HIDDEN (not HIDDEN//2)
        # because there is no backward pass to concatenate with.
        # bidirectional output = hidden*2, unidirectional = hidden*1
        self.dec_sru1 = SRU(HIDDEN, HIDDEN, 1, dropout=0.1,
                            bidirectional=False, layer_norm=True)
        self.dec_sru2 = SRU(HIDDEN, HIDDEN, 1, dropout=0.1,
                            bidirectional=False, layer_norm=True)
        self.dec_sru3 = SRU(HIDDEN, HIDDEN, 1, dropout=0.1,
                            bidirectional=False, layer_norm=True)

        self.norm    = nn.LayerNorm(HIDDEN)
        self.dropout = nn.Dropout(0.1)
        self.fc      = nn.Linear(HIDDEN, WORD_VOCAB_SIZE)

    def encode(self, src_ids):
        """
        src_ids : (B, T_char)
        returns : context (B, 1, HIDDEN)
        """
        B, T_char = src_ids.shape

        # Character SRU
        x = self.char_embedding(src_ids)                    # (B, T, H)
        x, _ = self.char_sru(x.transpose(0, 1))
        x = x.transpose(0, 1)                               # (B, T, H)

        # Space-split word pooling
        space_mask  = (src_ids == SPACE_ID).float()
        word_idx    = torch.cumsum(space_mask, dim=1).long()
        num_words   = int(word_idx.max().item()) + 1

        word_feats  = torch.zeros(B, num_words, HIDDEN, device=src_ids.device)
        word_counts = torch.zeros(B, num_words, 1,      device=src_ids.device)

        idx_exp = word_idx.unsqueeze(-1).expand_as(x)
        word_feats.scatter_add_(1, idx_exp, x)
        word_counts.scatter_add_(1, word_idx.unsqueeze(-1),
                                 torch.ones(B, T_char, 1, device=src_ids.device))
        word_feats = word_feats / (word_counts + 1e-8)      # (B, W, H)

        # 5 encoder word SRUs
        w = word_feats.transpose(0, 1)
        w, _ = self.word_sru1(w)
        w, _ = self.word_sru2(w)
        w, _ = self.word_sru3(w)
        w, _ = self.word_sru4(w)
        w, _ = self.word_sru5(w)
        w = w.transpose(0, 1)                               # (B, W, H)

        context = w.mean(dim=1, keepdim=True)               # (B, 1, H)
        return context

    def decode(self, context, tgt_ids):
        """
        context : (B, 1, HIDDEN)
        tgt_ids : (B, T_tgt)
        returns : logits (B, T_tgt, WORD_VOCAB_SIZE)
        """
        tgt_emb = self.word_embedding(tgt_ids)              # (B, T, H)
        x = tgt_emb + context.expand_as(tgt_emb)           # inject context

        x, _ = self.dec_sru1(x.transpose(0, 1))
        x, _ = self.dec_sru2(x)
        x, _ = self.dec_sru3(x)
        x = x.transpose(0, 1)                               # (B, T, H)

        x      = self.norm(self.dropout(x))
        logits = self.fc(x)                                  # (B, T, vocab)
        return logits

    def forward(self, src_ids, tgt_ids):
        context = self.encode(src_ids)
        return self.decode(context, tgt_ids)


# ============================================================
# DATASET
# No normalization — raw Arabic text as-is
# max_src_len=128 chars, max_tgt_words=20 words (covers all outputs)
# ============================================================
class ChatDataset(Dataset):
    def __init__(self, json_file, max_src_len=128, max_tgt_words=20):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.max_src_len   = max_src_len
        self.max_tgt_words = max_tgt_words
        print(f"✅ Loaded {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Source: raw characters, no normalization
        src_ids = [CHAR2ID.get(c, UNK_ID) for c in item['input']]
        src_ids = src_ids[:self.max_src_len]
        src_ids += [PAD_ID] * (self.max_src_len - len(src_ids))

        # Target: raw words, no normalization
        tgt_words = item['output'].split()
        tgt_ids   = ([WORD_BOS_ID]
                     + [WORD2ID.get(w, WORD_UNK_ID) for w in tgt_words]
                     + [WORD_EOS_ID])
        tgt_ids   = tgt_ids[:self.max_tgt_words]
        tgt_ids  += [WORD_PAD_ID] * (self.max_tgt_words - len(tgt_ids))

        return {
            'src_ids': torch.tensor(src_ids, dtype=torch.long),
            'tgt_ids': torch.tensor(tgt_ids, dtype=torch.long),
        }


# ============================================================
# TRAINING
# ============================================================
def train_model():
    dataset    = ChatDataset('dataset_comprehensive.json', max_src_len=128, max_tgt_words=20)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = ArabicChatSRU().to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=WORD_PAD_ID)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    num_epochs = 20
    save_dir   = "arabic_chat_v9"
    os.makedirs(save_dir, exist_ok=True)

    model.train()
    print("\n🔄 Starting Training...")
    print("=" * 60)

    for epoch in range(num_epochs):
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for batch in pbar:
            src_ids = batch['src_ids'].to(device)
            tgt_ids = batch['tgt_ids'].to(device)

            optimizer.zero_grad()

            # teacher forcing: input tgt[:-1], predict tgt[1:]
            logits = model(src_ids, tgt_ids[:, :-1])

            loss = criterion(
                logits.reshape(-1, WORD_VOCAB_SIZE),
                tgt_ids[:, 1:].reshape(-1),
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        lr_now   = scheduler.get_last_lr()[0]
        print(f"✅ Epoch {epoch+1:02d}: loss={avg_loss:.4f}  lr={lr_now:.6f}")

        torch.save({
            'epoch':          epoch + 1,
            'model_state':    model.state_dict(),
            'optimizer_state':optimizer.state_dict(),
            'loss':           avg_loss,
            'char2id':        CHAR2ID,
            'id2char':        ID2CHAR,
            'word2id':        WORD2ID,
            'id2word':        ID2WORD,
            'vocab_size':     VOCAB_SIZE,
            'word_vocab_size':WORD_VOCAB_SIZE,
            'hidden':         HIDDEN,
        }, f"{save_dir}/epoch_{epoch+1:02d}.pth")
        print(f"💾 Saved: {save_dir}/epoch_{epoch+1:02d}.pth")

    print("\n✨ Training complete!")


# ============================================================
# GENERATION
# Autoregressive word-by-word decoding.
# <UNK> is suppressed — model can never predict it.
# ============================================================
def generate(model, prompt, max_words=20, temperature=0.8):
    model.eval()

    # Raw prompt, no normalization
    src_ids    = [CHAR2ID.get(c, UNK_ID) for c in prompt]
    src_tensor = torch.tensor([src_ids], device=device)

    with torch.no_grad():
        context   = model.encode(src_tensor)    # (1, 1, H) — encode once
        generated = [WORD_BOS_ID]

        for _ in range(max_words):
            tgt_tensor = torch.tensor([generated], device=device)
            logits     = model.decode(context, tgt_tensor)  # (1, T, vocab)

            next_logits = logits[0, -1, :] / temperature

            # Suppress <UNK> — never let the model predict it
            next_logits[WORD_UNK_ID] = -float('inf')

            probs     = torch.softmax(next_logits, dim=-1)
            next_word = torch.multinomial(probs, 1).item()

            if next_word == WORD_EOS_ID:
                break
            generated.append(next_word)

    return ' '.join(ID2WORD.get(i, '') for i in generated[1:])


# ============================================================
# TEST
# ============================================================
def test_model(epoch):
    print("\n🧪 Testing model...")
    print("=" * 60)

    ckpt = torch.load(f"arabic_chat_v9/epoch_{epoch:02d}.pth", map_location=device)

    # Restore vocab from checkpoint
    global WORD2ID, ID2WORD, WORD_VOCAB_SIZE, WORD_EOS_ID, WORD_PAD_ID, WORD_UNK_ID
    WORD2ID        = ckpt['word2id']
    ID2WORD        = ckpt['id2word']
    WORD_VOCAB_SIZE = ckpt['word_vocab_size']
    WORD_EOS_ID    = WORD2ID['<EOS>']
    WORD_PAD_ID    = WORD2ID['<PAD>']
    WORD_UNK_ID    = WORD2ID['<UNK>']

    model = ArabicChatSRU().to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    test_prompts = [
        "السلام عليكم",
        "السلام عليكم ورحمة الله",
        "كيف حالك",
        "كيف حالك اليوم",
        "ما اسمك",
        "من أنت",
        "شكراً لك",
        "شكرا",
        "صباح الخير",
        "مساء الخير",
        "مع السلامة",
        "وداعاً",
        "ما هو الذكاء الاصطناعي",
        "ما هي أركان الإسلام",
        "أنا حزين",
        "أنا سعيد اليوم",
    ]

    for prompt in test_prompts:
        response = generate(model, prompt)
        print(f"\n👤 {prompt}")
        print(f"🤖 {response}")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        epoch = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        test_model(epoch)
    else:
        train_model()
