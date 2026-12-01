from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import threading, time, os, re, json

app = Flask(__name__, static_folder='.')
CORS(app)

DATA_DIR = os.environ.get('CHATAI_DATA_DIR', 'data')
MODEL_PATH = os.path.join(DATA_DIR, 'model.pt')
PAIRS_PATH = os.path.join(DATA_DIR, 'pairs.json')
os.makedirs(DATA_DIR, exist_ok=True)

SPECIAL = ['<unk>', '<pad>', '<bos>', '<eos>', '<sep>']
PAD_ID = 1
VOCAB_SIZE = 1500
MAX_LEN = 256


def tokenize(text):
    return re.findall(r'[А-Яа-яЁёA-Za-z0-9]+|[.,!?;:\u2014\u2013\-()«»"\']|<sep>', text.lower())


class PairDataset(Dataset):
    def __init__(self, pairs, stoi):
        self.rows = []
        for pair in pairs:
            tokens = tokenize(pair['q'] + ' <sep> ' + pair['a'])
            ids = [stoi.get(token, 0) for token in tokens]
            ids = [2] + ids[:MAX_LEN - 2] + [3]
            if len(ids) >= 2:
                self.rows.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate_batch(rows):
    """Pad variable-length examples in a batch so they can be stacked."""
    max_length = max(row.size(0) for row in rows)
    batch = torch.full((len(rows), max_length), PAD_ID, dtype=torch.long)
    for index, row in enumerate(rows):
        batch[index, :row.size(0)] = row
    return batch


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        d_model, n_heads, d_ff, n_layers = 128, 4, 512, 3
        self.token_embedding = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(MAX_LEN, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                           dim_feedforward=d_ff, dropout=0.05,
                                           activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.output = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        causal_mask = torch.triu(torch.ones(ids.size(1), ids.size(1), dtype=torch.bool,
                                            device=ids.device), diagonal=1)
        padding_mask = ids.eq(PAD_ID)
        x = self.encoder(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.output(x)


class Trainer:
    def __init__(self):
        self.lock = threading.RLock()
        self.running = False
        self.stop_requested = False
        self.status = 'idle'
        self.epoch = 0
        self.total_epochs = 0
        self.loss = None
        self.message = 'Готов к обучению'
        self.pairs = []
        self.vocab = {}
        self.model = Transformer()
        self.load()

    def rebuild_vocab(self):
        vocab = {token: index for index, token in enumerate(SPECIAL)}
        next_id = len(SPECIAL)
        for pair in self.pairs:
            for token in tokenize(pair['q'] + ' ' + pair['a']):
                if token not in vocab and next_id < VOCAB_SIZE:
                    vocab[token] = next_id
                    next_id += 1
        self.vocab = vocab

    def save(self):
        with self.lock:
            cpu_model = self.model.cpu()
            torch.save({'model': cpu_model.state_dict(), 'vocab': self.vocab,
                        'loss': self.loss, 'config': {'d_model': 128, 'n_heads': 4,
                                                      'd_ff': 512, 'n_layers': 3}},
                       MODEL_PATH)
            with open(PAIRS_PATH, 'w', encoding='utf-8') as file:
                json.dump(self.pairs, file, ensure_ascii=False)

    def load(self):
        if os.path.exists(PAIRS_PATH):
            try:
                with open(PAIRS_PATH, 'r', encoding='utf-8') as file:
                    self.pairs = json.load(file)
            except Exception:
                self.pairs = []
        self.rebuild_vocab()
        if os.path.exists(MODEL_PATH):
            try:
                checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
                self.model.load_state_dict(checkpoint['model'])
                self.vocab = checkpoint.get('vocab', self.vocab)
                self.loss = checkpoint.get('loss')
                self.message = 'Модель загружена с диска'
            except Exception as exc:
                self.message = 'Не удалось загрузить чекпоинт: ' + str(exc)

    def public_state(self):
        return {'running': self.running, 'status': self.status,
                'epoch': self.epoch, 'total_epochs': self.total_epochs,
                'loss': self.loss, 'pairs': len(self.pairs),
                'vocab': len(self.vocab), 'message': self.message,
                'parameters': sum(parameter.numel() for parameter in self.model.parameters())}

    def add_pairs(self, items):
        added = 0
        for item in items:
            q = str(item.get('q', '')).strip()
            a = str(item.get('a', '')).strip()
            if q and a:
                self.pairs.append({'q': q, 'a': a})
                added += 1
        self.rebuild_vocab()
        self.save()
        return added

    def start(self, epochs):
        if self.running:
            return False
        if not self.pairs:
            self.message = 'Добавьте пары для обучения'
            return False
        self.stop_requested = False
        self.running = True
        self.status = 'training'
        self.total_epochs = max(1, min(int(epochs), 100))
        self.epoch = 0
        threading.Thread(target=self.train_loop, daemon=True).start()
        return True

    def stop(self):
        self.stop_requested = True
        self.message = 'Остановка запрошена'

    def train_loop(self):
        try:
            self.rebuild_vocab()
            dataset = PairDataset(self.pairs, self.vocab)
            if len(dataset) == 0:
                self.status = 'error'
                self.message = 'Нет примеров для обучения'
                return

            loader = DataLoader(dataset, batch_size=4, shuffle=True,
                                collate_fn=collate_batch)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(device)
            self.model.train()
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4,
                                          weight_decay=0.01)

            for epoch in range(1, self.total_epochs + 1):
                if self.stop_requested:
                    break
                total_loss = 0.0
                batches = 0
                for batch in loader:
                    if self.stop_requested:
                        break
                    batch = batch.to(device)
                    inputs = batch[:, :-1]
                    targets = batch[:, 1:]
                    optimizer.zero_grad(set_to_none=True)
                    logits = self.model(inputs)
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1),
                        ignore_index=PAD_ID)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    total_loss += float(loss.detach().cpu())
                    batches += 1
                    time.sleep(0.001)

                self.epoch = epoch
                self.loss = total_loss / max(batches, 1)
                self.message = f'Эпоха {epoch}/{self.total_epochs}, loss={self.loss:.4f}'
                self.save()
        except Exception as exc:
            self.status = 'error'
            self.message = 'Ошибка обучения: ' + str(exc)
        finally:
            self.running = False
            if self.stop_requested:
                self.status = 'stopped'
                self.message = 'Обучение остановлено'
            elif self.status != 'error':
                self.status = 'ready'
                self.message = 'Обучение завершено'
            self.save()

    def generate(self, prompt, max_new=80):
        ids = [2] + [self.vocab.get(token, 0) for token in tokenize(prompt)[-MAX_LEN + 10:]]
        ids = torch.tensor([ids], dtype=torch.long)
        reverse_vocab = {value: key for key, value in self.vocab.items()}
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        self.model.eval()
        result = []
        with torch.no_grad():
            for _ in range(max_new):
                context = ids[:, -MAX_LEN:].to(device)
                logits = self.model(context)[0, -1] / 0.7
                top = torch.topk(logits, 20)
                probabilities = torch.softmax(top.values, dim=-1)
                next_id = top.indices[torch.multinomial(probabilities, 1)].item()
                if next_id == 3:
                    break
                result.append(next_id)
                ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)

        output = [reverse_vocab[id] for id in result
                  if reverse_vocab.get(id) not in SPECIAL]
        text = ''
        no_before = {'.', ',', '!', '?', ';', ':', '—', '–', ')', '»', '"', "'"}
        no_after = {'(', '«', '"', "'"}
        for index, token in enumerate(output):
            if index == 0:
                text += token
            elif token in no_before or output[index - 1] in no_after:
                text += token
            else:
                text += ' ' + token
        if text and text[-1] not in '.!?':
            text += '.'
        return (text[:1].upper() + text[1:] if text else '…')


trainer = Trainer()


@app.route('/')
def index():
    return send_file('V7 Server Chat.html')


@app.route('/api/status')
def status():
    return jsonify(trainer.public_state())


@app.route('/api/pairs', methods=['GET', 'POST', 'DELETE'])
def pairs_api():
    if request.method == 'GET':
        return jsonify(trainer.pairs)
    if request.method == 'DELETE':
        trainer.pairs = []
        trainer.rebuild_vocab()
        trainer.save()
        return jsonify({'ok': True})
    body = request.get_json(silent=True) or {}
    items = body.get('pairs', [])
    if isinstance(body.get('q'), str) and isinstance(body.get('a'), str):
        items = [{'q': body['q'], 'a': body['a']}]
    added = trainer.add_pairs(items)
    return jsonify({'added': added, 'pairs': len(trainer.pairs)})


@app.route('/api/train', methods=['POST'])
def train_api():
    body = request.get_json(silent=True) or {}
    if trainer.start(body.get('epochs', 30)):
        return jsonify({'ok': True})
    return jsonify({'ok': False, 'message': trainer.message}), 409


@app.route('/api/stop', methods=['POST'])
def stop_api():
    trainer.stop()
    return jsonify({'ok': True})


@app.route('/api/chat', methods=['POST'])
def chat_api():
    body = request.get_json(silent=True) or {}
    return jsonify({'answer': trainer.generate(body.get('message', ''))})


@app.route('/api/model/download')
def download_model():
    if not os.path.exists(MODEL_PATH):
        return jsonify({'error': 'Модель ещё не сохранена'}), 404
    return send_file(MODEL_PATH, as_attachment=True, download_name='chatai-v7-server.pt')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), threaded=True)
