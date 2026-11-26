import numpy as np
import torch
import pandas as pd

AUTHOR_NAMES = {
    "austen": "Jane Austen",
    "bible": "King James Bible (no single author)",
    "blake": "William Blake",
    "bryant": "Sara Cone Bryant",
    "burgess": "Thornton W. Burgess",
    "carroll": "Lewis Carroll",
    "chesterton": "G. K. Chesterton",
    "edgeworth": "Maria Edgeworth",
    "melville": "Herman Melville",
    "milton": "John Milton",
    "shakespeare": "William Shakespeare",
    "whitman": "Walt Whitman",
}


TITLES = {
    "austen-emma.txt": "Emma",
    "austen-persuasion.txt": "Persuasion",
    "austen-sense.txt": "Sense and Sensibility",
    "bible-kjv.txt": "The King James Bible",
    "blake-poems.txt": "Poems",
    "bryant-stories.txt": "Stories to Tell to Children",
    "burgess-busterbrown.txt": "The Adventures of Buster Bear",
    "carroll-alice.txt": "Alice's Adventures in Wonderland",
    "chesterton-ball.txt": "The Ball and the Cross",
    "chesterton-brown.txt": "The Wisdom of Father Brown",
    "chesterton-thursday.txt": "The Man Who Was Thursday",
    "edgeworth-parents.txt": "The Parent's Assistant",
    "melville-moby_dick.txt": "Moby Dick",
    "milton-paradise.txt": "Paradise Lost",
    "shakespeare-caesar.txt": "Julius Caesar",
    "shakespeare-hamlet.txt": "Hamlet",
    "shakespeare-macbeth.txt": "Macbeth",
    "whitman-leaves.txt": "Leaves of Grass",
}


def summarize_files(corpus):
    return pd.DataFrame(
        [
            {
                "file_id": file_id,
                "author": AUTHOR_NAMES[file_id.split("-")[0]],
                "title": TITLES[file_id],
                "characters": len(corpus.raw(file_id)),
            }
            for file_id in corpus.fileids()
        ]
    )


def summarize_authors(files):
    authors = files.groupby("author").agg(
        texts=("file_id", "count"),
        characters=("characters", "sum"),
        titles=("title", "; ".join),
    )
    return authors.sort_values("characters", ascending=False)


def make_sequences(encoded_text, sequence_length, step=1):
    windows = np.lib.stride_tricks.sliding_window_view(encoded_text, sequence_length + 1)[::step]
    return windows[:, :-1], windows[:, -1]


class CharLSTM(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_size=512, num_layers=2, dropout=0.2):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim)
        self.lstm = torch.nn.LSTM(embedding_dim, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.dropout = torch.nn.Dropout(dropout)
        self.output = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        return self.output(self.dropout(out[:, -1]))


def batches(x, y, indices, batch_size, device):
    for start in range(0, len(indices) - batch_size + 1, batch_size):
        idx = np.sort(indices[start:start + batch_size])
        yield (torch.from_numpy(x[idx]).long().to(device, non_blocking=True),
               torch.from_numpy(y[idx]).long().to(device, non_blocking=True))


@torch.no_grad()
def evaluate_loss(model, x, y, device, batch_size=1024):
    model.eval()
    total, correct, n = 0.0, 0, 0
    for xb, yb in batches(x, y, np.arange(len(y)), batch_size, device):
        logits = model(xb)
        total += torch.nn.functional.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
        n += len(yb)
    return total / n, correct / n


def train_model(model, x_train, y_train, x_validation, y_validation, device, epochs, samples_per_epoch,
                batch_size, learning_rate, seed):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running, count = 0.0, 0
        indices = rng.choice(len(y_train), samples_per_epoch, replace=False)
        for xb, yb in batches(x_train, y_train, indices, batch_size, device):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += loss.item()
            count += 1
        val_loss, val_acc = evaluate_loss(model, x_validation[::5], y_validation[::5], device)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": running / count, "validation_loss": val_loss,
                        "validation_accuracy": val_acc, "learning_rate": optimizer.param_groups[0]["lr"]})
        print(history[-1])
    return pd.DataFrame(history)


@torch.no_grad()
def generate_text(model, seed_text, char_to_index, index_to_char, length, temperature, device, seed):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    window = [char_to_index[c] for c in seed_text]
    generated = []
    for _ in range(length):
        logits = model(torch.tensor([window], device=device))[0]
        probs = torch.softmax(logits / temperature, dim=-1)
        next_index = torch.multinomial(probs, 1, generator=generator).item()
        generated.append(index_to_char[next_index])
        window = window[1:] + [next_index]
    return "".join(generated)
