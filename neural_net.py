"""
neural_net.py - Stage 5: a neural network detective (PyTorch autoencoder).

Why an autoencoder?
  We have only 3 criminals, far too few to teach a network "this is fraud".
  So we teach it something easier: what NORMAL customers look like.

How it works:
  1. The network squeezes each customer's 5 numbers down to just 1
     (the encoder), then tries to rebuild the original 5 (the decoder).
     Normal customers differ mainly in one way (how big their transfers
     are), so 1 number is enough to rebuild a normal customer.
  2. An unusual customer can't be rebuilt from 1 number, so the rebuild
     is bad. The size of the mistake (reconstruction error) is the
     oddness score: bigger = more suspicious.

A lesson we learned the hard way (see interview-notes.md):
  Our first version trained on all 200 customers and rebuilt EVERYONE
  perfectly (loss 0.000). It had memorised the strange customers too, so
  it could no longer spot them. The fix is out-of-fold scoring: split the
  customers into 5 groups, and score each group with a network that never
  saw that group. A network can't memorise a customer it never saw.

Like Isolation Forest, it only gets the numbers from features.py. It never
opens answer_key.json.

Run it with:   python neural_net.py
"""

import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from features import build_features

HOW_MANY_TO_FLAG = 5
SEED = 42              # same seed, same networks, same results
FOLDS = 5              # score each fifth of the customers with a network that never saw them
LATENT_SIZE = 1        # the squeeze: 5 numbers -> 1 number -> 5 numbers
EPOCHS = 500           # how many times each network practises on its customers
LEARNING_RATE = 0.01   # how big each learning step is


class Autoencoder(nn.Module):
    def __init__(self, n_features, latent_size=LATENT_SIZE):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, 8), nn.ReLU(), nn.Linear(8, latent_size))
        self.decoder = nn.Sequential(nn.Linear(latent_size, 8), nn.ReLU(), nn.Linear(8, n_features))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train(x, epochs=EPOCHS, learning_rate=LEARNING_RATE):
    """Teach a network to rebuild its input. Returns the model and its loss history."""
    torch.manual_seed(SEED)
    model = Autoencoder(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()  # average squared difference between input and rebuilt input

    losses = []
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), x)
        loss.backward()      # work out how each weight should change
        optimizer.step()     # change the weights a little
        losses.append(loss.item())
    return model, losses


def rebuild_errors(x):
    """Out-of-fold scores: every customer is scored by a network that never saw them."""
    errors = np.zeros(len(x))
    folds = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for train_rows, test_rows in folds.split(x):
        model, _ = train(torch.tensor(x[train_rows], dtype=torch.float32))
        with torch.no_grad():
            unseen = torch.tensor(x[test_rows], dtype=torch.float32)
            errors[test_rows] = ((model(unseen) - unseen) ** 2).mean(dim=1).numpy()
    return errors


def rank_customers(db_file="bank.db"):
    """Return every customer with a rebuild error, most suspicious first."""
    features = build_features(db_file)

    # Put every feature on the same scale (mean 0, spread 1), otherwise
    # "biggest_transfer" (thousands of dollars) would drown out the counts.
    x = StandardScaler().fit_transform(features)

    features["rebuild_error"] = rebuild_errors(x).round(3)
    return features.sort_values("rebuild_error", ascending=False)


def find_suspects(how_many=HOW_MANY_TO_FLAG, db_file="bank.db"):
    """Return the customers the networks rebuild worst, most suspicious first."""
    return rank_customers(db_file).head(how_many)


def main():
    suspects = find_suspects()
    print(f"Autoencoder's top {HOW_MANY_TO_FLAG} suspects, most suspicious first:\n")
    print(suspects.to_string())


if __name__ == "__main__":
    main()
