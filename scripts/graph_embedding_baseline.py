"""
19th model family: a message-passing graph neural network (GNN) operating
directly on repeat-unit atomic connectivity, rather than a fixed fingerprint
or descriptor vector, implemented in plain PyTorch (no external graph
library) to avoid a fragile dependency chain. This is the representation
type the Discussion (Section 4) already names as untested in this paper's
main eighteen-model benchmark.

Each repeat unit's SMILES is parsed into an atom-feature matrix (atomic
number, degree, formal charge, aromaticity, ring membership, hybridization,
one-hot) and a bond adjacency matrix (RDKit bond order as edge weight);
attachment-point atoms (SMILES "*") are kept as a distinct atom type so the
network can see where the repeat unit connects to itself. A small number of
message-passing rounds (mean neighbor aggregation + a learned linear
transform + ReLU) update every atom's embedding, followed by mean-pooling
over atoms (graph-level readout) and a two-layer MLP regression head.
Blends/copolymers use the same measured-composition-weighted average of
each component's own graph embedding already used for the fingerprint and
descriptor representations (Section 2.2), for consistency with the rest of
this benchmark.

Trained per gas on Dataset A, evaluated once on the real external holdout,
exactly like the other eighteen model families -- no retraining, no
holdout-based model or hyperparameter selection.
"""
import re
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit import RDLogger
import sys
sys.path.insert(0, 'scripts')
from benchmark_models import GASES, metrics
from parse_multicomp import parse_entry

RDLogger.DisableLog('rdApp.*')
torch.manual_seed(0)

ATOM_LIST = ['C', 'N', 'O', 'F', 'Si', 'S', 'Cl', 'Br', 'I', '*']
HYBRID_LIST = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
               Chem.rdchem.HybridizationType.SP3]


def atom_features(atom):
    sym = atom.GetSymbol()
    sym_oh = [1.0 if sym == a else 0.0 for a in ATOM_LIST]
    if sum(sym_oh) == 0:
        sym_oh[0] = 1.0  # fold any unseen heavy atom into carbon bucket
    hyb = atom.GetHybridization()
    hyb_oh = [1.0 if hyb == h else 0.0 for h in HYBRID_LIST]
    extra = [
        atom.GetDegree() / 4.0,
        float(atom.GetFormalCharge()),
        1.0 if atom.GetIsAromatic() else 0.0,
        1.0 if atom.IsInRing() else 0.0,
        atom.GetTotalNumHs() / 4.0,
    ]
    return sym_oh + hyb_oh + extra


N_FEATS = len(ATOM_LIST) + len(HYBRID_LIST) + 5


def mol_to_graph(smi):
    s = smi.strip()
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    n = m.GetNumAtoms()
    if n == 0:
        return None
    X = np.zeros((n, N_FEATS), dtype=np.float32)
    for i, atom in enumerate(m.GetAtoms()):
        X[i] = atom_features(atom)
    A = np.zeros((n, n), dtype=np.float32)
    for bond in m.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        w = bond.GetBondTypeAsDouble()
        A[i, j] = w
        A[j, i] = w
    return torch.tensor(X), torch.tensor(A)


class GNNEncoder(nn.Module):
    def __init__(self, in_feats, hidden=64, n_layers=3):
        super().__init__()
        self.in_proj = nn.Linear(in_feats, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.n_layers = n_layers

    def forward(self, X, A):
        h = torch.relu(self.in_proj(X))
        deg = A.sum(dim=1, keepdim=True).clamp(min=1.0)
        for layer in self.layers:
            msg = (A @ h) / deg
            h = torch.relu(layer(msg) + h)
        return h.mean(dim=0)


class GNNRegressor(nn.Module):
    def __init__(self, in_feats, hidden=64):
        super().__init__()
        self.encoder = GNNEncoder(in_feats, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, graphs_and_weights):
        embs = []
        for w, (X, A) in graphs_and_weights:
            embs.append(w * self.encoder(X, A))
        pooled = torch.stack(embs).sum(dim=0)
        return self.head(pooled).squeeze()


def entry_to_components(smiles_field):
    s = smiles_field.strip()
    if '|' in s or any(k in s for k in ['COPOLYMER', 'BLEND', 'GRAFT', 'PRECURSOR']):
        return parse_entry(s)
    return [(1.0, s)]


def build_graph_cache(smiles_list):
    cache = {}
    for s in smiles_list:
        comps = entry_to_components(s)
        parsed = []
        ok = True
        for w, smi in comps:
            g = mol_to_graph(smi)
            if g is None:
                ok = False
                break
            parsed.append((w, g))
        if ok:
            cache[s] = parsed
    return cache


def train_one_gas(X_train_list, y_train, epochs=60, lr=1e-3):
    model = GNNRegressor(N_FEATS)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    y_t = torch.tensor(y_train, dtype=torch.float32)
    idx = np.arange(len(y_train))
    for epoch in range(epochs):
        rng = np.random.default_rng(epoch)
        rng.shuffle(idx)
        total = 0.0
        for i in idx:
            opt.zero_grad()
            pred = model(X_train_list[i])
            loss = loss_fn(pred, y_t[i])
            loss.backward()
            opt.step()
            total += loss.item()
    return model


def predict(model, graphs_list):
    model.eval()
    preds = []
    with torch.no_grad():
        for g in graphs_list:
            preds.append(model(g).item())
    return np.array(preds)


def main():
    trainA = pd.read_csv('data/barnett_datasetA_imputed_all.csv')
    dup = pd.read_csv('data/holdout_literature_extracted_with_dupstatus.csv')
    holdout = dup[dup['DuplicateStatus'] != 'fully_duplicate'].reset_index(drop=True)

    print('Building molecular graphs for Dataset A and the holdout...', flush=True)
    train_cache = build_graph_cache(trainA['Smiles'].astype(str).unique())
    holdout_cache = build_graph_cache(holdout['Smiles'].astype(str).unique())
    print(f'Dataset A: {len(train_cache)}/{trainA["Smiles"].nunique()} unique structures parsed '
          f'| Holdout: {len(holdout_cache)}/{holdout["Smiles"].nunique()} unique structures parsed', flush=True)

    results = {}
    for gas in GASES:
        col = f'log10_{gas}'
        sub = trainA[trainA[col].notna()].copy()
        sub = sub[sub['Smiles'].astype(str).isin(train_cache.keys())]
        X_train_list = [train_cache[s] for s in sub['Smiles'].astype(str)]
        y_train = sub[col].values.astype(np.float32)

        hsub = holdout[holdout[gas].notna()].copy()
        hsub = hsub[hsub['Smiles'].astype(str).isin(holdout_cache.keys())]
        X_test_list = [holdout_cache[s] for s in hsub['Smiles'].astype(str)]
        y_test = np.log10(hsub[gas].values.astype(np.float32))

        if len(X_train_list) < 20 or len(X_test_list) < 5:
            results[gas] = {'note': 'too few parseable rows'}
            continue

        model = train_one_gas(X_train_list, y_train)
        pred = predict(model, X_test_list)
        met = metrics(y_test, pred)
        results[gas] = {
            'n_train': int(len(X_train_list)),
            'n_test': int(len(X_test_list)),
            'R2': met['R2'],
            'MAE': met['MAE'],
        }
        print(gas, 'GNN n_train=%d n_test=%d R2=%.3f MAE=%.3f' %
              (len(X_train_list), len(X_test_list), met['R2'], met['MAE']), flush=True)

    with open('data/graph_embedding_baseline_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote data/graph_embedding_baseline_results.json')


if __name__ == '__main__':
    main()
