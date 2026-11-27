# -*- coding: utf-8 -*-
"""
Medida de afastamento do vocabulário sem dependência da extensão do discurso.

A distância entre um discurso e os dez anteriores depende do número de
palavras do discurso: um texto curto usa poucas das palavras da década
anterior e fica mais distante dela, qualquer que seja o seu conteúdo. Este
módulo reduz todos os discursos, por sorteio de palavras, ao tamanho do mais
curto (rarefação), calcula a distância de Jensen-Shannon ou de cosseno sobre
essas amostras, repete o sorteio e toma a média. Também padroniza a série em
desvios-padrão.
"""

import numpy as np
from scipy.spatial.distance import jensenshannon


def preparar(textos_tok, min_df=2):
    """Converte os textos tokenizados em vetores de indices do vocabulario de
    palavras isoladas presentes em ao menos min_df discursos."""
    tokens = [t.split() for t in textos_tok]
    df = {}
    for t in tokens:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    vocab = sorted(w for w, n in df.items() if n >= min_df)
    idx = {w: i for i, w in enumerate(vocab)}
    ids = [np.array([idx[w] for w in t if w in idx]) for t in tokens]
    return ids, vocab


def contagens(amostras, V):
    C = np.zeros((len(amostras), V))
    for i, a in enumerate(amostras):
        np.add.at(C[i], a, 1)
    return C


def dist_jsd(C, janela=10):
    """Raiz da divergencia de Jensen-Shannon (base 2) entre o discurso i e os
    'janela' discursos anteriores somados."""
    n = len(C); d = np.full(n, np.nan)
    for i in range(janela, n):
        p = C[i] / C[i].sum()
        q = C[i - janela:i].sum(axis=0); q = q / q.sum()
        d[i] = jensenshannon(p, q, base=2)
    return d


def dist_cos(C, janela=10, sublinear=True, usar_idf=True):
    """Distancia de cosseno entre o vetor ponderado do discurso i e o
    centroide dos 'janela' discursos anteriores."""
    n = len(C)
    X = np.where(C > 0, 1 + np.log(np.where(C > 0, C, 1)), 0.0) if sublinear else C.astype(float)
    if usar_idf:
        X = X * (np.log((1 + n) / (1 + (C > 0).sum(axis=0))) + 1)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    d = np.full(n, np.nan)
    for i in range(janela, n):
        b = X[i - janela:i].mean(axis=0)
        d[i] = 1 - X[i] @ b / np.linalg.norm(b)
    return d


def rarefeita(ids, V, func, alvo=None, rep=300, semente=42, janela=10, **kw):
    """Media, sobre 'rep' sorteios, da distancia calculada com todos os
    discursos reduzidos a 'alvo' tokens (por omissao, o menor discurso)."""
    alvo = alvo or int(min(len(a) for a in ids))
    rng = np.random.default_rng(semente)
    acc = np.zeros(len(ids))
    for _ in range(rep):
        am = [rng.choice(a, size=alvo, replace=False) for a in ids]
        acc += np.nan_to_num(func(contagens(am, V), janela=janela, **kw))
    out = acc / rep
    out[:janela] = np.nan
    return out


def padronizar(d, mascara=None):
    """Escore z calculado apenas sobre as observacoes da mascara."""
    d = np.asarray(d, dtype=float)
    m = ~np.isnan(d) if mascara is None else (np.asarray(mascara) & ~np.isnan(d))
    z = np.full(len(d), np.nan)
    z[m] = (d[m] - d[m].mean()) / d[m].std()
    return z
