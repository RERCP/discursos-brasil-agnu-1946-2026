# -*- coding: utf-8 -*-
"""
Escolha do número de tópicos.

Compara modelos de dois a dezesseis tópicos por duas medidas de coerência
(UMass e NPMI), pela estabilidade entre estimações e pela perplexidade em
discursos deixados fora da estimação.
"""

import os, io, json, contextlib, itertools, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold

warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
    exec(_v3[_v3.index('def _coerencia_umass'):_v3.index('print("\\n--- Selecao do numero')])
anos = np.array([c['ano'] for c in corpus]); N = len(corpus)
rng = np.random.default_rng(20261010)
pd.set_option('display.width', 250)
PRI = dict(doc_topic_prior=0.1, topic_word_prior=0.01, max_iter=50, learning_method='batch')

vec = CountVectorizer(max_features=800, min_df=4, max_df=0.85, ngram_range=(1, 2))
dtm = vec.fit_transform(textos_tok); vocab = vec.get_feature_names_out()
dtm_bin = (dtm > 0).astype(int).tocsc(); dfreq = np.asarray(dtm_bin.sum(axis=0)).ravel()


def npmi(top):
    vals = []
    for i in range(1, len(top)):
        for j in range(i):
            co = dtm_bin[:, top[i]].multiply(dtm_bin[:, top[j]]).sum()
            if co == 0: vals.append(-1.0); continue
            pij = co / N
            vals.append(1.0 if pij >= 1 else np.log(pij / (dfreq[top[i]] / N * dfreq[top[j]] / N)) / -np.log(pij))
    return float(np.mean(vals))


def alinhar(A, B):
    S = cosine_similarity(A / A.sum(1, keepdims=True), B / B.sum(1, keepdims=True))
    lin, col = linear_sum_assignment(-S)
    return S[lin, col], col


print("=" * 78)
print("NUMERO DE TOPICOS: GRADE COM k=2 E PERPLEXIDADE FORA DA AMOSTRA")
print("=" * 78)
linhas = []
for k in (2, 3, 4, 5, 6, 8, 10, 12, 16):
    um, npm, comps = [], [], []
    for s in range(10):
        m = LatentDirichletAllocation(n_components=k, random_state=s, **PRI).fit(dtm)
        comps.append(m.components_)
        tops = [c.argsort()[::-1][:10] for c in m.components_]
        um.append(np.mean([_coerencia_umass(t, dtm_bin, dfreq) for t in tops])); npm.append(np.mean([npmi(t) for t in tops]))
    est = [alinhar(comps[a], comps[b])[0].mean() for a, b in itertools.combinations(range(10), 2)]
    # perplexidade em discursos retidos: 5 dobras x 3 sementes
    perp = []
    for s in range(3):
        for tr, te in KFold(n_splits=5, shuffle=True, random_state=s).split(np.arange(N)):
            m = LatentDirichletAllocation(n_components=k, random_state=s, **PRI).fit(dtm[tr])
            perp.append(m.perplexity(dtm[te]))
    # perplexidade com retencao de blocos contiguos de anos (mais exigente em serie temporal)
    perp_b = []
    for te in np.array_split(np.arange(N), 5):
        tr = np.setdiff1d(np.arange(N), te)
        m = LatentDirichletAllocation(n_components=k, random_state=0, **PRI).fit(dtm[tr])
        perp_b.append(m.perplexity(dtm[te]))
    linhas.append({'k': k, 'umass': np.mean(um), 'npmi': np.mean(npm), 'estabilidade': np.mean(est),
                   'perplexidade_cv': np.mean(perp), 'perplexidade_cv_dp': np.std(perp), 'perplexidade_blocos': np.mean(perp_b)})
b1 = pd.DataFrame(linhas)
print(b1.round(3).to_string(index=False))
print("Melhor k por criterio:", {c: int(b1.loc[b1[c].idxmax() if c in ('umass', 'npmi', 'estabilidade') else b1[c].idxmin(), 'k']) for c in ('umass', 'npmi', 'estabilidade', 'perplexidade_cv', 'perplexidade_blocos')})
b1.round(4).to_csv(os.path.join(OUT, 'tabela49_lda_k_com_perplexidade.csv'), index=False, encoding='utf-8-sig')

# o modelo com 2 topicos: o que ele funde?
m2 = LatentDirichletAllocation(n_components=2, random_state=42, **PRI); th2 = m2.fit_transform(dtm)
for k_ in range(2):
    print(f"   k=2, topico {k_}: {', '.join(vocab[i] for i in m2.components_[k_].argsort()[::-1][:10])} | ano medio {float((th2[:, k_] * anos).sum() / th2[:, k_].sum()):.0f}")

