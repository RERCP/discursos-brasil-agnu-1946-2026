# -*- coding: utf-8 -*-
"""
Robustez do modelo de tópicos.

Seleção do número de tópicos por três critérios em dez sementes, estabilidade
dos tópicos dos modelos com três e quatro tópicos entre sementes e
sensibilidade do modelo à lista de exclusão ampliada.
"""

import os, re, itertools
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import adjusted_rand_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
V3 = os.path.join(BASE, "analise", "analise_principal.py")
_src_v3 = open(V3, encoding='utf-8').read()

def _slice_v3(ini, fim):
    return _src_v3[_src_v3.index(ini):_src_v3.index(fim)]

# preambulo do v3: imports, limpeza, periodizacao, stoplist harmonizada,
# dicionarios, corpus e tokenizacao padrao
exec(_src_v3[:_src_v3.index('# 2. Vetorizacao TF-IDF unica')])
exec(_slice_v3("_SIGLAS = {'odm'", 'for c in corpus:\n    tn = _normalizar'))
exec(_slice_v3('def _coerencia_umass', 'print("\\n--- Selecao do numero'))

INSP_DIR = os.path.join(OUT_DIR, 'inspecao_discursos')
os.makedirs(INSP_DIR, exist_ok=True)
anos_arr = np.array(anos)
periodos = [c['periodo'] for c in corpus]


def zscore_valido(dist):
    z = np.full(len(dist), np.nan)
    v = ~np.isnan(dist)
    z[v] = (dist[v] - dist[v].mean()) / dist[v].std()
    return z


def anos_flag(z, limiar):
    return sorted(int(a) for a in anos_arr[np.abs(np.nan_to_num(z)) > limiar])


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


textos_tok_c4 = [tokenizar_v2(c['texto'], STOP_SENSIBILIDADE) for c in corpus]

# ===========================================================================
# selecao de k por tres criterios, media sobre 10 sementes
# ===========================================================================
print("\n" + "=" * 78)
print("LDA: SELECAO DE k POR UMASS, NPMI E ESTABILIDADE (10 sementes)")
print("=" * 78)
SEMENTES = list(range(10))
CANDIDATOS = [2, 3, 4, 5, 6, 8, 10, 11, 12, 14, 16]


def coerencia_npmi(top_idx, dtm_bin_csc, doc_freq, n_docs):
    """NPMI medio das duplas de termos do topico (co-ocorrencia em documento).
    Varia de -1 a 1, e normalizado e, ao contrario do UMass, nao penaliza
    sistematicamente topicos mais especificos."""
    vals = []
    for i in range(1, len(top_idx)):
        for j in range(i):
            wi, wj = top_idx[i], top_idx[j]
            co = dtm_bin_csc[:, wi].multiply(dtm_bin_csc[:, wj]).sum()
            if co == 0:
                vals.append(-1.0)
                continue
            p_ij = co / n_docs
            p_i, p_j = doc_freq[wi] / n_docs, doc_freq[wj] / n_docs
            if p_ij >= 1.0:
                vals.append(1.0)
                continue
            vals.append(np.log(p_ij / (p_i * p_j)) / -np.log(p_ij))
    return float(np.mean(vals))


def estabilidade_par(comp_a, comp_b):
    """Similaridade media entre dois modelos apos alinhar os topicos um a um
    (algoritmo hungaro sobre o cosseno das distribuicoes termo-topico)."""
    A = comp_a / comp_a.sum(axis=1, keepdims=True)
    B = comp_b / comp_b.sum(axis=1, keepdims=True)
    S = cosine_similarity(A, B)
    lin, col = linear_sum_assignment(-S)
    return S[lin, col].mean(), col


def avaliar_k(dtm, vocab_n, candidatos, sementes, top_n=10):
    dtm_bin = (dtm > 0).astype(int).tocsc()
    dfreq = np.asarray(dtm_bin.sum(axis=0)).flatten()
    n_docs = dtm.shape[0]
    linhas = []
    modelos = {}
    for k in candidatos:
        umass, npmi, comps = [], [], []
        for s in sementes:
            lda = LatentDirichletAllocation(n_components=k, random_state=s, doc_topic_prior=0.1,
                                            topic_word_prior=0.01, max_iter=50, learning_method='batch')
            lda.fit(dtm)
            comps.append(lda.components_)
            tops = [comp.argsort()[::-1][:top_n] for comp in lda.components_]
            umass.append(np.mean([_coerencia_umass(t, dtm_bin, dfreq) for t in tops]))
            npmi.append(np.mean([coerencia_npmi(t, dtm_bin, dfreq, n_docs) for t in tops]))
        estab = [estabilidade_par(comps[a], comps[b])[0] for a, b in itertools.combinations(range(len(comps)), 2)]
        modelos[k] = comps
        linhas.append({'k': k, 'umass_media': np.mean(umass), 'umass_dp': np.std(umass),
                       'npmi_media': np.mean(npmi), 'npmi_dp': np.std(npmi),
                       'estabilidade_media': np.mean(estab), 'estabilidade_dp': np.std(estab)})
    return pd.DataFrame(linhas), modelos


vec_lda = CountVectorizer(max_features=800, min_df=4, max_df=0.85, ngram_range=(1, 2))
dtm = vec_lda.fit_transform(textos_tok)
vocab_lda = vec_lda.get_feature_names_out()
r4, modelos_k = avaliar_k(dtm, len(vocab_lda), CANDIDATOS, SEMENTES)
print(r4.round(3).to_string(index=False))
melhor = {crit: int(r4.loc[r4[crit].idxmax(), 'k'])
          for crit in ('umass_media', 'npmi_media', 'estabilidade_media')}
print(f"\nk preferido por criterio: {melhor}")
r4.round(4).to_csv(os.path.join(OUT_DIR, 'tabela39_lda_selecao_k_multicriterio.csv'), index=False, encoding='utf-8-sig')

# ===========================================================================
# estabilidade dos topicos dos modelos com k=3 e k=4 entre sementes
# ===========================================================================
print("\n" + "=" * 78)
print("LDA: ESTABILIDADE DOS TOPICOS DO MODELO FINAL ENTRE SEMENTES")
print("=" * 78)
def estabilidade_modelo(K_FINAL, n_sementes=20):
    """Ajusta o modelo de referencia (semente 42) e compara, topico a topico,
    com n_sementes reestimativas alinhadas pelo algoritmo hungaro."""
    ref = LatentDirichletAllocation(n_components=K_FINAL, random_state=42, doc_topic_prior=0.1,
                                    topic_word_prior=0.01, max_iter=50, learning_method='batch')
    theta_ref = ref.fit_transform(dtm)
    dom_ref = theta_ref.argmax(axis=1)
    sims = {k: [] for k in range(K_FINAL)}
    top10 = {k: [] for k in range(K_FINAL)}
    aris = []
    A = ref.components_ / ref.components_.sum(axis=1, keepdims=True)
    for s in range(n_sementes):
        m = LatentDirichletAllocation(n_components=K_FINAL, random_state=s, doc_topic_prior=0.1,
                                      topic_word_prior=0.01, max_iter=50, learning_method='batch')
        theta = m.fit_transform(dtm)
        B = m.components_ / m.components_.sum(axis=1, keepdims=True)
        S = cosine_similarity(A, B)
        lin, col = linear_sum_assignment(-S)
        for k_ref, k_new in zip(lin, col):
            sims[k_ref].append(S[k_ref, k_new])
            top_ref = set(ref.components_[k_ref].argsort()[::-1][:10])
            top_new = set(m.components_[k_new].argsort()[::-1][:10])
            top10[k_ref].append(len(top_ref & top_new) / 10)
        # topico dominante de cada discurso, com rotulos realinhados ao modelo de referencia
        mapa = {k_new: k_ref for k_ref, k_new in zip(lin, col)}
        aris.append(adjusted_rand_score(dom_ref, np.array([mapa[t] for t in theta.argmax(axis=1)])))
    linhas = []
    for k in range(K_FINAL):
        idx_dom = np.where(dom_ref == k)[0]
        linhas.append({'k_modelo': K_FINAL, 'topico': k,
                       'termos_ref': ', '.join(vocab_lda[i] for i in ref.components_[k].argsort()[::-1][:10]),
                       'cosseno_medio': round(np.mean(sims[k]), 3), 'cosseno_min': round(np.min(sims[k]), 3),
                       'top10_em_comum_medio': round(np.mean(top10[k]), 3),
                       'n_discursos_dominante': len(idx_dom),
                       'ano_mediano_dominante': float(np.median(anos_arr[idx_dom])) if len(idx_dom) else np.nan,
                       'ano_medio_ponderado': round(float((theta_ref[:, k] * anos_arr).sum() / theta_ref[:, k].sum()), 1),
                       'ari_dominante_medio': round(np.mean(aris), 3), 'ari_dominante_min': round(np.min(aris), 3)})
    return pd.DataFrame(linhas)


r5 = pd.concat([estabilidade_modelo(3), estabilidade_modelo(4)], ignore_index=True)
print(r5.drop(columns=['termos_ref']).to_string(index=False))
for _, l in r5.iterrows():
    print(f"  k={l['k_modelo']} T{l['topico']}: {l['termos_ref']}")
r5.to_csv(os.path.join(OUT_DIR, 'tabela40_lda_estabilidade_sementes.csv'), index=False, encoding='utf-8-sig')

# ===========================================================================
# sensibilidade da selecao de k ao vocabulario e a camada 4
# ===========================================================================
print("\n" + "=" * 78)
print("LDA: SENSIBILIDADE DA SELECAO DE k AO VOCABULARIO E A STOPLIST")
print("=" * 78)
linhas_r6 = []
configs = [(500, 4, textos_tok, 'padrao'), (800, 4, textos_tok, 'padrao'), (1500, 4, textos_tok, 'padrao'),
           (800, 2, textos_tok, 'padrao'), (1500, 2, textos_tok, 'padrao'),
           (800, 4, textos_tok_c4, 'com C4')]
for mf, md, txts, rot in configs:
    v = CountVectorizer(max_features=mf, min_df=md, max_df=0.85, ngram_range=(1, 2))
    d = v.fit_transform(txts)
    res, _ = avaliar_k(d, mf, CANDIDATOS, SEMENTES[:5])
    escolhas = {crit: int(res.loc[res[crit].idxmax(), 'k'])
                for crit in ('umass_media', 'npmi_media', 'estabilidade_media')}
    linhas_r6.append({'max_features': mf, 'min_df': md, 'stoplist': rot, **{f'k_{c}': v_ for c, v_ in escolhas.items()}})
    print(f"  max_features={mf:5d} min_df={md} stoplist={rot:7s} -> {escolhas}")
r6 = pd.DataFrame(linhas_r6)
r6.to_csv(os.path.join(OUT_DIR, 'tabela41_lda_sensibilidade_vocabulario.csv'), index=False, encoding='utf-8-sig')

print("\n[OK] tabelas 39 a 41 salvas")
