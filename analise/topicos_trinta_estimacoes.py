# -*- coding: utf-8 -*-
"""
Modelos de tópicos em trinta estimações.

Estima os modelos com dois e com três tópicos trinta vezes, com sementes
diferentes, alinha os tópicos entre estimações e calcula as médias por década
e por discurso e a concentração de cada categoria do dicionário em cada
tópico.
"""

import os, io, sys, contextlib, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
    exec(_v3[_v3.index("_SIGLAS = {'odm'"):_v3.index('for c in corpus:\n    tn = _normalizar')])
anos = np.array([c['ano'] for c in corpus]); N = len(corpus)
rng = np.random.default_rng(20261010)
pd.set_option('display.width', 250)
PRI = dict(doc_topic_prior=0.1, topic_word_prior=0.01, max_iter=50, learning_method='batch')
N_SEM = 30; NOMES = ['A', 'B', 'C']

vec = CountVectorizer(max_features=800, min_df=4, max_df=0.85, ngram_range=(1, 2))
dtm = vec.fit_transform(textos_tok); vocab = vec.get_feature_names_out()


def alinhar(A, B):
    S = cosine_similarity(A / A.sum(1, keepdims=True), B / B.sum(1, keepdims=True))
    lin, col = linear_sum_assignment(-S)
    return S[lin, col], col


def faixa(v):
    return f"mediana {np.median(v):.2f} [min {v.min():.2f}; max {v.max():.2f}]"


# categorias do dicionario: palavras de cada categoria presentes no vocabulario do modelo
_pal = {}
for cat, termos in DICIONARIOS_V3.items():
    s_ = set()
    for t in termos:
        s_.update(w for w in _normalizar(t).split() if w not in STOP and len(w) >= 3)
    _pal[cat] = [i for i, v in enumerate(vocab) if set(v.split()) <= s_]


def concentracao(componentes):
    """Massa de cada categoria em cada topico, dividida pela media da mesma categoria nos demais topicos."""
    phi = componentes / componentes.sum(axis=1, keepdims=True)
    massa = np.array([[phi[k, idx].sum() for k in range(len(phi))] for idx in _pal.values()])     # categorias x topicos
    return massa / ((massa.sum(axis=1, keepdims=True) - massa) / (massa.shape[1] - 1))


print("=" * 78)
print("MODELO COM DOIS TOPICOS")
print("=" * 78)
m2 = LatentDirichletAllocation(n_components=2, random_state=42, **PRI); th2 = m2.fit_transform(dtm)
for k_ in np.argsort((th2 * anos[:, None]).sum(0) / th2.sum(0)):
    print(f"   {', '.join(vocab[i] for i in m2.components_[k_].argsort()[::-1][:12])} | ano medio {float((th2[:, k_] * anos).sum() / th2[:, k_].sum()):.0f}")

# trinta estimacoes do modelo com dois topicos, alinhadas a de referencia
ordem2 = np.argsort((th2 * anos[:, None]).sum(0) / th2.sum(0)); TH2, CONC2 = [], []
for s in range(N_SEM):
    m = LatentDirichletAllocation(n_components=2, random_state=s, **PRI); th = m.fit_transform(dtm)
    _, col = alinhar(m2.components_[ordem2], m.components_)
    TH2.append(th[:, col]); CONC2.append(concentracao(m.components_[col]))
TH2 = np.array(TH2); CONC2 = np.array(CONC2); dec2 = (anos // 10) * 10
med2 = TH2.mean(axis=0)[:, 1]; dp2 = TH2.std(axis=0)[:, 1]
t63 = pd.DataFrame({'anterior_media': pd.Series(1 - med2).groupby(dec2).mean(), 'recente_media': pd.Series(med2).groupby(dec2).mean(),
                    'dp_entre_estimacoes': pd.Series(dp2).groupby(dec2).mean()}); t63.index.name = 'decada'
print("Peso medio por decada (media de %d estimacoes) e desvio-padrao medio entre estimacoes:" % N_SEM); print(t63.round(3).to_string())
print("Desvio-padrao entre estimacoes, por discurso: media %.3f, maximo %.3f" % (dp2.mean(), dp2.max()))
print("Topico recente (media das estimacoes): primeiro ano com peso >= 0,5:", int(anos[med2 >= 0.5][0]), "| ultimo ano com peso < 0,5:", int(anos[med2 < 0.5][-1]))
print("   por ano: " + ' | '.join(f"{a_}: {med2[int(np.where(anos == a_)[0][0])]:.2f}" for a_ in (1983, 1984, 1985, 1986, 1987, 1988, 1989, 1990, 2017, 2018, 2019, 2020, 2021, 2022, 2023)))
salto2 = np.abs(np.diff(TH2[:, :, 1], axis=1))
print("Ano da maior variacao anual do topico recente, por estimacao:", pd.Series(anos[1:][salto2.argmax(axis=1)]).value_counts().to_dict())
t64 = pd.DataFrame({'anterior_mediana': np.median(CONC2[:, :, 0], axis=0), 'recente_mediana': np.median(CONC2[:, :, 1], axis=0)}, index=list(_pal)).sort_values('recente_mediana')
print("Concentracao de cada categoria nos dois topicos (mediana):"); print(t64.round(2).to_string())
t63.round(4).to_csv(os.path.join(OUT, 'tabela63_dois_topicos_decada_30_estimacoes.csv'), encoding='utf-8-sig')
t64.round(2).to_csv(os.path.join(OUT, 'tabela64_concentracao_categorias_dois_topicos.csv'), encoding='utf-8-sig')
pd.DataFrame({'ano': anos, 'recente_media': med2, 'recente_dp': dp2}).round(4).to_csv(os.path.join(OUT, 'tabela65_dois_topicos_discurso_30_estimacoes.csv'), index=False, encoding='utf-8-sig')

print("\n" + "=" * 78)
print(f"MODELO COM TRES TOPICOS: {N_SEM} ESTIMACOES")
print("=" * 78)
ref = LatentDirichletAllocation(n_components=3, random_state=42, **PRI); th_ref = ref.fit_transform(dtm)
ordem = np.argsort((th_ref * anos[:, None]).sum(0) / th_ref.sum(0))                 # A (mais antigo), B, C (mais recente)
th0 = th_ref[:, ordem]
for j, n in enumerate(NOMES):
    print(f"   {n}: {', '.join(vocab[i] for i in ref.components_[ordem[j]].argsort()[::-1][:12])} | ano medio {float((th0[:, j] * anos).sum() / th0[:, j].sum()):.0f}")
TH, CONC = [], []
for s in range(N_SEM):
    m = LatentDirichletAllocation(n_components=3, random_state=s, **PRI); th = m.fit_transform(dtm)
    _, col = alinhar(ref.components_[ordem], m.components_)
    TH.append(th[:, col]); CONC.append(concentracao(m.components_[col]))
TH = np.array(TH); CONC = np.array(CONC)                                            # sementes x discursos x topicos; sementes x categorias x topicos

ix = {a: int(np.where(anos == a)[0][0]) for a in (1984, 1985, 2018, 2019)}
print("\nReferencia (semente 42): 1984 C %.2f | 1985 A %.2f B %.2f C %.2f | 2018 B %.2f | 2019 A %.2f B %.2f C %.2f" % (
    th0[ix[1984], 2], th0[ix[1985], 0], th0[ix[1985], 1], th0[ix[1985], 2], th0[ix[2018], 1], th0[ix[2019], 0], th0[ix[2019], 1], th0[ix[2019], 2]))
print("Topico C em 1984:", faixa(TH[:, ix[1984], 2]), "| em 1985:", faixa(TH[:, ix[1985], 2]))
print("Topico A em 1985:", faixa(TH[:, ix[1985], 0]), "| em 2019:", faixa(TH[:, ix[2019], 0]))
print("Topico B em 2018:", faixa(TH[:, ix[2018], 1]), "| em 2019:", faixa(TH[:, ix[2019], 1]))
media = TH.mean(axis=0); dp = TH.std(axis=0)
print("Topico A (media das estimacoes) >= 0,10 de 1975 em diante:", {int(a): round(float(v), 2) for a, v in zip(anos, media[:, 0]) if a >= 1975 and v >= 0.10})
print("Topico B (media das estimacoes) < 0,02:", [int(a) for a, v in zip(anos, media[:, 1]) if v < 0.02])
print("Topico B (media das estimacoes), dez menores valores de 1960 em diante:", sorted([(round(float(v), 2), int(a)) for a, v in zip(anos, media[:, 1]) if a >= 1960])[:10])
print("Topico A (media das estimacoes), maiores valores de 1990 em diante:", sorted([(round(float(v), 2), int(a)) for a, v in zip(anos, media[:, 0]) if a >= 1990], reverse=True)[:5])
salto = np.abs(np.diff(TH, axis=1)).max(axis=2); anos_salto = anos[1:]
print("Ano da maior recomposicao de um discurso para o seguinte, por estimacao:", pd.Series(anos_salto[salto.argmax(axis=1)]).value_counts().to_dict())
pos = (-salto).argsort(axis=1).argsort(axis=1) + 1
print("Posicao mediana de 1985 e de 2019 entre as recomposicoes anuais:", int(np.median(pos[:, anos_salto == 1985])), int(np.median(pos[:, anos_salto == 2019])))

dec = pd.Series((anos // 10) * 10)
t61 = pd.DataFrame({f'{n}_media': pd.Series(media[:, j]).groupby(dec.values).mean() for j, n in enumerate(NOMES)})
for j, n in enumerate(NOMES):
    t61[f'{n}_dp_entre_estimacoes'] = pd.Series(dp[:, j]).groupby(dec.values).mean()
t61.index.name = 'decada'
print("\nPeso medio por decada (media das estimacoes) e desvio-padrao medio entre estimacoes:"); print(t61.round(3).to_string())
ant = anos <= 1980
print("Desvio-padrao medio entre estimacoes, discursos de 1946-1980: A %.2f B %.2f C %.2f | de 1981 em diante: A %.2f B %.2f C %.2f" % (*dp[ant].mean(axis=0), *dp[~ant].mean(axis=0)))
t61.round(4).to_csv(os.path.join(OUT, 'tabela61_topicos_decada_30_estimacoes.csv'), encoding='utf-8-sig')
t62 = pd.DataFrame({'ano': anos, **{f'{n}_media': media[:, j] for j, n in enumerate(NOMES)}, **{f'{n}_dp': dp[:, j] for j, n in enumerate(NOMES)},
                    **{f'{n}_referencia': th0[:, j] for j, n in enumerate(NOMES)}})
t62.round(4).to_csv(os.path.join(OUT, 'tabela62_topicos_discurso_30_estimacoes.csv'), index=False, encoding='utf-8-sig')

t59 = pd.DataFrame({f'{n}_{q}': f(CONC[:, :, j], axis=0) for j, n in enumerate(NOMES)
                    for q, f in (('mediana', np.median), ('p10', lambda x, axis: np.percentile(x, 10, axis=axis)), ('p90', lambda x, axis: np.percentile(x, 90, axis=axis)))},
                   index=list(_pal))
print("\nConcentracao de cada categoria do dicionario em cada topico (mediana, percentis 10 e 90):"); print(t59.round(2).to_string())
amp = t59[[f'{n}_mediana' for n in NOMES]]
print("Amplitude (maior/menor mediana) por categoria:"); print((amp.max(axis=1) / amp.min(axis=1)).sort_values().round(2).to_string())
t59.round(2).to_csv(os.path.join(OUT, 'tabela59_concentracao_categorias_30_sementes.csv'), encoding='utf-8-sig')

print("\n" + "=" * 78)
print("O MODELO DEPENDE DA EXTENSAO DOS DISCURSOS?")
print("=" * 78)
n_tok = np.asarray(dtm.sum(axis=1)).ravel(); D = dtm.toarray(); alvo = int(n_tok.min()); cors = []; decs = []
for s in range(10):
    R = np.zeros_like(D)
    for i in range(N):
        esc = rng.choice(np.repeat(np.arange(D.shape[1]), D[i]), size=alvo, replace=False); np.add.at(R[i], esc, 1)
    m = LatentDirichletAllocation(n_components=3, random_state=s, **PRI); th = m.fit_transform(R)
    sim, col = alinhar(ref.components_[ordem], m.components_); th = th[:, col]
    cors.append([np.corrcoef(th[:, j], th0[:, j])[0, 1] for j in range(3)] + list(sim)); decs.append(pd.DataFrame(th, columns=NOMES).groupby(dec.values).mean())
cors = np.array(cors)
print(f"Discursos reduzidos a {alvo} ocorrencias (10 sorteios): correlacao dos pesos por discurso com o modelo de referencia: A {cors[:, 0].mean():.2f}, B {cors[:, 1].mean():.2f}, C {cors[:, 2].mean():.2f}")
print(f"   similaridade dos topicos (cosseno): A {cors[:, 3].mean():.2f}, B {cors[:, 4].mean():.2f}, C {cors[:, 5].mean():.2f}")
print("   peso medio por decada com extensoes igualadas:"); print((sum(decs) / len(decs)).round(2).to_string())
print("\n[OK] tabelas 59, 61 e 62 salvas")
