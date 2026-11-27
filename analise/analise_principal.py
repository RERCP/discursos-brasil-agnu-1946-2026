# -*- coding: utf-8 -*-
"""
Análise principal.

Prepara o corpus de 81 discursos e calcula as medidas que os demais programas
reaproveitam:
  1. afastamento do vocabulário de cada discurso em relação aos dez anteriores,
     com rarefação para eliminar o efeito da extensão do texto, expresso em
     desvios-padrão (score), com a classificação das rupturas a partir de 1961;
  2. teste dos primeiros discursos de cada presidente;
  3. posição de cada categoria do dicionário na série, com testes de postos e
     reamostragem por mandato presidencial;
  4. modelo de tópicos de referência (alocação latente de Dirichlet) e sua
     correspondência com as categorias do dicionário.

Os programas seguintes executam o trecho deste arquivo que antecede o
comentário de abertura da seção 2 (vetorização TF-IDF). Esse comentário serve
de marcador e não deve ser removido.
"""

import os, re, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import wilcoxon, rankdata
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
# Corpus com os 81 discursos de abertura do Debate Geral, de 1946 a 2026.
CORPUS_JSON = os.path.join(BASE, "corpus_brasil_onu_1946_2026_COMPLETO.json")
OUT_DIR = os.path.join(BASE, "analise")
FIG_DIR = os.path.join(BASE, "figuras")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Funcoes de limpeza, periodos, lista de exclusao e dicionario tematico
# ---------------------------------------------------------------------------
exec(open(os.path.join(OUT_DIR, 'funcoes_corpus.py'), encoding='utf-8').read())

# A camada 1 da lista de exclusao recebe os paradigmas completos das classes
# fechadas (lista_exclusao.py). A camada 4, de substantivos de sentido generico,
# fica fora da lista principal e e usada so na analise de sensibilidade.
import sys as _sys
_sys.path.insert(0, OUT_DIR)
from lista_exclusao import construir as _construir
_C1, _C2, _C3, _C4 = _construir(_C1, _C2, _C3, _C4)
STOP = _C1 | _C2 | _C3
STOP_SENSIBILIDADE = _C1 | _C2 | _C3 | _C4

def holm(pvals):
    """Correcao de Holm-Bonferroni para comparacoes multiplas."""
    ordem = np.argsort(pvals)
    m = len(pvals)
    aj = np.empty(m)
    maior = 0.0
    for i, idx in enumerate(ordem):
        v = (m - i) * pvals[idx]
        maior = max(maior, v)
        aj[idx] = min(maior, 1.0)
    return aj

print("=" * 78)
print("PARTE 1: CLASSIFICACAO DE RUPTURA POR DESVIO-PADRAO (JANELA MOVEL)")
print("=" * 78)

with open(CORPUS_JSON, encoding='utf-8') as f:
    raw = json.load(f)['discursos']

corpus = sorted([{
    'ano':     int(d['ano']),
    'periodo': periodo(int(d['ano'])),
    'texto':   limpar(d['texto']),
} for d in raw], key=lambda x: x['ano'])

anos = [c['ano'] for c in corpus]
print(f"[OK] {len(corpus)} discursos, {anos[0]}-{anos[-1]} "
      f"({'um por ano' if len(corpus) == anos[-1] - anos[0] + 1 else 'com lacunas'})")

def tokenizar_v2(texto, stop):
    """Tokenizador: hifen vira
    espaco, faixa acentuada completa, sem limiar arbitrario de comprimento,
    com a stoplist padrao (C1-C3) removida antes da vetorizacao."""
    t = texto.lower().replace('-', ' ')
    t = re.sub(r'[^a-zà-ÿ\s]', ' ', t)
    return ' '.join(w for w in t.split() if w not in stop and len(w) >= 3)

textos_tok = [tokenizar_v2(c['texto'], STOP) for c in corpus]
print(f"[OK] Stoplist padrao (C1-C3, sem C4): {len(STOP)} termos")

# ---------------------------------------------------------------------------
# 2. Vetorizacao TF-IDF unica para toda a serie -- MEDIDA INGENUA. E a
#    distancia de cosseno ao centroide dos dez discursos anteriores, sem
#    controle de extensao. Fica aqui apenas para documentar o confundidor:
#    ela depende mecanicamente do numero de palavras do discurso e NAO e
#    usada na classificacao (ver medida_afastamento.py).
# ---------------------------------------------------------------------------
vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 3), min_df=2, sublinear_tf=True)
M = vec.fit_transform(textos_tok).toarray()


def distancia_baseline(M, janela):
    """Distancia (1 - similaridade de cosseno) entre o vetor do discurso i e
    o centroide dos 'janela' discursos imediatamente anteriores."""
    dist = np.full(len(M), np.nan)
    for i in range(janela, len(M)):
        baseline = M[i - janela:i].mean(axis=0, keepdims=True)
        dist[i] = 1 - cosine_similarity(M[i:i + 1], baseline)[0, 0]
    return dist


anos_np = np.array(anos)
n_tok = np.array([len(t.split()) for t in textos_tok])
JANELA = 10
CORTE = 1961          # a classificacao interpretada comeca em 1961 (ver secao de traducoes)
classif = np.arange(len(corpus)) >= JANELA
m61 = classif & (anos_np >= CORTE)
dist_ingenua = distancia_baseline(M, JANELA)
rho_i, p_i = stats.spearmanr(dist_ingenua[classif], n_tok[classif])
print(f"\n[CONFUNDIDOR DE EXTENSAO] Medida ingenua (cosseno sobre TF-IDF, sem controle): "
      f"Spearman com o numero de tokens = {rho_i:.3f} (p={p_i:.1e}). Discursos curtos parecem distantes "
      f"e discursos longos parecem proximos, qualquer que seja o conteudo.")

# ---------------------------------------------------------------------------
# 3. Medida principal: divergencia de Jensen-Shannon com rarefacao. Todos os
#    discursos sao reduzidos ao numero de tokens do menor, por sorteio
#    aleatorio sem reposicao, e a distancia e a media de 300 sorteios.
# ---------------------------------------------------------------------------
from medida_afastamento import preparar, dist_jsd, dist_cos, rarefeita, padronizar
ids_uni, vocab_uni = preparar(textos_tok)
V_UNI = len(vocab_uni)
ALVO = int(min(len(a) for a in ids_uni))
REP = 300
print(f"[OK] Rarefacao: {V_UNI} palavras no vocabulario, todos os discursos reduzidos a {ALVO} tokens, {REP} sorteios")

dist = rarefeita(ids_uni, V_UNI, dist_jsd, rep=REP, semente=42, janela=JANELA)            # principal
dist_cos_rar = rarefeita(ids_uni, V_UNI, dist_cos, rep=REP, semente=42, janela=JANELA)     # verificacao 1
b1_, b0_, *_ = stats.linregress(np.log(n_tok[m61]), dist_ingenua[m61])
dist_residuo = np.full(len(corpus), np.nan)                                                # verificacao 2
dist_residuo[classif] = dist_ingenua[classif] - (b0_ + b1_ * np.log(n_tok[classif]))

z_full = padronizar(dist, classif)       # serie completa, 1956 em diante
z = padronizar(dist, m61)                # principal, 1961 em diante
z_cos = padronizar(dist_cos_rar, m61)
z_res = padronizar(dist_residuo, m61)

print("\n--- Correlacao de cada medida com a extensao do discurso (1961 em diante) ---")
for nome_, d_ in [('ingenua (sem controle)', dist_ingenua), ('Jensen-Shannon rarefeita (principal)', dist),
                  ('cosseno TF-IDF rarefeito', dist_cos_rar), ('ingenua, residuo em log(tokens)', dist_residuo)]:
    r_, p_ = stats.spearmanr(d_[m61], n_tok[m61])
    print(f"  {nome_:38s} Spearman = {r_:6.3f} (p={p_:.4f})")

# ---------------------------------------------------------------------------
# 3b. Normalidade da medida principal e criterio por percentil
# ---------------------------------------------------------------------------
print("\n--- Normalidade da distancia principal (1961 em diante) ---")
shapiro_stat, shapiro_p = stats.shapiro(dist[m61])
print(f"Assimetria: {stats.skew(dist[m61]):.3f} | Shapiro-Wilk: W={shapiro_stat:.3f}, p={shapiro_p:.4f} "
      f"({'rejeita' if shapiro_p < 0.05 else 'nao rejeita'} a normalidade)")
p05, p95 = np.percentile(dist[m61], [5, 95])
ruptura_percentil = m61 & ((dist <= p05) | (dist >= p95))

# ---------------------------------------------------------------------------
# 4. Classificacao
# ---------------------------------------------------------------------------
tab = pd.DataFrame({
    'ano': anos, 'periodo': [c['periodo'] for c in corpus], 'tokens': n_tok,
    'dist_ingenua': dist_ingenua, 'dist_jsd_rarefeita': dist, 'dist_cos_rarefeita': dist_cos_rar,
    'dist_ingenua_residuo': dist_residuo,
    'z_serie_completa': z_full, 'z': z, 'z_cos_rarefeita': z_cos, 'z_residuo': z_res,
    'ruptura_percentil': ruptura_percentil,
})
anos_sem_baseline = [a for a in anos if a < anos[JANELA]]
print(f"\n[LIMITACAO ESTRUTURAL] Anos sem linha de base completa, fora da classificacao: "
      f"{anos_sem_baseline[0]}-{anos_sem_baseline[-1]} ({len(anos_sem_baseline)} discursos).")


def _lista(serie, lim, sinal):
    s_ = np.nan_to_num(np.asarray(serie))
    return [int(a) for a in anos_np[(s_ > lim) if sinal > 0 else (s_ < -lim)]]


print("\n" + "=" * 78)
print(f"ANOS CLASSIFICADOS (medida principal, padronizada de {CORTE} em diante)")
print("=" * 78)
for limiar in (1.5, 2.0, 2.5):
    print(f"  z > {limiar}: {_lista(z, limiar, 1)} | z < -{limiar}: {_lista(z, limiar, -1)}")
print("  criterio por percentil (5% mais distantes / 5% mais proximos):",
      [int(a) for a in anos_np[m61 & (dist >= p95)]], "/", [int(a) for a in anos_np[m61 & (dist <= p05)]])
print("  verificacao, cosseno TF-IDF rarefeito:  z > 1,5:", _lista(z_cos, 1.5, 1), "| z < -1,5:", _lista(z_cos, 1.5, -1))
print("  verificacao, residuo da medida ingenua: z > 1,5:", _lista(z_res, 1.5, 1), "| z < -1,5:", _lista(z_res, 1.5, -1))
print(f"  serie completa (1956 em diante): z > 1,5: {_lista(z_full, 1.5, 1)} | z < -1,5: {_lista(z_full, 1.5, -1)} "
      f"| 1956-58: {[round(float(v_), 2) for v_ in z_full[(anos_np >= 1956) & (anos_np <= 1958)]]}")
ordem_ = tab.loc[m61].sort_values('z', ascending=False)
print("  dez mais distantes:", [(int(a), round(float(v_), 2)) for a, v_ in zip(ordem_['ano'].head(10), ordem_['z'].head(10))])
print("  dez mais proximos: ", [(int(a), round(float(v_), 2)) for a, v_ in zip(ordem_['ano'].tail(10)[::-1], ordem_['z'].tail(10)[::-1])])
print("  media por decada:", tab.loc[m61].groupby((tab.loc[m61, 'ano'] // 10) * 10)['z'].mean().round(2).to_dict())

# ---------------------------------------------------------------------------
# 5. Trocas de governo: o primeiro discurso de cada presidente
# ---------------------------------------------------------------------------
PRIMEIROS = {1961: 'João Goulart', 1964: 'Castello Branco', 1967: 'Costa e Silva', 1970: 'Emílio Médici',
             1974: 'Ernesto Geisel', 1979: 'João Figueiredo', 1985: 'José Sarney', 1990: 'Fernando Collor',
             1993: 'Itamar Franco', 1995: 'Fernando Henrique Cardoso', 2003: 'Lula da Silva', 2011: 'Dilma Rousseff',
             2016: 'Michel Temer', 2019: 'Jair Bolsonaro', 2023: 'Lula da Silva'}
tab['primeiro_discurso_presidente'] = tab['ano'].isin(PRIMEIROS)
print("\n" + "=" * 78)
print("PRIMEIRO DISCURSO DE CADA PRESIDENTE")
print("=" * 78)
prim = tab['primeiro_discurso_presidente'].values & m61
dem = m61 & ~tab['primeiro_discurso_presidente'].values
linhas_p = []
for nome_, zz_ in [('Jensen-Shannon rarefeita (principal)', z), ('cosseno TF-IDF rarefeito', z_cos), ('residuo da medida ingenua', z_res)]:
    _, p_all = stats.mannwhitneyu(zz_[prim], zz_[dem], alternative='greater')
    s19 = prim & (anos_np != 2019)
    _, p_s19 = stats.mannwhitneyu(zz_[s19], zz_[dem], alternative='greater')
    linhas_p.append({'medida': nome_, 'media_primeiros': round(float(zz_[prim].mean()), 3), 'media_demais': round(float(zz_[dem].mean()), 3),
                     'p_mann_whitney': round(p_all, 4), 'media_primeiros_sem_2019': round(float(zz_[s19].mean()), 3), 'p_sem_2019': round(p_s19, 4),
                     'primeiros_acima_de_1_5': [int(a) for a in anos_np[prim & (zz_ > 1.5)]]})
teste_primeiros = pd.DataFrame(linhas_p)
print(teste_primeiros.to_string(index=False))
tab_primeiros = pd.DataFrame({'ano': list(PRIMEIROS), 'presidente': list(PRIMEIROS.values()),
                              'z': [round(float(z[anos_np == a][0]), 2) for a in PRIMEIROS],
                              'z_cos_rarefeita': [round(float(z_cos[anos_np == a][0]), 2) for a in PRIMEIROS],
                              'z_residuo': [round(float(z_res[anos_np == a][0]), 2) for a in PRIMEIROS],
                              'tokens': [int(n_tok[anos_np == a][0]) for a in PRIMEIROS]})
print(tab_primeiros.to_string(index=False))
n_top2 = 2
print(f"Probabilidade de os dois discursos mais distantes serem ambos primeiros discursos, ao acaso: "
      f"{(prim.sum() / m61.sum()) * ((prim.sum() - 1) / (m61.sum() - 1)):.3f}")

tab.round(5).to_csv(os.path.join(OUT_DIR, 'tabela25_ruptura_datadriven.csv'), index=False, encoding='utf-8-sig')
tab_primeiros.to_csv(os.path.join(OUT_DIR, 'tabela51_primeiros_discursos.csv'), index=False, encoding='utf-8-sig')
teste_primeiros.to_csv(os.path.join(OUT_DIR, 'tabela52_teste_primeiros_discursos.csv'), index=False, encoding='utf-8-sig')
print("\n[OK] tabela25, tabela51 e tabela52 salvas em Dados/")

# ===========================================================================
# PARTE 2 -- Posicao das categorias no nivel do discurso: teste de Friedman
# com um bloco por discurso (n=81).
# ===========================================================================
print("\n" + "=" * 78)
print(f"PARTE 2 -- H1 NO NIVEL DO DISCURSO (n={len(corpus)} blocos, nao 9 periodos)")
print("=" * 78)

_SIGLAS = {'odm', 'ods', 'omc', 'pib', 'cop'}
_SUF = r'(?:e?s|a|as|o|os)?'
_cache_pat = {}

def _normalizar(t):
    t = t.lower().replace('-', ' ')
    return re.sub(r'\s+', ' ', t).strip()

def _padrao(termo):
    if termo not in _cache_pat:
        t = _normalizar(termo)
        corpo = r'\s+'.join(re.escape(p) for p in t.split(' '))
        suf = '' if t in _SIGLAS else _SUF
        _cache_pat[termo] = re.compile(r'(?<![a-zà-ÿ])' + corpo + suf + r'(?![a-zà-ÿ])')
    return _cache_pat[termo]

def contar_categoria(texto_norm, termos):
    """Ocorrencias disjuntas da categoria (intervalos fundidos)."""
    spans = []
    for t in termos:
        spans.extend((m.start(), m.end()) for m in _padrao(t).finditer(texto_norm))
    if not spans:
        return 0
    spans.sort()
    n_, fim = 1, spans[0][1]
    for s, e in spans[1:]:
        if s < fim:
            fim = max(fim, e)
        else:
            n_ += 1
            fim = e
    return n_

for c in corpus:
    tn = _normalizar(c['texto'])
    n_pal = max(len(c['texto'].split()), 1)
    for cat, termos in DICIONARIOS_V3.items():
        c[f'v3__{cat}'] = contar_categoria(tn, termos) / n_pal * 1000

df_disc = pd.DataFrame(corpus)
COMPOSTO = 'Paz e Segurança (composto)'
partes_compostas = ['Multilateralismo Ativo', 'Desarmamento e Não-Proliferação']
cols_v3 = [f'v3__{c}' for c in DICIONARIOS_V3]

tab_disc = df_disc[['ano'] + cols_v3].set_index('ano')
tab_disc.columns = list(DICIONARIOS_V3.keys())
tab_disc[COMPOSTO] = tab_disc[partes_compostas].sum(axis=1)
tab_disc = tab_disc.drop(columns=partes_compostas)

cols = list(tab_disc.columns)
chi2, p_friedman = stats.friedmanchisquare(*[tab_disc[c].values for c in cols])
postos = tab_disc.rank(axis=1, ascending=False).mean().sort_values()
lider = postos.index[0]
print(f"Friedman (n={len(tab_disc)} discursos, k={len(cols)} categorias): "
      f"chi2={chi2:.2f}, p={p_friedman:.3e}")
print(f"Lider por posto medio: {lider} ({postos.iloc[0]:.3f})")
print(f"Segundo colocado:      {postos.index[1]} ({postos.iloc[1]:.3f})")
# W de Kendall: tamanho de efeito do teste de Friedman, de 0 (ordens sem relacao)
# a 1 (mesma ordem em todos os discursos). Nao depende do numero de discursos.
W_kendall = chi2 / (len(tab_disc) * (len(cols) - 1))
print(f"W de Kendall: {W_kendall:.3f}")

def rank_biserial_pareado(x, y):
    """Correlacao bisserial de postos pareada, formula correta baseada nos
    postos com sinal do teste de Wilcoxon (r = (W+ - W-) / (W+ + W-), com
    W+ e W- somas de postos, NAO contagens de sinal). Diferencas nulas sao
    descartadas, como no proprio teste de Wilcoxon."""
    dif = np.asarray(x) - np.asarray(y)
    dif_nz = dif[dif != 0]
    if len(dif_nz) == 0:
        return 0.0
    postos = rankdata(np.abs(dif_nz))
    w_pos = postos[dif_nz > 0].sum()
    w_neg = postos[dif_nz < 0].sum()
    return (w_pos - w_neg) / (w_pos + w_neg)

outros = [c for c in cols if c != lider]
linhas = []
for c in outros:
    _, pv = wilcoxon(tab_disc[lider], tab_disc[c])
    dif = tab_disc[lider] - tab_disc[c]
    pos, neg = int((dif > 0).sum()), int((dif < 0).sum())
    r_bis = rank_biserial_pareado(tab_disc[lider].values, tab_disc[c].values)
    linhas.append({'comparacao': c, 'p': pv, 'r_bisserial': round(r_bis, 3),
                    'dominancia': f"{pos}/{len(tab_disc)}"})

res_disc = pd.DataFrame(linhas)
res_disc['p_holm'] = np.round(holm(res_disc['p'].values), 6)
res_disc['p'] = np.round(res_disc['p'], 6)
res_disc = res_disc.sort_values('p_holm')
print(res_disc.to_string(index=False))
sig = int((res_disc['p_holm'] < 0.05).sum())
print(f"Diferencas significativas apos Holm: {sig}/{len(outros)}")

tab_disc.to_csv(os.path.join(OUT_DIR, 'tabela26_h1_discurso_valores.csv'), encoding='utf-8-sig')
res_disc.to_csv(os.path.join(OUT_DIR, 'tabela27_h1_discurso_posthoc.csv'), index=False, encoding='utf-8-sig')
print("[OK] tabela26/27 (H1 no nivel do discurso) salvas em Dados/")

# ---------------------------------------------------------------------------
# Amplitude do dicionario: categorias com mais termos tem mais chances de
# registrar ocorrencias. A categoria composta soma duas categorias (27 termos).
# Verifica-se se a hierarquia acompanha o numero de termos e como ela fica (i)
# com a taxa dividida pelo numero de termos e (ii) com as duas partes da
# categoria composta separadas.
# ---------------------------------------------------------------------------
n_termos = {c_: len(t_) for c_, t_ in DICIONARIOS_V3.items()}
n_termos[COMPOSTO] = sum(n_termos[p_] for p_ in partes_compostas)
amplitude = pd.DataFrame({'termos': pd.Series(n_termos)[cols], 'media_por_mil': tab_disc.mean(),
                          'posto_medio': tab_disc.rank(axis=1, ascending=False).mean()})
amplitude['posto_medio_por_termo'] = (tab_disc / amplitude['termos']).rank(axis=1, ascending=False).mean()
rho_amp, p_amp = stats.spearmanr(amplitude['termos'], amplitude['posto_medio'])
print("\n--- Amplitude do dicionario ---")
print(amplitude.sort_values('posto_medio').round(2).to_string())
print(f"Spearman(numero de termos, posto medio) = {rho_amp:.3f} (p={p_amp:.3f})")
tab_sep = df_disc[['ano'] + cols_v3].set_index('ano'); tab_sep.columns = list(DICIONARIOS_V3.keys())
postos_sep = tab_sep.rank(axis=1, ascending=False).mean().sort_values()
print("Posto medio com as onze categorias separadas:"); print(postos_sep.round(2).to_string())
amplitude.round(3).to_csv(os.path.join(OUT_DIR, 'tabela57_amplitude_dicionario.csv'), encoding='utf-8-sig')
postos_sep.round(3).to_csv(os.path.join(OUT_DIR, 'tabela58_postos_onze_categorias.csv'), header=['posto_medio'], encoding='utf-8-sig')

# ===========================================================================
# PARTE 3 -- inversao da centralidade do dicionario: a LDA roda
# primeiro, sem categorias predefinidas; o dicionario entra depois, so como
# checagem de correspondencia com o que os dados revelaram sozinhos.
# ===========================================================================
print("\n" + "=" * 78)
print("PARTE 3 -- LDA PRIMEIRO (indutivo), DICIONARIO DEPOIS (checagem)")
print("=" * 78)

vec_lda = CountVectorizer(max_features=800, min_df=4, max_df=0.85, ngram_range=(1, 2))
dtm = vec_lda.fit_transform(textos_tok)
vocab_lda = vec_lda.get_feature_names_out()

def _coerencia_umass(top_idx, dtm_bin_csc, doc_freq):
    """Coerencia UMass media das duplas de termos do topico: soma de
    log((co-ocorrencia em documentos + 1) / frequencia do termo de referencia),
    sobre todos os pares (i<j) dos termos de maior peso. Nao depende do
    dicionario nem de nenhuma categoria predefinida -- so da co-ocorrencia
    empirica dos proprios termos nos discursos do corpus."""
    score, count = 0.0, 0
    for i in range(1, len(top_idx)):
        for j in range(i):
            wi, wj = top_idx[i], top_idx[j]
            co = dtm_bin_csc[:, wi].multiply(dtm_bin_csc[:, wj]).sum()
            score += np.log((co + 1) / max(doc_freq[wj], 1))
            count += 1
    return score / count if count else np.nan

print("\n--- Selecao do numero de topicos (k) por coerencia UMass (sem ancorar no dicionario) ---")
dtm_bin = (dtm > 0).astype(int).tocsc()
doc_freq_all = np.asarray(dtm_bin.sum(axis=0)).flatten()
candidatos_k = [2, 3, 4, 5, 6, 8, 10, 11, 12, 14, 16]
coerencias = {}
for k_cand in candidatos_k:
    lda_cand = LatentDirichletAllocation(
        n_components=k_cand, random_state=42, doc_topic_prior=0.1,
        topic_word_prior=0.01, max_iter=50, learning_method='batch')
    lda_cand.fit(dtm)
    coer_topicos = [_coerencia_umass(comp.argsort()[::-1][:10], dtm_bin, doc_freq_all)
                    for comp in lda_cand.components_]
    coerencias[k_cand] = float(np.mean(coer_topicos))
    print(f"  k={k_cand:2d}: coerencia UMass media = {coerencias[k_cand]:.3f}")

# Os criterios de selecao (selecao_numero_topicos.py, tabela49) preferem dois
# topicos. O modelo de referencia estimado aqui tem tres topicos, a versao mais
# detalhada que ainda e estavel entre estimacoes, e serve ao material
# suplementar. Os resultados do artigo usam as trinta estimacoes dos modelos
# com dois e tres topicos (topicos_trinta_estimacoes.py).
N_TOPICOS = 3
print(f"\nMaior coerencia UMass nesta estimacao unica: k={max(coerencias, key=coerencias.get)}. "
      f"Modelo adotado: k={N_TOPICOS} (ver comentario no codigo e tabela49).")
pd.DataFrame({'k': list(coerencias.keys()), 'coerencia_umass': list(coerencias.values())}).to_csv(
    os.path.join(OUT_DIR, 'tabela36_lda_selecao_k.csv'), index=False, encoding='utf-8-sig')

lda = LatentDirichletAllocation(
    n_components=N_TOPICOS, random_state=42,
    doc_topic_prior=0.1, topic_word_prior=0.01,
    max_iter=50, learning_method='batch',
)
doc_topics = lda.fit_transform(dtm)

print(f"\nTermos de maior peso por topico (achado indutivo, sem rotulo a priori):")
topicos_termos = {}
for k in range(N_TOPICOS):
    top_idx = lda.components_[k].argsort()[::-1][:12]
    termos_topico = [vocab_lda[i] for i in top_idx]
    topicos_termos[k] = termos_topico
    print(f"  Topico {k}: {', '.join(termos_topico)}")

print(f"\n--- Checagem: sobreposicao entre topicos da LDA e categorias do dicionario ---")
correspondencia = []
for k, termos_topico in topicos_termos.items():
    termos_set = set(termos_topico)
    melhores = []
    for cat, termos_dic in DICIONARIOS_V3.items():
        termos_dic_norm = set()
        for t in termos_dic:
            termos_dic_norm.update(_normalizar(t).split())
        inter = termos_set & termos_dic_norm
        if inter:
            melhores.append((cat, len(inter), sorted(inter)))
    melhores.sort(key=lambda x: -x[1])
    if melhores:
        cat_str = "; ".join(f"{cat} ({n_})" for cat, n_, _ in melhores[:2])
        print(f"  Topico {k} -> mais proximo de: {cat_str}")
        correspondencia.append({'topico': k, 'categoria_dicionario': melhores[0][0],
                                  'termos_em_comum': melhores[0][1]})
    else:
        print(f"  Topico {k} -> sem correspondencia clara com nenhuma categoria do dicionario")
        correspondencia.append({'topico': k, 'categoria_dicionario': None, 'termos_em_comum': 0})

# Correspondencia ponderada: a contagem de termos em comum entre os 12 de
# maior peso e grosseira (empates frequentes, ignora o resto da distribuicao).
# Aqui, para cada topico k e categoria c, soma-se a probabilidade phi_k(v) de
# todos os termos do vocabulario da LDA cujas palavras pertencem a categoria;
# o "lift" divide essa massa pela media da mesma categoria nos demais
# topicos, de modo que categorias com mais termos nao levem vantagem. O
# rotulo do topico passa a ser a categoria de maior lift.
phi = lda.components_ / lda.components_.sum(axis=1, keepdims=True)
_palavras_cat = {}
for cat, termos_dic in DICIONARIOS_V3.items():
    s_ = set()
    for t in termos_dic:
        s_.update(w for w in _normalizar(t).split() if w not in STOP and len(w) >= 3)
    _palavras_cat[cat] = s_
massa = pd.DataFrame(
    {cat: [phi[k, [i for i, v in enumerate(vocab_lda) if set(v.split()) <= ps]].sum()
           for k in range(N_TOPICOS)] for cat, ps in _palavras_cat.items()})
lift = massa.apply(lambda col: col / ((col.sum() - col) / max(N_TOPICOS - 1, 1)).replace(0, np.nan))
ano_medio_topico = (doc_topics * anos_np[:, None]).sum(axis=0) / doc_topics.sum(axis=0)
print("\n--- Correspondencia ponderada (massa de probabilidade e lift por categoria) ---")
for k in range(N_TOPICOS):
    top_lift = lift.loc[k].sort_values(ascending=False)
    correspondencia[k]['categoria_lift'] = top_lift.index[0]
    correspondencia[k]['lift'] = round(float(top_lift.iloc[0]), 2)
    correspondencia[k]['segunda_categoria_lift'] = top_lift.index[1]
    correspondencia[k]['ano_medio_ponderado'] = round(float(ano_medio_topico[k]), 1)
    print(f"  Topico {k} (ano medio {ano_medio_topico[k]:.0f}): "
          + "; ".join(f"{c} (lift {v:.2f})" for c, v in top_lift.iloc[:3].items()))
massa.round(4).to_csv(os.path.join(OUT_DIR, 'tabela44_lda_massa_categoria.csv'), encoding='utf-8-sig')

n_sem_correspondencia = sum(1 for c in correspondencia if c['categoria_dicionario'] is None)
print(f"\n{N_TOPICOS - n_sem_correspondencia}/{N_TOPICOS} topicos indutivos tem correspondencia "
      f"com alguma categoria do dicionario; {n_sem_correspondencia} nao tem -- "
      f"candidatos a tema novo, nao previsto pela literatura.")

doc_topics_df = pd.DataFrame(doc_topics, columns=[f'topico_{k}' for k in range(N_TOPICOS)])
doc_topics_df.insert(0, 'ano', [c['ano'] for c in corpus])
doc_topics_df.to_csv(os.path.join(OUT_DIR, 'tabela28_lda_doc_topico.csv'), index=False, encoding='utf-8-sig')

termos_df = pd.DataFrame([{'topico': k, 'termos': ', '.join(v)} for k, v in topicos_termos.items()])
termos_df.to_csv(os.path.join(OUT_DIR, 'tabela29_lda_termos_topico.csv'), index=False, encoding='utf-8-sig')
pd.DataFrame(correspondencia).to_csv(os.path.join(OUT_DIR, 'tabela30_lda_correspondencia_dicionario.csv'),
                                       index=False, encoding='utf-8-sig')
print("[OK] tabela28/29/30 (LDA indutiva, termos por topico, correspondencia) salvas em Dados/")

# ===========================================================================
# PARTE 4 -- analises descritivas no nivel do discurso, complementando as
# partes 1-3: nao agregam por periodo, respeitam a mesma unidade de analise
# (o discurso) usada no desenho data-driven deste artigo.
# ===========================================================================
print("\n" + "=" * 78)
print("PARTE 4 -- ANALISES DESCRITIVAS NO NIVEL DO DISCURSO")
print("=" * 78)

# (A) Estatisticas descritivas de cada categoria do dicionario, por discurso
#     (um valor por discurso), sem nenhuma agregacao por periodo.
desc = tab_disc.describe().T[['mean', 'std', 'min', '50%', 'max']]
desc.columns = ['media', 'desvio_padrao', 'minimo', 'mediana', 'maximo']
desc = desc.round(3).sort_values('media', ascending=False)
print(f"\n--- Estatisticas descritivas por categoria (ocorrencias por mil palavras, n={len(tab_disc)}) ---")
print(desc.to_string())
desc.to_csv(os.path.join(OUT_DIR, 'tabela31_descritivas_discurso.csv'), encoding='utf-8-sig')

print("\n--- Conferencia manual dos maximos extremos (evitar artefato de contagem/limpeza) ---")
for cat_check in desc.index[:5]:  # as 5 categorias com maior media, onde extremos pesam mais
    ano_max = tab_disc[cat_check].idxmax()
    val_max = tab_disc.loc[ano_max, cat_check]
    disc_info = next(c_ for c_ in corpus if c_['ano'] == ano_max)
    n_pal = len(disc_info['texto'].split())
    print(f"  {cat_check[:40]:40s} maximo={val_max:6.2f}  ano={ano_max}  "
          f"({n_pal} palavras no discurso -- conferir manualmente antes de reportar como achado)")

fig, ax = plt.subplots(figsize=(12, 6))
ordem_cols = desc.index.tolist()
ax.boxplot([tab_disc[c].values for c in ordem_cols],
           tick_labels=[c[:24] for c in ordem_cols], showmeans=True)
ax.set_ylabel('Ocorrências por mil palavras')
ax.set_title(f'Distribuição por discurso de cada categoria (n={len(tab_disc)})', fontsize=10)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig_a2_01_descritivas_boxplot.png'), dpi=150)
plt.close()
print("[OK] fig_a2_01_descritivas_boxplot.png salva")

# (B) Figuras do afastamento do vocabulario, com a medida corrigida pela
#     extensao: (i) o confundidor, (ii) a serie completa, (iii) a serie de
#     1961 em diante com o primeiro discurso de cada presidente, (iv) a
#     distribuicao do escore.
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
for ax, d_, tit in [(axes[0], dist_ingenua, 'Medida sem controle de extensão'), (axes[1], dist, 'Medida corrigida (rarefação)')]:
    ax.scatter(n_tok[classif], d_[classif], s=18, color='#4e79a7', alpha=0.8)
    r_, _ = stats.spearmanr(d_[classif], n_tok[classif])
    for a_ in (1957, 1986, 2007, 2019, 1985):
        i_ = int(np.where(anos_np == a_)[0][0])
        ax.annotate(str(a_), (n_tok[i_], d_[i_]), textcoords='offset points', xytext=(4, 4), fontsize=7.5)
    ax.set_xscale('log'); ax.set_xlabel('Extensão do discurso (tokens, escala logarítmica)')
    ax.set_title(f'{tit}\nSpearman = {r_:.2f}', fontsize=10); ax.grid(alpha=0.2)
axes[0].set_ylabel('Distância à década anterior')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig_a2_08_confundidor_extensao.png'), dpi=150)
plt.close()
print("[OK] fig_a2_08_confundidor_extensao.png salva")

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(tab['ano'], tab['z_serie_completa'], marker='o', markersize=3.5, linewidth=1, color='#2c3e50')
for lim, estilo in [(1.5, '--'), (2.0, '-.')]:
    ax.axhline(lim, color='#e15759', linestyle=estilo, linewidth=0.9, alpha=0.7)
    ax.axhline(-lim, color='#e15759', linestyle=estilo, linewidth=0.9, alpha=0.7)
ax.axhline(0, color='#cccccc', linewidth=0.7)
ax.set_xlim(anos[0] - 0.5, anos[-1] + 0.5)
ax.axvspan(anos[0] - 0.5, anos_sem_baseline[-1] + 0.5, color='#dddddd', alpha=0.5, zorder=0)
ax.text((anos[0] + anos_sem_baseline[-1]) / 2, ax.get_ylim()[1] * 0.9,
        'sem linha de base\n(não classificável)', ha='center', va='top', fontsize=8, color='#666666')
ax.set_xlabel('Ano')
ax.set_ylabel('Escore de afastamento (desvios-padrão)')
ax.set_title('Afastamento do vocabulário em relação aos dez discursos anteriores, série completa\n'
             '(medida corrigida pela extensão; linhas tracejadas: limiares de 1,5 e 2,0)', fontsize=10)
ax.grid(axis='y', alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig_a2_02_zscore_ruptura_serie.png'), dpi=150)
plt.close()
print("[OK] fig_a2_02_zscore_ruptura_serie.png salva")

serie_ = tab.loc[m61].set_index('ano')['z']
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.plot(serie_.index, serie_.values, color='#2c3e50', linewidth=1, marker='o', markersize=3, zorder=2)
for lim, estilo in [(1.5, '--'), (2.0, '-.')]:
    ax.axhline(lim, color='#e15759', linestyle=estilo, linewidth=0.9, alpha=0.7)
    ax.axhline(-lim, color='#e15759', linestyle=estilo, linewidth=0.9, alpha=0.7)
ax.axhline(0, color='#cccccc', linewidth=0.7)
anos_p_ = [a for a in PRIMEIROS if a in serie_.index]
ax.scatter(anos_p_, serie_.loc[anos_p_], s=70, facecolor='white', edgecolor='#e15759', linewidth=1.6, zorder=3,
           label='primeiro discurso de cada presidente')
rot_curto = {'João Goulart': 'Goulart', 'Emílio Médici': 'Médici', 'Ernesto Geisel': 'Geisel', 'João Figueiredo': 'Figueiredo',
             'José Sarney': 'Sarney', 'Fernando Collor': 'Collor', 'Itamar Franco': 'Itamar', 'Fernando Henrique Cardoso': 'FHC',
             'Lula da Silva': 'Lula', 'Dilma Rousseff': 'Dilma', 'Michel Temer': 'Temer', 'Jair Bolsonaro': 'Bolsonaro'}
for a in anos_p_:
    v_ = serie_.loc[a]
    ax.annotate(rot_curto.get(PRIMEIROS[a], PRIMEIROS[a]), (a, v_), textcoords='offset points',
                xytext=(0, 9 if v_ >= 0 else -15), ha='center', fontsize=7, color='#555555')
for a in serie_.index[serie_.abs() > 1.5]:
    if a not in PRIMEIROS:
        v_ = serie_.loc[a]
        ax.annotate(str(a), (a, v_), textcoords='offset points', xytext=(0, 7 if v_ >= 0 else -13),
                    ha='center', fontsize=7.5, fontweight='bold', color='#2c3e50')
ax.set_ylim(min(-3.0, serie_.min() - 0.4), serie_.max() + 0.5)
ax.set_xlabel('Ano')
ax.set_ylabel('Escore de afastamento (desvios-padrão)')
ax.set_title(f'Afastamento do vocabulário de cada discurso em relação aos dez anteriores, {CORTE}–{anos[-1]}\n'
             '(medida corrigida pela extensão; linhas tracejadas: limiares de 1,5 e 2,0)', fontsize=10)
ax.legend(fontsize=8, loc='upper left')
ax.grid(axis='y', alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig_a2_07_ruptura_desde_1961.png'), dpi=150)
plt.close()
print("[OK] fig_a2_07_ruptura_desde_1961.png salva")

fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(tab.loc[m61, 'z'], bins=15, color='#4e79a7', edgecolor='white')
for lim in (1.5, 2.0):
    ax.axvline(lim, color='#e15759', linestyle='--', alpha=0.6)
    ax.axvline(-lim, color='#e15759', linestyle='--', alpha=0.6)
ax.set_xlabel('Escore de afastamento')
ax.set_ylabel('Número de discursos')
ax.set_title(f"Distribuição do escore de afastamento (n={int(m61.sum())} discursos, {CORTE}–{anos[-1]})", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig_a2_03_zscore_histograma.png'), dpi=150)
plt.close()
print("[OK] fig_a2_03_zscore_histograma.png salva")

# (C) Trajetoria de cada topico da LDA por discurso. O rotulo traz a categoria do dicionario mais proxima
#     (achada na checagem da Parte 3) SO como referencia de leitura -- o
#     numero de termos em comum fica no rotulo para deixar claro quando a
#     correspondencia e fraca (1 termo) ou forte (3-4 termos), já que o
#     topico em si foi descoberto sem nenhuma categoria predefinida.
def _rotulo_topico(k):
    info = correspondencia[k]
    cat = info['categoria_lift']
    seg = info['segunda_categoria_lift']
    return (f"T{k}: {cat} / {seg}\n"
            f"(ano médio ponderado {info['ano_medio_ponderado']:.0f})")

# grade dinamica: N_TOPICOS agora vem da selecao por coerencia (Parte 3), nao
# e mais fixo em 11, entao a grade precisa se ajustar a qualquer k escolhido.
n_cols_grid = min(4, N_TOPICOS)
n_rows_grid = int(np.ceil(N_TOPICOS / n_cols_grid))
fig, axes = plt.subplots(n_rows_grid, n_cols_grid, figsize=(5.5 * n_cols_grid, 4.6 * n_rows_grid),
                         sharex=True, sharey=True)
axes_flat = np.atleast_1d(axes).flatten()
anos_arr = np.array([c['ano'] for c in corpus])
for k, ax in zip(range(N_TOPICOS), axes_flat):
    vals = doc_topics[:, k]
    ax.bar(anos_arr, vals, width=0.85, alpha=0.55, color='#59a14f')
    mv = pd.Series(vals).rolling(5, min_periods=1, center=True).mean()
    ax.plot(anos_arr, mv, color='#2c3e50', linewidth=1.6)
    ax.set_title(_rotulo_topico(k), fontsize=9)
    ax.text(0.02, 0.97, '\n'.join(topicos_termos[k][:6]), transform=ax.transAxes,
            va='top', ha='left', fontsize=7, color='#444444',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='#cccccc', boxstyle='round,pad=0.3'))
    ax.tick_params(axis='both', labelsize=7)
    ax.grid(axis='y', alpha=0.2)
axes_flat[0].set_ylabel('Peso do tópico no discurso', fontsize=8)
for ax_vazio in axes_flat[N_TOPICOS:]:
    ax_vazio.axis('off')
plt.suptitle('Peso de cada tópico da LDA por discurso, com média móvel de 5 anos\n'
             '(título = as duas categorias do dicionário com maior lift no tópico, atribuídas a posteriori; '
             'no canto, os termos de maior peso)', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig_a2_04_topicos_lda_serie.png'), dpi=150)
plt.close()
print("[OK] fig_a2_04_topicos_lda_serie.png salva")

# Topico dominante por discurso: contagem descritiva simples
dom_topico = doc_topics.argmax(axis=1)
contagem_dom = pd.Series(dom_topico, name='n_discursos').value_counts().sort_index()
contagem_dom.index.name = 'topico'
print(f"\n--- Tópico dominante (maior peso) em cada discurso, contagem sobre {len(corpus)} ---")
print(contagem_dom.to_string())
contagem_dom.to_csv(os.path.join(OUT_DIR, 'tabela32_topico_dominante_contagem.csv'))

print("\n[OK] tabela31/32 e fig_a2_01 a 04 (descritivas por discurso) salvas em "
      "Dados/ e figuras/v3/")

# ===========================================================================
# PARTE 5 -- Validacao cientifica da Parte 2: diagnostico de autocorrelacao
# entre discursos do mesmo governo, e correcao por bootstrap em blocos de
# governo. A Parte 2 trata os discursos como blocos independentes do
# teste de Friedman, o que e uma suposicao forte -- discursos consecutivos
# do mesmo governo tendem a ser mais parecidos entre si do que discursos de
# governos diferentes. Esta parte primeiro MOSTRA o tamanho do problema
# (autocorrelacao) e depois CORRIGE a inferencia (bootstrap por governo, nao
# por discurso solto), sem abandonar a unidade de analise no discurso.
# ===========================================================================
print("\n" + "=" * 78)
print("PARTE 5 -- AUTOCORRELACAO E BOOTSTRAP POR GOVERNO (validacao da Parte 2)")
print("=" * 78)

def _acf(x, k):
    """Autocorrelacao na defasagem k, formula padrao (serie centrada na media)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    num = np.sum(x[:n - k] * x[k:])
    den = np.sum(x ** 2)
    return num / den if den else np.nan

print("\n--- Autocorrelacao (defasagens 1 a 3) de cada categoria, na ordem cronologica ---")
linhas_acf = []
for c in cols:
    linhas_acf.append({'categoria': c, 'acf_lag1': round(_acf(tab_disc[c].values, 1), 3),
                        'acf_lag2': round(_acf(tab_disc[c].values, 2), 3),
                        'acf_lag3': round(_acf(tab_disc[c].values, 3), 3)})
acf_df = pd.DataFrame(linhas_acf)
print(acf_df.to_string(index=False))
acf_df.to_csv(os.path.join(OUT_DIR, 'tabela33_autocorrelacao_categorias.csv'), index=False, encoding='utf-8-sig')
media_lag1 = acf_df['acf_lag1'].mean()
print(f"\nAutocorrelacao media na defasagem 1: {media_lag1:.3f} "
      f"({'evidencia de dependencia temporal, blocos NAO sao independentes' if abs(media_lag1) > 0.2 else 'dependencia fraca'})")

# --- bootstrap em blocos de governo ---
print("\n--- Bootstrap em blocos de governo (reamostra governos inteiros, nao discursos soltos) ---")
B = 5000
rng = np.random.default_rng(42)
# Os blocos sao os dezenove mandatos presidenciais (presidente em exercicio em setembro de cada ano),
# e nao os nove periodos do estudo anterior: mais blocos, e blocos que correspondem a governos de fato.
MANDATOS = [(1946, 1950, 'Dutra'), (1951, 1953, 'Vargas'), (1954, 1955, 'Café Filho'), (1956, 1960, 'Kubitschek'), (1961, 1963, 'Goulart'),
            (1964, 1966, 'Castello Branco'), (1967, 1969, 'Costa e Silva'), (1970, 1973, 'Médici'), (1974, 1978, 'Geisel'), (1979, 1984, 'Figueiredo'),
            (1985, 1989, 'Sarney'), (1990, 1992, 'Collor'), (1993, 1994, 'Itamar'), (1995, 2002, 'FHC'), (2003, 2010, 'Lula 1-2'),
            (2011, 2015, 'Dilma'), (2016, 2018, 'Temer'), (2019, 2022, 'Bolsonaro'), (2023, 2026, 'Lula 3')]
governos = [n_ for _, _, n_ in MANDATOS]
periodos_arr = np.array([next(n_ for a_, b_, n_ in MANDATOS if a_ <= c['ano'] <= b_) for c in corpus])   # mesma ordem de tab_disc

boot_chi2 = []
boot_W = []
postos_mat = tab_disc.rank(axis=1, ascending=False).values      # postos dentro de cada discurso: nao dependem da amostra
i_lider = cols.index(lider)
boot_difposto = {c: [] for c in outros}
boot_winprop = {c: [] for c in outros}
for _ in range(B):
    governos_sorteados = rng.choice(governos, size=len(governos), replace=True)
    idxs = []
    for g in governos_sorteados:
        idxs.extend(np.where(periodos_arr == g)[0].tolist())
    if len(idxs) < 10:
        continue
    sub = tab_disc.iloc[idxs]
    try:
        chi2_b, _ = stats.friedmanchisquare(*[sub[c].values for c in cols])
    except ValueError:
        continue
    boot_chi2.append(chi2_b)
    boot_W.append(chi2_b / (len(idxs) * (len(cols) - 1)))
    mb_ = postos_mat[idxs].mean(axis=0)
    for c in outros:
        boot_difposto[c].append(mb_[cols.index(c)] - mb_[i_lider])
    for c in outros:
        dif = sub[lider].values - sub[c].values
        pos_b, neg_b = int((dif > 0).sum()), int((dif < 0).sum())
        if pos_b + neg_b:
            boot_winprop[c].append(pos_b / (pos_b + neg_b))

boot_chi2 = np.array(boot_chi2)
print(f"Réplicas válidas: {len(boot_chi2)}/{B}")
lo, hi = np.percentile(boot_chi2, [2.5, 97.5])
print(f"Friedman chi2 observado (n={len(tab_disc)}, tratando discursos como independentes): {chi2:.2f}")
print(f"IC 95%% do chi2 sob reamostragem por governo (respeita a dependencia): [{lo:.2f}, {hi:.2f}]")
print("(o chi2 depende do numero de discursos, que varia de replica para replica; o W de Kendall nao)")
lo_w, hi_w = np.percentile(boot_W, [2.5, 97.5])
print(f"W de Kendall observado: {W_kendall:.3f} | IC 95% por governo: [{lo_w:.3f}, {hi_w:.3f}]")

print("\nProporção de vitórias da líder sobre cada categoria: observado vs. IC 95% (bootstrap por governo)")
linhas_boot = []
for c in outros:
    arr = np.array(boot_winprop[c])
    lo_c, hi_c = np.percentile(arr, [2.5, 97.5])
    # mesma definicao das replicas: vitorias / (vitorias + derrotas), empates
    # fora -- dividir por n com empates dentro tornava o observado
    # incomparavel com o proprio intervalo
    dif_obs = tab_disc[lider].values - tab_disc[c].values
    obs = (dif_obs > 0).sum() / max(((dif_obs > 0) | (dif_obs < 0)).sum(), 1)
    cruza_50 = lo_c <= 0.5 <= hi_c
    print(f"  {c:45s} observado={obs:.3f}  IC95%=[{lo_c:.3f}, {hi_c:.3f}]"
          f"{'  <- IC cruza 0,5 (empate), diferenca fragil' if cruza_50 else ''}")
    lo_d, hi_d = np.percentile(boot_difposto[c], [2.5, 97.5])
    linhas_boot.append({'comparacao': c, 'vitorias_observado': round(obs, 3),
                          'ic95_low': round(lo_c, 3), 'ic95_high': round(hi_c, 3),
                          'ic_cruza_050': cruza_50,
                          'dif_posto_medio': round(float(postos[c] - postos[lider]), 3),
                          'dif_posto_ic95_low': round(lo_d, 3), 'dif_posto_ic95_high': round(hi_d, 3),
                          'dif_posto_inclui_zero': bool(lo_d <= 0 <= hi_d)})

pd.DataFrame(linhas_boot).to_csv(os.path.join(OUT_DIR, 'tabela34_bootstrap_governo_vitorias.csv'),
                                   index=False, encoding='utf-8-sig')
pd.Series(boot_chi2, name='chi2_bootstrap').to_csv(
    os.path.join(OUT_DIR, 'tabela35_bootstrap_governo_chi2.csv'), index=False, encoding='utf-8-sig')

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(boot_chi2, bins=40, color='#4e79a7', edgecolor='white', alpha=0.85)
ax.axvline(chi2, color='#e15759', linewidth=2, label=f'χ² observado = {chi2:.1f}')
ax.axvline(lo, color='#e15759', linestyle='--', linewidth=1, alpha=0.7)
ax.axvline(hi, color='#e15759', linestyle='--', linewidth=1, alpha=0.7)
ax.set_xlabel('χ² de Friedman sob reamostragem por governo')
ax.set_ylabel('Frequência (réplicas do bootstrap)')
ax.set_title(f'Bootstrap em blocos de governo: distribuição do χ² (n={len(tab_disc)}, k={len(cols)} categorias)', fontsize=10)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig_a2_05_bootstrap_governo_chi2.png'), dpi=150)
plt.close()
print("\n[OK] tabela33/34/35 e fig_a2_05 (autocorrelação e bootstrap por governo) salvas")
