# -*- coding: utf-8 -*-
"""
Robustez da medida de afastamento.

Recalcula o score de afastamento em 48 especificações (quatro distâncias, três
janelas de comparação, duas listas de exclusão e dois tamanhos de amostra),
conta em quantas cada ano supera os limiares de 1,5 e 2,0 e identifica as
palavras que mais contribuem para o afastamento de cada ruptura.
"""

import os, io, sys, contextlib, itertools
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
sys.path.insert(0, OUT)
from medida_afastamento import preparar, contagens, dist_jsd, dist_cos, rarefeita, padronizar

_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
anos = np.array([c['ano'] for c in corpus]); N = len(corpus)
pd.set_option('display.width', 250)
CORTE = 1961

textos = {'padrao': textos_tok, 'com camada 4': [tokenizar_v2(c['texto'], STOP_SENSIBILIDADE) for c in corpus]}
prep = {k: preparar(v) for k, v in textos.items()}
n_tok = np.array([len(t.split()) for t in textos_tok])

DIST = {
    'Jensen-Shannon': (dist_jsd, {}),
    'cosseno TF-IDF sublinear': (dist_cos, {'sublinear': True, 'usar_idf': True}),
    'cosseno TF-IDF linear': (dist_cos, {'sublinear': False, 'usar_idf': True}),
    'cosseno sem IDF': (dist_cos, {'sublinear': True, 'usar_idf': False}),
}


def pos(zs, lim=1.5): return [int(a) for a in anos[np.nan_to_num(zs) > lim]]
def neg(zs, lim=1.5): return [int(a) for a in anos[np.nan_to_num(zs) < -lim]]


print("=" * 78)
print("GRADE DE ESPECIFICACOES DA MEDIDA CORRIGIDA")
print("=" * 78)
ids0, voc0 = prep['padrao']
ref = rarefeita(ids0, len(voc0), dist_jsd, rep=300, semente=42, janela=10)
linhas, series = [], {}
for (nome, (func, kw)), janela, lista, alvo_rel in itertools.product(DIST.items(), (5, 10, 15), ('padrao', 'com camada 4'), ('minimo', 250)):
    ids, voc = prep[lista]
    alvo = int(min(len(a) for a in ids)) if alvo_rel == 'minimo' else 250
    d = rarefeita(ids, len(voc), func, alvo=alvo, rep=100, semente=7, janela=janela, **kw)
    m = (anos >= max(CORTE, anos[janela])) & ~np.isnan(d)
    zz = padronizar(d, m)
    comum = m & ~np.isnan(ref)
    rho, _ = stats.spearmanr(d[comum], ref[comum]); r_len, p_len = stats.spearmanr(d[m], n_tok[m])
    chave = f"{nome} | janela {janela} | {lista} | {alvo} tokens"
    series[chave] = zz
    linhas.append({'distancia': nome, 'janela': janela, 'lista_exclusao': lista, 'tokens_rarefacao': alvo,
                   'spearman_com_principal': round(rho, 3), 'spearman_com_extensao': round(r_len, 3), 'p_extensao': round(p_len, 4),
                   'acima_1_5': pos(zz), 'abaixo_1_5': neg(zz), 'acima_2_0': pos(zz, 2.0),
                   'z_2019': round(float(zz[anos == 2019][0]), 2), 'z_1985': round(float(zz[anos == 1985][0]), 2),
                   'z_2007': round(float(zz[anos == 2007][0]), 2), 'z_1986': round(float(zz[anos == 1986][0]), 2)})
r1 = pd.DataFrame(linhas)
print(r1.drop(columns=['abaixo_1_5']).to_string(index=False))
r1.to_csv(os.path.join(OUT, 'tabela37_robustez_afastamento.csv'), index=False, encoding='utf-8-sig')
print(f"\nSpearman com a especificacao principal: min={r1['spearman_com_principal'].min():.3f}, mediana={r1['spearman_com_principal'].median():.3f}")
print(f"Correlacao com a extensao: mediana={r1['spearman_com_extensao'].median():.3f}, "
      f"especificacoes com p<0,05: {(r1['p_extensao'] < 0.05).sum()} de {len(r1)}")
print(r1.groupby('distancia')[['spearman_com_extensao', 'z_2019', 'z_1985', 'z_2007', 'z_1986']].mean().round(2).to_string())

print("\n" + "=" * 78)
print("FREQUENCIA DE CLASSIFICACAO NAS 48 ESPECIFICACOES")
print("=" * 78)
fa = pd.Series([a for l in r1['acima_1_5'] for a in l]).value_counts()
fb = pd.Series([a for l in r1['abaixo_1_5'] for a in l]).value_counts()
f2 = pd.Series([a for l in r1['acima_2_0'] for a in l]).value_counts()
freq = pd.DataFrame({'acima_de_1_5': fa / len(r1), 'acima_de_2_0': f2 / len(r1), 'abaixo_de_-1_5': fb / len(r1)}).fillna(0).round(3).sort_index()
print(freq[(freq > 0.1).any(axis=1)].to_string())
freq.to_csv(os.path.join(OUT, 'tabela38_robustez_afastamento_frequencia.csv'), encoding='utf-8-sig')
zs = pd.DataFrame(series)
zs.insert(0, 'ano', anos)
print("\nPosicao de 2019 e de 1985 no ordenamento, por especificacao (1 = mais distante):")
rk = zs.drop(columns='ano').rank(ascending=False)
print("   2019:", rk[zs['ano'] == 2019].iloc[0].value_counts().sort_index().to_dict())
print("   1985:", rk[zs['ano'] == 1985].iloc[0].value_counts().sort_index().to_dict())

print("\n" + "=" * 78)
print("PALAVRAS QUE MAIS CONTRIBUEM PARA A DIVERGENCIA")
print("=" * 78)
C = contagens(ids0, len(voc0)); voc = np.array(voc0)
linhas3 = []
for ano in (1985, 2019, 1974, 1976, 1989, 2002, 1968, 1987, 2006, 2007, 1986, 1958, 2026):
    i = int(np.where(anos == ano)[0][0])
    p = C[i] / C[i].sum(); q = C[i - 10:i].sum(axis=0); q = q / q.sum(); mm = (p + q) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        cp = np.where(p > 0, p * np.log2(p / mm), 0)        # o que o discurso tem a mais
        cq = np.where(q > 0, q * np.log2(q / mm), 0)        # o que a decada anterior tinha e o discurso nao tem
    novas = voc[np.argsort(-np.where(p > q, cp, 0))[:14]]; ausentes = voc[np.argsort(-np.where(q > p, cq, 0))[:10]]
    print(f"{ano} | a mais: {', '.join(novas)}")
    print(f"     | a menos: {', '.join(ausentes)}")
    linhas3.append({'ano': ano, 'palavras_a_mais': ', '.join(novas), 'palavras_a_menos': ', '.join(ausentes)})
pd.DataFrame(linhas3).to_csv(os.path.join(OUT, 'tabela53_palavras_divergencia.csv'), index=False, encoding='utf-8-sig')
print("\n[OK] tabela37, tabela38 e tabela53 salvas")
