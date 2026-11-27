# -*- coding: utf-8 -*-
"""
Teste de permanência do vocabulário das rupturas de 1985 e de 2019.

Mede a distância dos discursos posteriores a cada governo de ruptura até dois
conjuntos, os discursos desse governo e os do período imediatamente anterior,
comparando cada distância com a distância média entre pares de discursos
separados pelo mesmo número de anos. As trocas de governo de 1974, 1995 e 2003
servem de comparação.
"""

import os, io, sys, contextlib
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
sys.path.insert(0, OUT)
from medida_afastamento import preparar, contagens

_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
anos = np.array([c['ano'] for c in corpus]); N = len(corpus)
ids, vocab = preparar(textos_tok); V = len(vocab); ALVO = int(min(len(a) for a in ids))
rng = np.random.default_rng(42); REP = 300
pd.set_option('display.width', 250)


def jsd_matriz(P):
    """Divergencia de Jensen-Shannon (raiz, base 2) entre todas as linhas de P."""
    with np.errstate(divide='ignore', invalid='ignore'):
        H = -np.where(P > 0, P * np.log2(P), 0).sum(axis=1)
        D = np.zeros((len(P), len(P)))
        for i in range(len(P)):
            M = (P[i] + P) / 2
            HM = -np.where(M > 0, M * np.log2(M), 0).sum(axis=1)
            D[i] = np.sqrt(np.clip(HM - (H[i] + H) / 2, 0, None))
    return D


D = np.zeros((N, N))
for _ in range(REP):
    C = contagens([rng.choice(a, size=ALVO, replace=False) for a in ids], V)
    D += jsd_matriz(C / C.sum(axis=1, keepdims=True))
D /= REP
ii, jj = np.triu_indices(N, 1); lag = jj - ii
media_lag = np.array([D[ii[lag == l], jj[lag == l]].mean() for l in range(1, N)])
dp_pares = D[ii[lag <= 15], jj[lag <= 15]].std()
R = np.zeros((N, N))
for i, j in zip(ii, jj):
    R[i, j] = R[j, i] = (D[i, j] - media_lag[j - i - 1]) / dp_pares


def bloco(a, b):
    return np.where((anos >= a) & (anos <= b))[0]


print("=" * 78)
print("O VOCABULARIO DO GOVERNO QUE SE INICIA NA RUPTURA FOI INCORPORADO?")
print("=" * 78)
linhas = []
CASOS = [('1985', (1979, 1984), (1985, 1989), (1990, 1994)), ('1985 (posteriores ate 2002)', (1979, 1984), (1985, 1989), (1990, 2002)),
         ('2019', (2015, 2018), (2019, 2022), (2023, 2026)), ('2019 (anteriores desde 2011)', (2011, 2018), (2019, 2022), (2023, 2026)),
         # comparacoes de referencia: outras trocas de governo
         ('ref. 1974', (1970, 1973), (1974, 1978), (1979, 1984)), ('ref. 1995', (1990, 1994), (1995, 2002), (2003, 2010)),
         ('ref. 2003', (1995, 2002), (2003, 2010), (2011, 2015)), ('ref. 2011', (2003, 2010), (2011, 2015), (2016, 2018))]
for rot, ant, gov_, pos in CASOS:
    A, G, P_ = bloco(*ant), bloco(*gov_), bloco(*pos)
    d_g, d_a = D[np.ix_(P_, G)].mean(), D[np.ix_(P_, A)].mean()
    r_g, r_a = R[np.ix_(P_, G)].mean(), R[np.ix_(P_, A)].mean()
    # por discurso posterior: esta mais perto do governo da ruptura ou do periodo anterior?
    mais_perto_ant = int(np.sum(D[np.ix_(P_, A)].mean(axis=1) < D[np.ix_(P_, G)].mean(axis=1)))
    linhas.append({'caso': rot, 'anterior': f'{ant[0]}-{ant[1]}', 'governo': f'{gov_[0]}-{gov_[1]}', 'posteriores': f'{pos[0]}-{pos[1]}',
                   'dist_posteriores_ao_governo': round(d_g, 4), 'dist_posteriores_ao_anterior': round(d_a, 4),
                   'residuo_ao_governo_dp': round(r_g, 2), 'residuo_ao_anterior_dp': round(r_a, 2),
                   'posteriores_mais_perto_do_anterior': f'{mais_perto_ant} de {len(P_)}'})
ret = pd.DataFrame(linhas); print(ret.to_string(index=False))
print("\nDistancia do proprio discurso de ruptura (residuo, em dp), por grupo de anos:")
for a, grupos in [(1985, [(1979, 1984), (1986, 1989), (1990, 1994), (1995, 2002)]), (2019, [(2011, 2014), (2015, 2018), (2020, 2022), (2023, 2026)])]:
    i = int(np.where(anos == a)[0][0])
    print(f"   {a}: " + ' | '.join(f"{g[0]}-{g[1]}: {R[i, bloco(*g)].mean():.2f}" for g in grupos))
ret.to_csv(os.path.join(OUT, 'tabela60_retencao_vocabulario_rupturas.csv'), index=False, encoding='utf-8-sig')
print()
print("Cada discurso de 2019 a 2026: residuo da distancia (dp) aos discursos de 2011-2018, de 2019-2022 e de 2023-2026 (excluido o proprio):")
for a_ in range(2019, 2027):
    i = int(np.where(anos == a_)[0][0])
    print(f"   {a_}: " + ' | '.join(f"{g[0]}-{g[1]}: {R[i, [k for k in bloco(*g) if k != i]].mean():5.2f}" for g in [(2011, 2018), (2019, 2022), (2023, 2026)]))
print("Cada discurso de 1985 a 1994: residuo aos discursos de 1979-1984, de 1985-1989 e de 1990-1994 (excluido o proprio):")
for a_ in range(1985, 1995):
    i = int(np.where(anos == a_)[0][0])
    print(f"   {a_}: " + ' | '.join(f"{g[0]}-{g[1]}: {R[i, [k for k in bloco(*g) if k != i]].mean():5.2f}" for g in [(1979, 1984), (1985, 1989), (1990, 1994)]))

print("\n" + "=" * 78)
print("A DIFERENCA PASSADO - FUTURO DEPENDE DA EXTENSAO DO DISCURSO?")
print("=" * 78)
t54 = pd.read_csv(os.path.join(OUT, 'tabela54_passado_futuro.csv'))
PRIMEIROS = [1961, 1964, 1967, 1970, 1974, 1979, 1985, 1990, 1993, 1995, 2003, 2011, 2016, 2019, 2023]
for w in (5, 10):
    s = t54.dropna(subset=[f'z_diferenca_j{w}']); s = s[s.ano >= 1961]
    zd = s[f'z_diferenca_j{w}'].values; lt = np.log(s['tokens'].values); an = (s['ano'].values - 1990) / 10
    r, p = stats.spearmanr(zd, lt)
    X = np.column_stack([np.ones(len(s)), lt, an]); res = zd - X @ np.linalg.lstsq(X, zd, rcond=None)[0]; res = (res - res.mean()) / res.std()
    pr = s['ano'].isin(PRIMEIROS).values
    u, pv = stats.mannwhitneyu(res[pr], res[~pr])
    print(f"janela {w}: Spearman(diferenca, extensao) = {r:.3f} (p={p:.3f}) | com controle da extensao e do ano: primeiros {res[pr].mean():.2f}, demais {res[~pr].mean():.2f}, "
          f"Mann-Whitney p bilateral = {pv:.4f}")
    print("   residuo: " + ' | '.join(f"{a}: {res[s['ano'].values == a][0]:.2f}" for a in (1985, 2019, 2007, 2002) if a in s['ano'].values))
print("\n[OK] tabela60_retencao_vocabulario_rupturas.csv salva")
