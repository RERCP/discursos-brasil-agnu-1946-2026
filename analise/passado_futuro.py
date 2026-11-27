# -*- coding: utf-8 -*-
"""
Distância de cada discurso ao passado e ao futuro.

Mede, com a mesma rarefação, a distância de cada discurso aos dez anteriores e
aos dez seguintes, verifica se a medida depende da variedade do vocabulário e
compara os primeiros discursos de cada presidente com os demais.
"""

import os, io, sys, contextlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
sys.path.insert(0, OUT)
from medida_afastamento import preparar, contagens, padronizar

_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
anos = np.array([c['ano'] for c in corpus]); N = len(corpus)
ids, vocab = preparar(textos_tok); V = len(vocab)
n_tok = np.array([len(a) for a in ids]); ALVO = int(n_tok.min())
pd.set_option('display.width', 250)


def passado_futuro(rep=300, janelas=(5, 10), semente=42):
    rng = np.random.default_rng(semente)
    nov = {w: np.zeros(N) for w in janelas}; tra = {w: np.zeros(N) for w in janelas}
    tipos = np.zeros(N); entropia = np.zeros(N)
    for _ in range(rep):
        C = contagens([rng.choice(a, size=ALVO, replace=False) for a in ids], V)
        P = C / C.sum(axis=1, keepdims=True)
        tipos += (C > 0).sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            entropia += -np.where(P > 0, P * np.log2(P), 0).sum(axis=1)
        for w in janelas:
            for i in range(N):
                if i >= w:
                    q = C[i - w:i].sum(axis=0); nov[w][i] += jensenshannon(P[i], q / q.sum(), base=2)
                if i + w < N:
                    q = C[i + 1:i + 1 + w].sum(axis=0); tra[w][i] += jensenshannon(P[i], q / q.sum(), base=2)
    for w in janelas:
        nov[w] /= rep; tra[w] /= rep
        nov[w][:w] = np.nan; tra[w][N - w:] = np.nan
    return nov, tra, tipos / rep, entropia / rep


nov, tra, tipos, entropia = passado_futuro()
m61 = anos >= 1961

print("=" * 78)
print("A MEDIDA CORRIGIDA DEPENDE DA DIVERSIDADE DO VOCABULARIO DO DISCURSO?")
print("=" * 78)
d = nov[10]
for rot, x in [('extensao (tokens)', n_tok), (f'tipos distintos em {ALVO} tokens', tipos), ('entropia da amostra', entropia)]:
    r, p = stats.spearmanr(d[m61], x[m61]); print(f"Spearman(distancia ao passado, {rot}) = {r:.3f} (p={p:.4f})")
r, p = stats.spearmanr(tipos[m61], n_tok[m61]); print(f"Spearman(tipos distintos, extensao) = {r:.3f} (p={p:.4f})")
print("Tipos distintos por amostra: 1985 = %.0f | 2019 = %.0f | 2002 = %.0f | mediana = %.0f (percentil de 1985: %.0f; de 2019: %.0f; de 2002: %.0f)" % (
    tipos[anos == 1985][0], tipos[anos == 2019][0], tipos[anos == 2002][0], np.median(tipos[m61]),
    stats.percentileofscore(tipos[m61], tipos[anos == 1985][0]), stats.percentileofscore(tipos[m61], tipos[anos == 2019][0]), stats.percentileofscore(tipos[m61], tipos[anos == 2002][0])))
b1, b0, r_, p_, _ = stats.linregress(tipos[m61], d[m61])
res = np.full(N, np.nan); res[m61] = d[m61] - (b0 + b1 * tipos[m61]); zres = padronizar(res, m61)
print(f"Regressao distancia ~ tipos distintos: R2 = {r_**2:.3f} (p={p_:.2e})")
print("Escore com controle adicional da diversidade: > 1,5:", [int(a) for a in anos[np.nan_to_num(zres) > 1.5]], "| < -1,5:", [int(a) for a in anos[np.nan_to_num(zres) < -1.5]],
      "| 2019: %.2f | 1985: %.2f | 2002: %.2f" % (zres[anos == 2019][0], zres[anos == 1985][0], zres[anos == 2002][0]))

print("\n" + "=" * 78)
print("DISTANCIA AO PASSADO, DISTANCIA AO FUTURO E DIFERENCA ENTRE AS DUAS")
print("=" * 78)
saida = pd.DataFrame({'ano': anos, 'tokens': n_tok, 'tipos_distintos': tipos.round(1)})
for w in (5, 10):
    m = m61 & ~np.isnan(nov[w]) & ~np.isnan(tra[w])
    zn, zt = padronizar(nov[w], m), padronizar(tra[w], m)
    dif = nov[w] - tra[w]; zd = padronizar(dif, m)
    r1, p1 = stats.spearmanr(nov[w][m], tra[w][m]); r2, p2 = stats.spearmanr(dif[m], n_tok[m]); r3, p3 = stats.spearmanr(dif[m], tipos[m])
    print(f"\n--- janela de {w} anos ({int(anos[m].min())}-{int(anos[m].max())}, n={int(m.sum())}) ---")
    print(f"Spearman(passado, futuro) = {r1:.3f} (p={p1:.4f}): quanto maior, mais a distancia reflete uma propriedade do proprio discurso")
    print(f"Diferenca passado - futuro: Spearman com a extensao = {r2:.3f} (p={p2:.3f}); com os tipos distintos = {r3:.3f} (p={p3:.3f})")
    tab = pd.DataFrame({'ano': anos[m], 'z_passado': zn[m].round(2), 'z_futuro': zt[m].round(2), 'z_diferenca': zd[m].round(2)})
    print("Maiores diferencas (longe do passado, perto do futuro):", tab.sort_values('z_diferenca', ascending=False).head(8)[['ano', 'z_passado', 'z_futuro', 'z_diferenca']].values.tolist())
    print("Menores diferencas (perto do passado, longe do futuro):", tab.sort_values('z_diferenca').head(8)[['ano', 'z_passado', 'z_futuro', 'z_diferenca']].values.tolist())
    for a in (1985, 2019, 2002, 1974, 2007, 2022, 2023):
        if a in tab['ano'].values:
            l = tab[tab['ano'] == a].iloc[0]; print(f"   {a}: passado {l['z_passado']:5.2f} | futuro {l['z_futuro']:5.2f} | diferenca {l['z_diferenca']:5.2f}")
    print("   classificacao por quadrante (|z| > 1):")
    print("     inflexao (longe do passado, perto do futuro):", tab[(tab.z_passado > 1) & (tab.z_futuro < 0.5) & (tab.z_diferenca > 1)]['ano'].tolist())
    print("     desvio (longe do passado e do futuro):       ", tab[(tab.z_passado > 1) & (tab.z_futuro > 1)]['ano'].tolist())
    saida[f'dist_passado_j{w}'] = nov[w]; saida[f'dist_futuro_j{w}'] = tra[w]; saida[f'z_passado_j{w}'] = zn; saida[f'z_futuro_j{w}'] = zt; saida[f'z_diferenca_j{w}'] = zd

print("\n" + "=" * 78)
print("PRIMEIROS DISCURSOS DE PRESIDENTE: DIFERENCA PASSADO - FUTURO")
print("=" * 78)
PRIMEIROS = [1961, 1964, 1967, 1970, 1974, 1979, 1985, 1990, 1993, 1995, 2003, 2011, 2016, 2019, 2023]
# duracao, em discursos, dos 19 mandatos de 1946 a 2026; a permutacao sorteia a ordem dessas duracoes
DUR = [5, 3, 2, 5, 3, 3, 3, 4, 5, 6, 5, 3, 2, 8, 8, 5, 3, 4, 4]; assert sum(DUR) == N
rng_p = np.random.default_rng(20261010); B = 5000
for w in (5, 10):
    zd = saida[f'z_diferenca_j{w}'].values; ok = ~np.isnan(zd)
    p1 = ok & np.isin(anos, PRIMEIROS); ou = ok & ~np.isin(anos, PRIMEIROS)
    u, p = stats.mannwhitneyu(zd[p1], zd[ou], alternative='two-sided')
    obs = zd[p1].mean() - zd[ou].mean(); sim = np.empty(B)
    for b_ in range(B):
        ini = np.cumsum(np.concatenate([[0], rng_p.permutation(DUR)[:-1]])); pri = np.zeros(N, bool); pri[ini] = True; pri &= ok
        sim[b_] = zd[pri].mean() - zd[ok & ~pri].mean() if pri.sum() >= 3 else np.nan
    sim = sim[~np.isnan(sim)]
    print(f"janela {w}: media dos primeiros = {zd[p1].mean():.2f} (n={int(p1.sum())}), demais = {zd[ou].mean():.2f} (n={int(ou.sum())}), Mann-Whitney p bilateral = {p:.4f} | "
          f"permutacao da ordem dos mandatos: p unilateral = {(1 + np.sum(sim >= obs)) / (len(sim) + 1):.4f}, p bilateral = {(1 + np.sum(np.abs(sim - sim.mean()) >= abs(obs - sim.mean()))) / (len(sim) + 1):.4f}")
    print("   ", {int(a): round(float(zd[anos == a][0]), 2) for a in PRIMEIROS if ok[anos == a][0]})
saida.round(4).to_csv(os.path.join(OUT, 'tabela54_passado_futuro.csv'), index=False, encoding='utf-8-sig')
print("\n[OK] tabela54_passado_futuro.csv salva")
