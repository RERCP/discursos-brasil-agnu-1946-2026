# -*- coding: utf-8 -*-
"""
Efeito dos governos sobre o vocabulário.

Compara a distância entre pares de discursos separados por até seis anos,
dentro do mesmo governo e entre governos diferentes, com a mesma defasagem. A
significância do efeito é calculada por permutação, em cinco mil calendários
fictícios nos quais os dezenove mandatos aparecem em ordem sorteada. Também
mede a mudança entre o último discurso de cada governo e o primeiro do
seguinte.
"""

import os, io, sys, json, contextlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
sys.path.insert(0, OUT)
from medida_afastamento import preparar, contagens

_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
anos = np.array([c['ano'] for c in corpus]); N = len(corpus)
ids, vocab = preparar(textos_tok); V = len(vocab); ALVO = int(min(len(a) for a in ids))
rng = np.random.default_rng(20261010)
pd.set_option('display.width', 250)

# presidente em exercicio na data de cada discurso (setembro de cada ano)
MANDATOS = [(1946, 1950, 'Dutra'), (1951, 1953, 'Vargas'), (1954, 1955, 'Café Filho'), (1956, 1960, 'Kubitschek'), (1961, 1963, 'Goulart'),
            (1964, 1966, 'Castello Branco'), (1967, 1969, 'Costa e Silva'), (1970, 1973, 'Médici'), (1974, 1978, 'Geisel'), (1979, 1984, 'Figueiredo'),
            (1985, 1989, 'Sarney'), (1990, 1992, 'Collor'), (1993, 1994, 'Itamar'), (1995, 2002, 'FHC'), (2003, 2010, 'Lula 1-2'),
            (2011, 2015, 'Dilma'), (2016, 2018, 'Temer'), (2019, 2022, 'Bolsonaro'), (2023, 2026, 'Lula 3')]
gov = np.array([next(n for a, b, n in MANDATOS if a <= y <= b) for y in anos])
disc = sorted(json.load(open(os.path.join(BASE, 'corpus_brasil_onu_1946_2026_COMPLETO.json'), encoding='utf-8'))['discursos'], key=lambda x: int(x['ano']))
pres = np.array([d_['orador'].startswith('President') for d_ in disc])

print("=" * 78)
print("DISTANCIA ENTRE PARES DE DISCURSOS: MESMO GOVERNO x GOVERNOS DIFERENTES")
print("=" * 78)
GAP = 6; REP = 300
D = np.zeros((N, N))
for _ in range(REP):
    C = contagens([rng.choice(a, size=ALVO, replace=False) for a in ids], V); P = C / C.sum(axis=1, keepdims=True)
    for i in range(N):
        for j in range(i + 1, min(i + GAP + 1, N)):
            D[i, j] += jensenshannon(P[i], P[j], base=2)
D /= REP
pares = [(i, j) for i in range(N) for j in range(i + 1, min(i + GAP + 1, N)) if anos[i] >= 1951]
T = pd.DataFrame({'ano_i': [anos[i] for i, j in pares], 'ano_j': [anos[j] for i, j in pares], 'defasagem': [j - i for i, j in pares],
                  'dist': [D[i, j] for i, j in pares], 'mesmo_governo': [gov[i] == gov[j] for i, j in pares],
                  'mesmo_tipo_orador': [pres[i] == pres[j] for i, j in pares]})
print("Distancia media por defasagem (anos), dentro do mesmo governo e entre governos:")
linhas = []
for g in range(1, GAP + 1):
    s = T[T.defasagem == g]; a, b = s[s.mesmo_governo]['dist'], s[~s.mesmo_governo]['dist']
    if len(a) >= 3 and len(b) >= 3:
        u, p = stats.mannwhitneyu(b, a, alternative='greater')
        linhas.append({'defasagem': g, 'mesmo_governo': round(a.mean(), 4), 'n_mesmo': len(a), 'governos_diferentes': round(b.mean(), 4), 'n_diferentes': len(b),
                       'diferenca_em_dp': round((b.mean() - a.mean()) / s['dist'].std(), 2), 'p_unilateral': round(p, 4)})
d1 = pd.DataFrame(linhas); print(d1.to_string(index=False))


def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; return b


# regressao: distancia ~ defasagem (efeitos fixos) + governos diferentes + tipos de orador diferentes; inferencia por permutacao dos mandatos
Xd = np.column_stack([(T.defasagem == g).astype(float) for g in range(2, GAP + 1)])
y = T['dist'].values
b_obs = ols(y, np.column_stack([Xd, (~T.mesmo_governo).astype(float), (~T.mesmo_tipo_orador).astype(float)]))
coef_gov, coef_or = b_obs[-2], b_obs[-1]
# Inferencia por permutacao do calendario. Duas formas, ambas preservam a duracao dos mandatos e a contiguidade dos anos:
#  (a) ordem dos mandatos sorteada (as mesmas 19 duracoes, em outra sequencia), B sorteios;
#  (b) deslocamento circular do calendario: enumeracao das N-1 posicoes possiveis.
# O valor de p inclui o calendario observado: (b + 1) / (m + 1) (Phipson; Smyth, 2010).
B = 5000
idx_i = np.array([i for i, j in pares]); idx_j = np.array([j for i, j in pares])
DUR = [b_ - a_ + 1 for a_, b_, _ in MANDATOS]


def calendario_sorteado():
    o = rng.permutation(len(DUR)); return np.repeat(np.arange(len(DUR)), [DUR[k] for k in o])


def coef(gp, pp):
    return ols(y, np.column_stack([Xd, (gp[idx_i] != gp[idx_j]).astype(float), (pp[idx_i] != pp[idx_j]).astype(float)]))


sim_g = np.array([coef(calendario_sorteado(), pres)[-2] for _ in range(B)])
p_g_uni = (1 + np.sum(sim_g >= coef_gov)) / (B + 1); p_g_bi = (1 + np.sum(np.abs(sim_g - sim_g.mean()) >= abs(coef_gov - sim_g.mean()))) / (B + 1)
circ_g = np.array([coef(np.roll(gov, s), pres)[-2] for s in range(1, N)])
circ_o = np.array([coef(gov, np.roll(pres, s))[-1] for s in range(1, N)])
p_g_circ = (1 + np.sum(circ_g >= coef_gov)) / N; p_o_circ = (1 + np.sum(circ_o >= coef_or)) / N
dp = y.std()
print(f"\nRegressao com efeito fixo de defasagem (n={len(y)} pares, defasagens de 1 a {GAP} anos):")
print(f"   governos diferentes:      coeficiente = {coef_gov:.4f} ({coef_gov / dp:.2f} desvio-padrao da distancia)")
print(f"      permutacao da ordem dos mandatos ({B} sorteios): p unilateral = {p_g_uni:.4f} | p bilateral = {p_g_bi:.4f} | maior coeficiente simulado = {sim_g.max():.4f}")
print(f"      deslocamento circular ({N - 1} posicoes): {int(np.sum(circ_g >= coef_gov))} com coeficiente igual ou maior; p = {p_g_circ:.4f}")
print(f"   tipos de orador diferentes: coeficiente = {coef_or:.4f} ({coef_or / dp:.2f} desvio-padrao) | deslocamento circular: p = {p_o_circ:.4f}")
ef_def = np.concatenate([[0], b_obs[1:GAP]])
print("   efeito da defasagem (em relacao a 1 ano):", {g: round(float(e), 4) for g, e in zip(range(1, GAP + 1), ef_def)})
print(f"   para comparacao: a troca de governo equivale a {coef_gov / (ef_def[-1] / (GAP - 1)):.1f} anos de deriva do vocabulario")

# anos consecutivos: quais transicoes mais se destacam
c = T[(T.defasagem == 1) & (T.ano_j >= 1961)].copy(); c['z'] = (c['dist'] - c['dist'].mean()) / c['dist'].std()
print("\nPares de anos consecutivos (1961+): transicoes de governo ordenadas pelo escore da distancia:")
print(c[~c.mesmo_governo].sort_values('z', ascending=False)[['ano_i', 'ano_j', 'z']].round(2).to_string(index=False))
print("Pares consecutivos mais distantes dentro de um mesmo governo:", c[c.mesmo_governo].sort_values('z', ascending=False).head(6)[['ano_i', 'ano_j', 'z']].round(2).values.tolist())
sem = c[~c.ano_j.isin([1985, 2019])]
u, p = stats.mannwhitneyu(sem[~sem.mesmo_governo]['dist'], sem[sem.mesmo_governo]['dist'], alternative='greater')
print(f"Consecutivos, sem 1985 e 2019: transicoes media z = {sem[~sem.mesmo_governo]['z'].mean():.2f}, mesmo governo = {sem[sem.mesmo_governo]['z'].mean():.2f}, Mann-Whitney p unilateral = {p:.3f}")
# o mesmo contraste por permutacao da ordem dos mandatos (pares consecutivos de 1961 em diante, sem os que chegam a 1985 e a 2019)
ci = np.array([i for i in range(N - 1) if anos[i + 1] >= 1961 and anos[i + 1] not in (1985, 2019)]); dc = np.array([D[i, i + 1] for i in ci])


def contraste(gp):
    dif_ = gp[ci] != gp[ci + 1]; return dc[dif_].mean() - dc[~dif_].mean()


obs_c = contraste(gov); sim_c = np.array([contraste(calendario_sorteado()) for _ in range(B)])
print(f"   por permutacao da ordem dos mandatos: diferenca observada = {obs_c / dc.std():.2f} dp | p unilateral = {(1 + np.sum(sim_c >= obs_c)) / (B + 1):.4f} | "
      f"p bilateral = {(1 + np.sum(np.abs(sim_c - sim_c.mean()) >= abs(obs_c - sim_c.mean()))) / (B + 1):.4f}")
ct = np.array([i for i in range(N - 1) if anos[i + 1] >= 1961]); dct = np.array([D[i, i + 1] for i in ct])
obs_t = dct[gov[ct] != gov[ct + 1]].mean() - dct[gov[ct] == gov[ct + 1]].mean()
sim_t = np.array([(lambda g_: dct[g_[ct] != g_[ct + 1]].mean() - dct[g_[ct] == g_[ct + 1]].mean())(calendario_sorteado()) for _ in range(B)])
print(f"   com todas as transicoes: diferenca = {obs_t / dct.std():.2f} dp | p unilateral = {(1 + np.sum(sim_t >= obs_t)) / (B + 1):.4f}")
T.round(5).to_csv(os.path.join(OUT, 'tabela55_pares_governos.csv'), index=False, encoding='utf-8-sig')
d1.to_csv(os.path.join(OUT, 'tabela56_governos_por_defasagem.csv'), index=False, encoding='utf-8-sig')

print("\n" + "=" * 78)
print("1985 E 2019 COM CONTROLE DO TIPO DE ORADOR")
print("=" * 78)
t25 = pd.read_csv(os.path.join(OUT, 'tabela25_ruptura_datadriven.csv'))
z = t25['z'].values; m = ~np.isnan(z)
prop_pres_base = np.array([pres[max(0, i - 10):i].mean() if i >= 10 else np.nan for i in range(N)])
troca_tipo = np.abs(pres.astype(float) - prop_pres_base)                      # o orador e de tipo diferente do predominante na linha de base
print("Presidentes na tribuna (1961+):", [int(a) for a in anos[m & pres]])
print("1985: orador presidente, proporcao de presidentes na linha de base = %.1f | 2019: %.1f" % (prop_pres_base[anos == 1985][0], prop_pres_base[anos == 2019][0]))
X = np.column_stack([np.ones(m.sum()), (anos[m] - 1990) / 10, pres[m].astype(float), troca_tipo[m]])
b = np.linalg.lstsq(X, z[m], rcond=None)[0]; res = z[m] - X @ b
print(f"Regressao do escore em ano, presidente e orador de tipo diferente da linha de base: coef. presidente = {b[2]:.2f}, coef. tipo diferente = {b[3]:.2f}")
zr = (res - res.mean()) / res.std(); am = anos[m]
print("Escore residual: 1985 = %.2f | 2019 = %.2f | 2002 = %.2f" % (zr[am == 1985][0], zr[am == 2019][0], zr[am == 2002][0]))
print("   acima de 1,5:", [int(a) for a in am[zr > 1.5]], "| abaixo de -1,5:", [int(a) for a in am[zr < -1.5]])
print("Presidentes cuja linha de base era majoritariamente de chanceleres (proporcao de presidentes < 0,3):")
for a in am[(pres[m]) & (prop_pres_base[m] < 0.3)]:
    print(f"   {int(a)}: z = {z[anos == a][0]:5.2f} (presidentes na base: {prop_pres_base[anos == a][0]:.1f})")
# efeito do orador sem os dois anos extremos
m2 = m & ~np.isin(anos, [1985, 2019]) & (anos >= 1985)
u, p = stats.mannwhitneyu(z[m2 & pres], z[m2 & ~pres])
print(f"Desde 1985, sem 1985 e 2019: escore medio de presidentes = {z[m2 & pres].mean():.2f} (n={int((m2 & pres).sum())}), outros = {z[m2 & ~pres].mean():.2f} (n={int((m2 & ~pres).sum())}), p = {p:.3f}")
print("\n[OK] tabela55 e tabela56 salvas")
