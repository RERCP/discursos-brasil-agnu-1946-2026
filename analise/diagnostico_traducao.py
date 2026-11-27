# -*- coding: utf-8 -*-
"""
Diagnóstico de estilo para localizar os textos traduzidos.

Até a década de 1970, parte dos discursos da coletânea da FUNAG é tradução, sem
indicação. Este programa calcula, para cada discurso, um perfil de palavras
gramaticais que não depende do assunto e mede o afastamento de estilo em
relação aos discursos anteriores, para localizar a passagem de textos
traduzidos para textos originais.
"""

import os, re, io, sys, contextlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
sys.path.insert(0, OUT)
from medida_afastamento import padronizar
_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
anos = np.array([c['ano'] for c in corpus]); N = len(corpus)
pd.set_option('display.width', 250)


def brutos(texto):
    return re.sub(r'[^a-zà-ÿ\s]', ' ', texto.lower().replace('-', ' ')).split()


toks = [np.array(brutos(c['texto'])) for c in corpus]
n_pal = np.array([len(t) for t in toks])
FUNC = list(pd.Series([w for t in toks for w in t if w in _C1]).value_counts().index[:120])


def perfil(amostras):
    F = np.array([[np.sum(a == w) for w in FUNC] for a in amostras], dtype=float) / np.array([len(a) for a in amostras])[:, None]
    return (F - F.mean(0)) / F.std(0)


def delta_base(Z, janela=10):
    d = np.full(N, np.nan)
    for i in range(janela, N):
        d[i] = np.abs(Z[i] - Z[i - janela:i].mean(0)).mean()
    return d


print("=" * 78)
print("DIAGNOSTICO DO EFEITO DE TRADUCAO")
print("=" * 78)
Z = perfil(toks)
d_sem = delta_base(Z); v = ~np.isnan(d_sem)
r0, p0 = stats.spearmanr(d_sem[v], n_pal[v])
ALVO = int(n_pal.min()); REP = 100; rng = np.random.default_rng(42); acc = np.zeros(N)
for _ in range(REP):
    acc += np.nan_to_num(delta_base(perfil([rng.choice(t, size=ALVO, replace=False) for t in toks])))
d_estilo = acc / REP; d_estilo[:10] = np.nan
r1, p1 = stats.spearmanr(d_estilo[v], n_pal[v])
print(f"Distancia de estilo sem controle de extensao: Spearman com o numero de palavras = {r0:.3f} (p={p0:.1e})")
print(f"Distancia de estilo com todos os discursos reduzidos a {ALVO} palavras ({REP} sorteios): Spearman = {r1:.3f} (p={p1:.3f})")
z_estilo = padronizar(d_estilo)
print("Escore de estilo, 1956-1962:", {int(a): round(float(z_estilo[anos == a][0]), 2) for a in range(1956, 1963)})
print("Anos com escore de estilo acima de 1,5 em valor absoluto:", [int(a) for a in anos[np.abs(np.nan_to_num(z_estilo)) > 1.5]])

MARC = {
    'segunda_pessoa_plural': r'\b(vós|vos|vosso|vossa|vossos|vossas)\b',
    'mesoclise': r'\b\w+-(se|nos|lhe|lhes|me|te|o|a|os|as|lo|la|los|las)-(á|ão|ia|iam|emos|ei|ás|íamos)\b',
    'enclise_composta': r'\b\w+-se-(nos|lhe|me)\b|\b\w+-nos-(ia|á)\b',
    'calque_minha_delegacao': r'\bminha delegação\b',
    'parabenizar': r'\bparabeniz\w*',
    'residuo_ingles': r'\b(the|of|and|summit|at)\b',
}
marc = pd.DataFrame([{'ano': c['ano'], 'palavras': int(n), **{k: len(re.findall(p, c['texto'].lower())) / n * 1000 for k, p in MARC.items()}}
                     for c, n in zip(corpus, n_pal)])
marc['indice_registro_original'] = marc[['segunda_pessoa_plural', 'mesoclise', 'enclise_composta']].sum(axis=1)
marc['indice_traducao'] = marc[['calque_minha_delegacao', 'parabenizar', 'residuo_ingles']].sum(axis=1)
marc['dist_estilo'] = d_estilo; marc['z_estilo'] = z_estilo

ate = anos <= 1990
grupos = fcluster(linkage(Z[ate], method='ward'), 2, criterion='maxclust')
marc.loc[ate, 'grupo_estilo_1946_1990'] = grupos
print("\nAgrupamento dos perfis gramaticais de 1946-1990 em dois conjuntos:")
for g in (1, 2):
    print(f"   grupo {g}: {[int(a) for a in anos[ate][grupos == g]]}")
print("\nMarcas de registro por mil palavras, 1950-1962:")
print(marc[(marc.ano >= 1950) & (marc.ano <= 1962)][['ano', 'palavras', 'indice_registro_original', 'indice_traducao', 'z_estilo']].round(2).to_string(index=False))

t25 = pd.read_csv(os.path.join(OUT, 'tabela25_ruptura_datadriven.csv'))
d_lex = t25['dist_jsd_rarefeita'].values
marc['z_lexical_serie_completa'] = t25['z_serie_completa'].values
print("\nSpearman entre a distancia do vocabulario e a de estilo (ambas com controle de extensao):")
for rot, m in [('1956-' + str(anos[-1]), v), ('1956-1975', (anos >= 1956) & (anos <= 1975)), ('1976-' + str(anos[-1]), anos >= 1976)]:
    r, p = stats.spearmanr(d_lex[m], d_estilo[m]); print(f"   {rot}: rho = {r:.3f} (p={p:.4f})")
print("\nEscore do vocabulario na serie completa, 1956-1960:", {int(a): round(float(t25['z_serie_completa'].values[anos == a][0]), 2) for a in range(1956, 1961)})
print("Classificacao do vocabulario conforme o ano em que a padronizacao comeca:")
for corte in (1956, 1961, 1971, 1976):
    zc = padronizar(d_lex, anos >= corte)
    print(f"   desde {corte}: acima de 1,5: {[int(a) for a in anos[np.nan_to_num(zc) > 1.5]]} | abaixo de -1,5: {[int(a) for a in anos[np.nan_to_num(zc) < -1.5]]} "
          f"| 1985: {zc[anos == 1985][0]:.2f} | 2019: {zc[anos == 2019][0]:.2f}")
    marc[f'z_lexical_desde_{corte}'] = zc
marc.round(4).to_csv(os.path.join(OUT, 'tabela43_diagnostico_traducao.csv'), index=False, encoding='utf-8-sig')

fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
axes[0].bar(marc['ano'], marc['indice_registro_original'], color='#4e79a7', label='registro original (2ª pessoa do plural, mesóclise, ênclise composta)')
axes[0].bar(marc['ano'], -marc['indice_traducao'], color='#e15759', label='marcas de tradução (decalques, resíduos em inglês)')
axes[0].axhline(0, color='black', linewidth=0.6)
axes[0].set_ylabel('ocorrências por mil palavras'); axes[0].legend(fontsize=8, loc='upper right')
axes[0].set_title('Marcas de registro por discurso', fontsize=10)
axes[1].plot(marc['ano'], marc['z_lexical_serie_completa'], marker='o', markersize=3, label='afastamento do vocabulário', color='#2c3e50')
axes[1].plot(marc['ano'], marc['z_estilo'], marker='s', markersize=3, label='afastamento do estilo (palavras gramaticais)', color='#f28e2b')
for lim in (1.5, -1.5):
    axes[1].axhline(lim, color='#e15759', linestyle='--', linewidth=0.8)
axes[1].set_ylabel('escore (linha de base de 10 anos)'); axes[1].legend(fontsize=8); axes[1].set_xlabel('Ano')
axes[1].set_title('Afastamento do vocabulário e do estilo, ambos com controle de extensão', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'figuras', 'fig_a2_06_diagnostico_traducao.png'), dpi=150)
print("\n[OK] tabela43_diagnostico_traducao.csv e fig_a2_06_diagnostico_traducao.png salvas")
