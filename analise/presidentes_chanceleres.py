# -*- coding: utf-8 -*-
"""
Discursos lidos por presidentes e por chanceleres.

Compara, a partir de 1985, o peso do vocabulário recente e o afastamento do
vocabulário nos discursos lidos por presidentes e nos lidos por chanceleres ou
chefes de delegação, por regressão com erros-padrão robustos à
autocorrelação (Newey-West) e por permutação.
"""

import os, json
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
pd.set_option('display.width', 250)

disc = sorted(json.load(open(os.path.join(BASE, "corpus_brasil_onu_1946_2026_COMPLETO.json"), encoding='utf-8'))['discursos'], key=lambda x: int(x['ano']))
d = pd.DataFrame({'ano': [int(x['ano']) for x in disc], 'orador': [x['orador'] for x in disc],
                  'palavras': [len(x['texto'].split()) for x in disc]}).set_index('ano')
d['presidente'] = d['orador'].str.match(r'President')

# peso dos topicos: media de trinta estimacoes do modelo (tabela62), mais estavel do que uma estimacao unica
topicos = pd.read_csv(os.path.join(OUT, 'tabela62_topicos_discurso_30_estimacoes.csv')).set_index('ano')[['A_media', 'B_media', 'C_media']]
topicos = topicos.rename(columns={'A_media': 'topico_antigo', 'B_media': 'topico_intermediario', 'C_media': 'topico_recente'})
t25 = pd.read_csv(os.path.join(OUT, 'tabela25_ruptura_datadriven.csv')).set_index('ano')
topicos = topicos.join(pd.read_csv(os.path.join(OUT, 'tabela65_dois_topicos_discurso_30_estimacoes.csv')).set_index('ano')['recente_media'].rename('recente_modelo_dois_topicos'))
d = d.join(topicos).join(t25[['z', 'z_cos_rarefeita']].rename(columns={'z': 'escore_afastamento', 'z_cos_rarefeita': 'escore_afastamento_cosseno'}))
d['presidentes_na_linha_de_base'] = [d['presidente'].iloc[max(0, i - 10):i].mean() if i >= 10 else np.nan for i in range(len(d))]


def ols_hac(y, X, lag=3):
    """Minimos quadrados com erros-padrao de Newey-West (nucleo de Bartlett)."""
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lag + 1):
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None]); S += (1 - l / (lag + 1)) * (G + G.T)
    V = XtXi @ S @ XtXi * len(y) / (len(y) - X.shape[1]); se = np.sqrt(np.diag(V))
    return b, se, 2 * stats.t.sf(np.abs(b / se), len(y) - X.shape[1])


print("=" * 78)
print("TIPO DE ORADOR: PRESIDENTES E DEMAIS REPRESENTANTES")
print("=" * 78)
print(f"Discursos lidos por presidentes: {int(d.presidente.sum())} de {len(d)} | antes de 1985: {d[(d.index < 1985) & d.presidente].index.tolist()}")
p = d[d.index >= 1985].copy(); pr = p.presidente.values
print(f"De 1985 em diante: {int(pr.sum())} de presidentes e {int((~pr).sum())} de outros representantes: {p[~pr].index.tolist()}")
print(f"Palavras por discurso: presidentes mediana {int(p[pr].palavras.median())}, outros mediana {int(p[~pr].palavras.median())}")

rng = np.random.default_rng(42); linhas = []
for var in ['recente_modelo_dois_topicos', 'topico_recente', 'topico_intermediario', 'topico_antigo', 'escore_afastamento', 'escore_afastamento_cosseno']:
    y = p[var].values; ano_c = (p.index.values - 2005) / 10
    b1, se1, p1 = ols_hac(y, np.column_stack([ano_c, pr.astype(float)]))
    b2, se2, p2 = ols_hac(y, np.column_stack([ano_c, pr.astype(float), np.log(p.palavras.values)]))
    # permutacao por deslocamento circular da sequencia de oradores
    X0 = np.column_stack([np.ones(len(y)), ano_c]); res = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
    obs = res[pr].mean() - res[~pr].mean()
    perm = [np.roll(pr, s) for s in range(1, len(pr))]
    p_perm = (1 + np.sum([abs(res[q].mean() - res[~q].mean()) >= abs(obs) for q in perm])) / (len(perm) + 1)   # inclui a sequencia observada
    linhas.append({'medida': var, 'media_presidentes': round(float(y[pr].mean()), 3), 'media_outros': round(float(y[~pr].mean()), 3),
                   'efeito_presidente_controle_ano': round(float(b1[2]), 3), 'erro_padrao': round(float(se1[2]), 3), 'p': round(float(p1[2]), 4),
                   'efeito_com_controle_extensao': round(float(b2[2]), 3), 'p_com_extensao': round(float(p2[2]), 4),
                   'p_permutacao_circular': round(float(p_perm), 4)})
res_df = pd.DataFrame(linhas)
print("\n--- 1985 em diante: efeito de o orador ser presidente ---")
print(res_df.to_string(index=False))

print("\n--- Sem os dois anos de maior afastamento (1985 e 2019) ---")
q = p[~p.index.isin([1985, 2019])]; qr = q.presidente.values
for var in ['escore_afastamento', 'escore_afastamento_cosseno']:
    u, pv = stats.mannwhitneyu(q[var][qr], q[var][~qr])
    b, se, pp = ols_hac(q[var].values, np.column_stack([(q.index.values - 2005) / 10, qr.astype(float)]))
    print(f"   {var}: presidentes {q[var][qr].mean():.2f} (n={int(qr.sum())}), outros {q[var][~qr].mean():.2f} (n={int((~qr).sum())}), "
          f"Mann-Whitney p={pv:.3f} | efeito com controle do ano = {b[2]:.2f} (p={pp[2]:.4f})")

print("\n--- Presidentes cuja linha de base era majoritariamente de chanceleres ---")
s = d[(d.index >= 1961) & d.presidente & (d.presidentes_na_linha_de_base < 0.3)]
print(s[['escore_afastamento', 'presidentes_na_linha_de_base']].round(2).to_string())

print("\n--- Discursos de outros representantes e presidentes dos anos vizinhos (topico recente) ---")
for ano in p[~pr].index:
    viz = [y for y in (ano - 1, ano + 1) if y in p.index and p.loc[y, 'presidente']]
    if viz:
        print(f"  {ano}: {p.loc[ano, 'topico_recente']:.2f} | presidentes vizinhos: " + ', '.join(f"{y}: {p.loc[y, 'topico_recente']:.2f}" for y in viz)
              + f"   || modelo de dois topicos: {p.loc[ano, 'recente_modelo_dois_topicos']:.2f} | " + ', '.join(f"{y}: {p.loc[y, 'recente_modelo_dois_topicos']:.2f}" for y in viz))
nao = p[~pr]
print("--- O topico recente cresce tambem entre os discursos que nao sao de presidentes ---")
for ini, fim in [(1986, 1988), (1992, 1999), (2000, 2010)]:
    s_ = nao[(nao.index >= ini) & (nao.index <= fim)]; print(f"  {ini}-{fim}: media {s_['topico_recente'].mean():.2f} | modelo de dois topicos {s_['recente_modelo_dois_topicos'].mean():.2f} (n={len(s_)})")

res_df.to_csv(os.path.join(OUT, 'tabela45_tipo_orador.csv'), index=False, encoding='utf-8-sig')
d.round(4).to_csv(os.path.join(OUT, 'tabela46_orador_por_discurso.csv'), encoding='utf-8-sig')
print("\n[OK] tabela45_tipo_orador.csv e tabela46_orador_por_discurso.csv salvas")
