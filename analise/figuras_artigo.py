# -*- coding: utf-8 -*-
"""
Figuras do artigo.

Gera as cinco figuras do artigo em PNG (300 dpi) e SVG e grava os dados de cada
uma em CSV:
  figura1  afastamento do vocabulário de cada discurso, 1961-2026;
  figura2  distância média entre pares de discursos do mesmo governo e de
           governos diferentes, por número de anos de separação;
  figura3  distância entre o último discurso de cada governo e o primeiro do
           seguinte;
  figura4  parcela de cada discurso ocupada pelos vocabulários anterior e
           recente;
  figura5  concentração de cada categoria do dicionário nos dois vocabulários.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DADOS = os.path.join(BASE, 'analise')
SAIDA = os.path.join(BASE, 'figuras_artigo')
CSV = os.path.join(SAIDA, 'dados_figuras')
os.makedirs(CSV, exist_ok=True)

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.linewidth': 0.6, 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.labelcolor': '#0b0b0b', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'savefig.facecolor': 'white', 'svg.fonttype': 'none'})
AZUL, LARANJA, VERMELHO = '#2a78d6', '#eb6834', '#e34948'
CINZA, CINZA_CLARO, TEXTO, TEXTO2 = '#b9b8b2', '#f0efec', '#0b0b0b', '#52514e'
LARGURA = 6.3          # polegadas, cerca de 16 cm


def gravar(fig, n):
    fig.savefig(os.path.join(SAIDA, f'figura{n}.png'), dpi=300)
    fig.savefig(os.path.join(SAIDA, f'figura{n}.svg'))
    plt.close(fig)
    im = plt.imread(os.path.join(SAIDA, f'figura{n}.png'))
    plt.imsave(os.path.join(SAIDA, f'figura{n}_texto.png'), im[::2, ::2])


def num(x, casas=2):
    return f'{x:.{casas}f}'.replace('.', ',').replace('-', '−')


def grade(ax, eixo='y'):
    ax.grid(axis=eixo, color='#e4e3df', linewidth=0.6); ax.set_axisbelow(True)


# ------------------------------------------------------------------ Figura 1: afastamento por ano
t25 = pd.read_csv(os.path.join(DADOS, 'tabela25_ruptura_datadriven.csv'))
t51 = pd.read_csv(os.path.join(DADOS, 'tabela51_primeiros_discursos.csv'))
s = t25[t25['ano'] >= 1961][['ano', 'z']].reset_index(drop=True)
primeiros = set(t51['ano'])
SOBRENOME = {1961: 'Goulart', 1964: 'Castello Branco', 1967: 'Costa e Silva', 1970: 'Médici', 1974: 'Geisel', 1979: 'Figueiredo',
             1985: 'Sarney', 1990: 'Collor', 1993: 'Itamar', 1995: 'Cardoso', 2003: 'Lula', 2011: 'Dilma', 2016: 'Temer',
             2019: 'Bolsonaro', 2023: 'Lula'}
cor = [VERMELHO if z > 1.5 else (AZUL if a in primeiros else CINZA) for a, z in zip(s['ano'], s['z'])]
fig, ax = plt.subplots(figsize=(LARGURA, 3.4))
ax.axvspan(1963.5, 1984.5, color=CINZA_CLARO, zorder=0)
ax.text(1974, -3.35, 'Regime militar', ha='center', va='bottom', fontsize=8, color=TEXTO2)
ax.bar(s['ano'], s['z'], width=0.72, color=cor, zorder=2)
ax.axhline(0, color=TEXTO2, linewidth=0.6, zorder=3)
ax.axhline(1.5, color=VERMELHO, linestyle=(0, (4, 3)), linewidth=0.8, zorder=3)
ax.text(1960.6, 1.62, 'limiar de ruptura (1,5)', fontsize=7.5, color=VERMELHO, va='bottom')
for a, z in zip(s['ano'], s['z']):
    if a in primeiros:
        ax.text(a, z + (0.12 if z >= 0 else -0.12), SOBRENOME[a], rotation=90, ha='center', va='bottom' if z >= 0 else 'top',
                fontsize=6.8, color=TEXTO)
ax.set_xlim(1959.8, 2027.2); ax.set_ylim(-3.4, 4.6); ax.set_yticks(range(-3, 5))
ax.set_ylabel('Afastamento do vocabulário\n(desvios-padrão em relação ao habitual)')
ax.legend(handles=[Patch(color=VERMELHO, label='Ruptura'), Patch(color=AZUL, label='Primeiro discurso de um presidente'),
                   Patch(color=CINZA, label='Demais discursos')], loc='upper left', frameon=False, fontsize=7.5, ncol=3,
          bbox_to_anchor=(0, 1.04))
grade(ax); fig.tight_layout(); gravar(fig, 1)
d1 = s.copy(); d1['primeiro_discurso'] = [SOBRENOME.get(a, '') for a in d1['ano']]
d1.columns = ['Ano', 'Afastamento do vocabulário (desvios-padrão)', 'Primeiro discurso do presidente']
d1.to_csv(os.path.join(CSV, 'figura1.csv'), index=False, encoding='utf-8')

# ------------------------------------------------------------------ Figura 2: efeito do governo por defasagem
t55 = pd.read_csv(os.path.join(DADOS, 'tabela55_pares_governos.csv'))
g = t55.groupby(['defasagem', 'mesmo_governo'])['dist'].agg(['mean', 'count']).reset_index()
mesmo = g[g['mesmo_governo']].set_index('defasagem'); dif = g[~g['mesmo_governo']].set_index('defasagem')
fig, ax = plt.subplots(figsize=(LARGURA, 3.0))
ax.plot(dif.index, dif['mean'] * 100, color=VERMELHO, linewidth=2, marker='o', markersize=5, zorder=3)
ax.plot(mesmo.index, mesmo['mean'] * 100, color=AZUL, linewidth=2, marker='o', markersize=5, zorder=3)
ax.text(6.12, dif['mean'].iloc[-1] * 100, 'Discursos de\ngovernos diferentes', va='center', fontsize=8, color=TEXTO)
ax.text(6.12, mesmo['mean'].iloc[-1] * 100 - 0.08, 'Discursos do\nmesmo governo', va='center', fontsize=8, color=TEXTO)
ax.set_xticks(range(1, 7)); ax.set_xlim(0.7, 7.3); ax.set_xlabel('Anos que separam os dois discursos')
ax.set_ylim(89.5, 91.9); ax.set_yticks([90, 91])
ax.set_ylabel('Distância média entre os dois\ndiscursos (0 a 100)')
grade(ax); fig.tight_layout(); gravar(fig, 2)
d2 = pd.DataFrame({'Anos entre os discursos': dif.index,
                   'Mesmo governo: distância média (0 a 100)': (mesmo['mean'] * 100).round(2).values, 'Mesmo governo: pares': mesmo['count'].values,
                   'Governos diferentes: distância média (0 a 100)': (dif['mean'] * 100).round(2).values, 'Governos diferentes: pares': dif['count'].values})
d2.to_csv(os.path.join(CSV, 'figura2.csv'), index=False, encoding='utf-8')

# ------------------------------------------------------------------ Figura 3: transições entre governos
c = t55[(t55['defasagem'] == 1) & (t55['ano_j'] >= 1961)].copy()
c['z'] = (c['dist'] - c['dist'].mean()) / c['dist'].std()
tr = c[~c['mesmo_governo']][['ano_i', 'ano_j', 'z']].sort_values('z').reset_index(drop=True)
TRANSICAO = {1961: 'Kubitschek → Goulart', 1964: 'Goulart → Castello Branco', 1967: 'Castello Branco → Costa e Silva',
             1970: 'Costa e Silva → Médici', 1974: 'Médici → Geisel', 1979: 'Geisel → Figueiredo', 1985: 'Figueiredo → Sarney',
             1990: 'Sarney → Collor', 1993: 'Collor → Itamar', 1995: 'Itamar → Cardoso', 2003: 'Cardoso → Lula',
             2011: 'Lula → Dilma', 2016: 'Dilma → Temer', 2019: 'Temer → Bolsonaro', 2023: 'Bolsonaro → Lula'}
rot = [f'{TRANSICAO[int(a)]} ({int(a)})' for a in tr['ano_j']]
cor = [VERMELHO if int(a) in (1985, 2019) else CINZA for a in tr['ano_j']]
fig, ax = plt.subplots(figsize=(LARGURA, 4.2))
ax.barh(range(len(tr)), tr['z'], height=0.68, color=cor, zorder=2)
ax.axvline(0, color=TEXTO2, linewidth=0.6, zorder=3)
for i, z in enumerate(tr['z']):
    ax.text(z + (0.05 if z >= 0 else -0.05), i, num(z), va='center', ha='left' if z >= 0 else 'right', fontsize=7.5, color=TEXTO)
ax.set_yticks(range(len(tr))); ax.set_yticklabels(rot, fontsize=8); ax.tick_params(axis='y', length=0)
ax.set_xlim(-1.6, 2.6); ax.set_xticks([-1, 0, 1, 2])
ax.set_xlabel('Distância entre o último discurso de um governo e o primeiro do seguinte\n(desvios-padrão em relação à distância habitual entre dois anos consecutivos)')
ax.legend(handles=[Patch(color=VERMELHO, label='Transições com ruptura'), Patch(color=CINZA, label='Demais transições')],
          loc='lower right', frameon=False, fontsize=7.5)
grade(ax, 'x'); fig.tight_layout(); gravar(fig, 3)
d3 = pd.DataFrame({'Transição': [TRANSICAO[int(a)] for a in tr['ano_j']][::-1], 'Último ano do governo anterior': tr['ano_i'].astype(int).values[::-1],
                   'Primeiro ano do governo seguinte': tr['ano_j'].astype(int).values[::-1], 'Distância (desvios-padrão)': tr['z'].round(2).values[::-1]})
d3.to_csv(os.path.join(CSV, 'figura3.csv'), index=False, encoding='utf-8')

# ------------------------------------------------------------------ Figura 4: composição de cada discurso
t65 = pd.read_csv(os.path.join(DADOS, 'tabela65_dois_topicos_discurso_30_estimacoes.csv'))
rec = t65['recente_media'] * 100; ant = 100 - rec
fig, ax = plt.subplots(figsize=(LARGURA, 3.1))
ax.bar(t65['ano'], rec, width=0.8, color=LARANJA, label='Vocabulário recente', zorder=2)
ax.bar(t65['ano'], ant, bottom=rec, width=0.8, color=AZUL, label='Vocabulário anterior', zorder=2)
ax.axhline(50, color='white', linestyle=(0, (3, 2)), linewidth=0.9, zorder=3)
for a, txt in ((1985, '1985'), (1998, '1998'), (2019, '2019')):
    ax.annotate(txt, (a, 100), xytext=(a, 106), ha='center', fontsize=7.5, color=TEXTO,
                arrowprops=dict(arrowstyle='-', color=TEXTO2, linewidth=0.6))
ax.set_xlim(1944.8, 2027.2); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel('Parcela do discurso (%)')
ax.legend(loc='upper left', frameon=False, fontsize=7.5, ncol=2, bbox_to_anchor=(0, 1.13))
for sp in ('left', 'bottom'): ax.spines[sp].set_visible(True)
fig.tight_layout(); gravar(fig, 4)
d4 = pd.DataFrame({'Ano': t65['ano'], 'Vocabulário recente (%)': rec.round(1), 'Vocabulário anterior (%)': ant.round(1),
                   'Desvio-padrão entre estimações (pontos percentuais)': (t65['recente_dp'] * 100).round(1)})
d4.to_csv(os.path.join(CSV, 'figura4.csv'), index=False, encoding='utf-8')

# ------------------------------------------------------------------ Figura 5: categorias nos dois vocabulários
t64 = pd.read_csv(os.path.join(DADOS, 'tabela64_concentracao_categorias_dois_topicos.csv'), index_col=0, encoding='utf-8')
NOME = [('Desarmamento', 'Desarmamento e não proliferação'), ('Autonomia', 'Autonomia e soberania'), ('Multilateralismo', 'Multilateralismo ativo'),
        ('Contesta', 'Contestação à ordem unipolar'), ('Reforma', 'Reforma da arquitetura internacional'),
        ('Proje', 'Projeção de conquistas domésticas'), ('Desenvolvimento', 'Desenvolvimento e assimetria Norte-Sul'),
        ('Com', 'Comércio e inserção econômica'), ('Direitos', 'Direitos humanos e democracia'), ('Integra', 'Integração regional'),
        ('Meio', 'Meio ambiente e diplomacia climática')]
nomes = [next(n for k, n in NOME if str(i).startswith(k)) for i in t64.index]
razao = t64['recente_mediana'] / t64['anterior_mediana']
v = np.log2(razao.values); ordem = np.argsort(v)
fig, ax = plt.subplots(figsize=(LARGURA, 3.6))
for pos, i in enumerate(ordem):
    ax.barh(pos, v[i], height=0.66, color=LARANJA if v[i] > 0 else AZUL, zorder=2)
    vezes = razao.values[i] if v[i] > 0 else 1 / razao.values[i]
    ax.text(v[i] + (0.08 if v[i] > 0 else -0.08), pos, num(vezes, 1) + '×', va='center', ha='left' if v[i] > 0 else 'right', fontsize=7.5, color=TEXTO)
ax.set_yticks(range(len(ordem))); ax.set_yticklabels([nomes[i] for i in ordem], fontsize=8); ax.tick_params(axis='y', length=0)
ax.axvline(0, color=TEXTO2, linewidth=0.6, zorder=3)
ax.set_xticks([-3, -2, -1, 0, 1, 2, 3, 4]); ax.set_xticklabels(['8×', '4×', '2×', 'igual', '2×', '4×', '8×', '16×'])
ax.set_xlim(-3.6, 5.2)
ax.text(-0.15, len(ordem) - 0.1, '← mais presente no vocabulário anterior', ha='right', va='bottom', fontsize=7.8, color=TEXTO2)
ax.text(0.15, len(ordem) - 0.1, 'mais presente no vocabulário recente →', ha='left', va='bottom', fontsize=7.8, color=TEXTO2)
ax.set_ylim(-0.7, len(ordem) + 0.5)
ax.set_xlabel('Quantas vezes a categoria é mais presente em um vocabulário do que no outro')
grade(ax, 'x'); fig.tight_layout(); gravar(fig, 5)
d5 = pd.DataFrame({'Categoria': [nomes[i] for i in ordem], 'Peso no vocabulário anterior (mediana)': t64['anterior_mediana'].values[ordem],
                   'Peso no vocabulário recente (mediana)': t64['recente_mediana'].values[ordem],
                   'Razão recente/anterior': razao.values[ordem].round(2)})
d5.to_csv(os.path.join(CSV, 'figura5.csv'), index=False, encoding='utf-8')

print('[OK] figuras 1 a 5 e dados em', os.path.relpath(SAIDA, BASE))
