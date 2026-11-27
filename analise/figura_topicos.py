# -*- coding: utf-8 -*-
"""
Figura dos tópicos por discurso (material suplementar).

Mostra o peso do vocabulário recente em cada discurso no modelo com dois
tópicos, com a faixa de um desvio-padrão entre estimações, e o peso dos três
tópicos no modelo com três tópicos.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
t2 = pd.read_csv(os.path.join(OUT, 'tabela65_dois_topicos_discurso_30_estimacoes.csv'))
t3 = pd.read_csv(os.path.join(OUT, 'tabela62_topicos_discurso_30_estimacoes.csv'))

fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
ax = axes[0]
ax.bar(t2['ano'], t2['recente_media'], color='#9ecae1', width=0.85, label='peso em cada discurso')
ax.fill_between(t2['ano'], (t2['recente_media'] - t2['recente_dp']).clip(0, 1), (t2['recente_media'] + t2['recente_dp']).clip(0, 1),
                color='#2c3e50', alpha=0.25, step='mid', label='± 1 desvio-padrão entre estimações')
ax.plot(t2['ano'], t2['recente_media'].rolling(5, center=True, min_periods=1).mean(), color='#2c3e50', linewidth=2, label='média móvel de 5 anos')
ax.axhline(0.5, color='#e15759', linestyle='--', linewidth=0.8)
for a in (1985, 2019):
    ax.axvline(a, color='#e15759', linestyle=':', linewidth=0.9)
    ax.text(a + 0.4, 1.02, str(a), fontsize=8, color='#e15759')
ax.set_title('Modelo com dois tópicos: peso do vocabulário recente', fontsize=10)
ax.set_ylabel('Peso no discurso'); ax.set_xlabel('Ano'); ax.set_ylim(0, 1.08); ax.legend(fontsize=8, loc='upper left')

ax = axes[1]
for col, rot, cor in [('A_media', 'A: potências, desarmamento, progresso', '#59a14f'), ('B_media', 'B: cooperação, comunidade, Sul', '#f28e2b'),
                      ('C_media', 'C: democracia, direitos humanos, fome', '#4e79a7')]:
    ax.plot(t3['ano'], t3[col], color=cor, linewidth=0.7, alpha=0.45)
    ax.plot(t3['ano'], t3[col].rolling(5, center=True, min_periods=1).mean(), color=cor, linewidth=2.2, label=rot)
for a in (1985, 2019):
    ax.axvline(a, color='#e15759', linestyle=':', linewidth=0.9)
ax.set_title('Modelo com três tópicos: peso de cada tópico (linha grossa: média móvel de 5 anos)', fontsize=10)
ax.set_xlabel('Ano'); ax.legend(fontsize=8, loc='center left')
fig.suptitle('Peso dos tópicos por discurso, 1946–2026 (média de trinta estimações de cada modelo)', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'figuras', 'fig_a2_09_topicos_30_estimacoes.png'), dpi=150)
print("[OK] fig_a2_09_topicos_30_estimacoes.png salva")
