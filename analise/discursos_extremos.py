# -*- coding: utf-8 -*-
"""
Discursos com os valores extremos de cada medida.

Para os discursos com o valor máximo de cada categoria do dicionário e para os
anos de maior e de menor afastamento do vocabulário, calcula indicadores de
problemas de extração do texto e grava o texto limpo, com as ocorrências dos
termos do dicionário, para leitura integral.
"""

import os, re, io, contextlib
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raiz do pacote de replicacao
OUT = os.path.join(BASE, "analise")
_v3 = open(os.path.join(OUT, "analise_principal.py"), encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(_v3[:_v3.index('# 2. Vetorizacao TF-IDF unica')])
    exec(_v3[_v3.index("_SIGLAS = {'odm'"):_v3.index('for c in corpus:\n    tn = _normalizar')])
INSP = os.path.join(OUT, 'inspecao_discursos'); os.makedirs(INSP, exist_ok=True)
pd.set_option('display.width', 250)

_PT = {'de', 'a', 'o', 'que', 'e', 'do', 'da', 'em', 'um', 'para', 'com', 'não', 'uma', 'os', 'no', 'se', 'na', 'por', 'mais', 'as', 'dos', 'como', 'mas', 'ao', 'das'}
_EN = {'the', 'of', 'and', 'to', 'in', 'is', 'that', 'for', 'it', 'with', 'as', 'on'}
dic = dict(DICIONARIOS_V3)
dic['Paz e Segurança (composto)'] = DICIONARIOS_V3['Multilateralismo Ativo'] + DICIONARIOS_V3['Desarmamento e Não-Proliferação']
t25 = pd.read_csv(os.path.join(OUT, 'tabela25_ruptura_datadriven.csv')).set_index('ano')

maximos = [(2002, 'Paz e Segurança (composto)'), (2005, 'Direitos Humanos e Democracia'), (2023, 'Desenvolvimento e Assimetria N-S'),
           (1961, 'Autonomia e Soberania'), (2007, 'Meio Ambiente e Diplomacia Climática')]
afast = [(1985, 'maior afastamento'), (2019, 'maior afastamento'), (2002, 'menor afastamento'), (1968, 'menor afastamento'),
         (1987, 'menor afastamento'), (2006, 'menor afastamento'), (1958, 'serie completa, acima de 1,5'), (1959, 'serie completa, acima de 1,5'),
         (2023, 'maior salto em relacao ao ano anterior'), (2026, 'discurso mais recente')]
n_todos = np.array([len(c['texto'].split()) for c in corpus])


def indicadores(c):
    pal = c['texto'].lower().split(); n = len(pal)
    grams = [' '.join(pal[i:i + 8]) for i in range(max(n - 7, 0))]
    return (n, sum(w in _PT for w in pal) / n, sum(w in _EN for w in pal) / n, 1 - len(set(grams)) / max(len(grams), 1),
            len(re.findall(r'[^\w\s.,;:!?()\-–—"\'“”‘’%/ªº°$§…×]', c['texto'])) / len(c['texto']))


linhas = []
for ano, motivo, cat in [(a, f'maximo de {c_}', c_) for a, c_ in maximos] + [(a, m, None) for a, m in afast]:
    c = next(x for x in corpus if x['ano'] == ano); n, pt, en, rep, lixo = indicadores(c); tn = _normalizar(c['texto'])
    linha = {'ano': ano, 'motivo': motivo, 'palavras': n, 'percentil_tamanho': round(stats.percentileofscore(n_todos, n), 1),
             'escore_afastamento': round(float(t25.loc[ano, 'z']), 2) if not np.isnan(t25.loc[ano, 'z']) else round(float(t25.loc[ano, 'z_serie_completa']), 2),
             'prop_funcionais_pt': round(pt, 3), 'prop_funcionais_en': round(en, 3), 'prop_8gramas_repetidos': round(rep, 4), 'prop_caracteres_estranhos': round(lixo, 5)}
    with open(os.path.join(INSP, f'{ano}.txt'), 'w', encoding='utf-8') as f:
        f.write(f"ANO {ano} -- {motivo} -- {c['periodo']}\n{n} palavras (percentil {linha['percentil_tamanho']:.0f} do corpus)\n\n")
        for cat_ in ([cat] if cat else list(dic)[-1:] + list(DICIONARIOS_V3)):
            oc = sorted((m.start(), m.end(), t) for t in dic[cat_] for m in _padrao(t).finditer(tn))
            cont = pd.Series([t for _, _, t in oc]).value_counts() if oc else pd.Series(dtype=int)
            f.write(f"{cat_}: {contar_categoria(tn, dic[cat_])} ocorrencias | " + '; '.join(f'{t} ({q})' for t, q in cont.items()) + '\n')
            if cat:
                linha['n_ocorrencias'] = contar_categoria(tn, dic[cat_]); linha['termos_mais_frequentes'] = '; '.join(f'{t} ({q})' for t, q in cont.head(6).items())
                f.write("\nCONCORDANCIAS (70 caracteres de cada lado):\n")
                for s_, e_, t in oc: f.write(f"  ...{tn[max(0, s_ - 70):s_]}[[{tn[s_:e_]}]]{tn[e_:e_ + 70]}...\n")
        f.write("\n" + "=" * 70 + "\nTEXTO INTEGRAL (apos limpeza)\n" + "=" * 70 + "\n" + c['texto'])
    linhas.append(linha)
r7 = pd.DataFrame(linhas)
print(r7.drop(columns=['termos_mais_frequentes']).to_string(index=False))
print(f"\nReferencia do corpus (mediana): proporcao de palavras funcionais do portugues = {np.median([indicadores(c)[1] for c in corpus]):.3f}")
r7.to_csv(os.path.join(OUT, 'tabela42_inspecao_discursos_extremos.csv'), index=False, encoding='utf-8-sig')
print(f"[OK] tabela42 e textos em {os.path.relpath(INSP, BASE)}")
