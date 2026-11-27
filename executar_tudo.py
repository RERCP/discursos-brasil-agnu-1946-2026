# -*- coding: utf-8 -*-
"""
Executa, na ordem correta, todos os programas que reproduzem as tabelas e
figuras do artigo "Política de Estado com Sotaque de Governo: Como Muda o
Discurso do Brasil na Assembleia Geral das Nações Unidas (1946-2026)".

Uso, a partir da raiz do pacote:

    python executar_tudo.py

Cada programa grava suas tabelas em analise/, as figuras em figuras/ e
figuras_artigo/ e a saída de texto em analise/_logs/. A execução para no
primeiro erro. O tempo total fica em torno de 30 a 60 minutos, conforme a
máquina.
"""
import os
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.abspath(__file__))
ANALISE = os.path.join(RAIZ, 'analise')
LOGS = os.path.join(ANALISE, '_logs')

# (programa, nome do registro, o que produz)
ETAPAS = [
    ('analise_principal.py', 'analise_principal.log',
     'medida de afastamento com rarefação, primeiros discursos, hierarquia de temas, modelo de tópicos de referência'),
    ('robustez_afastamento.py', 'robustez_afastamento.log',
     '48 especificações da medida e palavras que mais pesam em cada afastamento'),
    ('passado_futuro.py', 'passado_futuro.log',
     'distância de cada discurso ao passado e ao futuro'),
    ('efeito_governos.py', 'efeito_governos.log',
     'pares de discursos, efeito dos governos (permutação) e transições entre governos'),
    ('permanencia_rupturas.py', 'permanencia_rupturas.log',
     'teste de permanência do vocabulário de 1985 e de 2019'),
    ('topicos_trinta_estimacoes.py', 'topicos_trinta_estimacoes.log',
     'modelos com dois e três tópicos em trinta estimações'),
    ('figura_topicos.py', 'figura_topicos.log',
     'figura dos tópicos por discurso'),
    ('selecao_numero_topicos.py', 'selecao_numero_topicos.log',
     'escolha do número de tópicos, com perplexidade em discursos deixados de fora'),
    ('robustez_topicos.py', 'robustez_topicos.log',
     'estabilidade dos tópicos e sensibilidade ao vocabulário'),
    ('diagnostico_traducao.py', 'diagnostico_traducao.log',
     'diagnóstico de estilo para localizar os textos traduzidos'),
    ('presidentes_chanceleres.py', 'presidentes_chanceleres.log',
     'discursos lidos por presidentes e por chanceleres'),
    ('discursos_extremos.py', 'discursos_extremos.log',
     'indicadores de artefato e textos dos discursos extremos para leitura'),
    ('figuras_artigo.py', 'figuras_artigo.log',
     'as cinco figuras do artigo e os dados de cada uma'),
]


def main():
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(os.path.join(RAIZ, 'figuras'), exist_ok=True)
    os.makedirs(os.path.join(RAIZ, 'figuras_artigo', 'dados_figuras'), exist_ok=True)
    ambiente = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
    inicio_total = time.time()
    for n, (programa, registro, descricao) in enumerate(ETAPAS, 1):
        print(f'[{n:2d}/{len(ETAPAS)}] {programa}: {descricao}', flush=True)
        inicio = time.time()
        with open(os.path.join(LOGS, registro), 'w', encoding='utf-8') as saida:
            r = subprocess.run([sys.executable, programa], cwd=ANALISE, env=ambiente,
                               stdout=saida, stderr=subprocess.STDOUT)
        print(f'        {time.time() - inicio:6.0f} s', flush=True)
        if r.returncode != 0:
            print(f'Erro em {programa}. Ver analise/_logs/{registro}.')
            sys.exit(r.returncode)
    print(f'Concluído em {(time.time() - inicio_total) / 60:.1f} minutos.')


if __name__ == '__main__':
    main()
