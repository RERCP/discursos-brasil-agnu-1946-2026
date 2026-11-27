# -*- coding: utf-8 -*-
"""
Lista de exclusão de palavras, organizada por classe gramatical.

Monta as camadas da lista: palavras gramaticais com os paradigmas completos
das classes fechadas, fórmulas protocolares do gênero diplomático,
identificadores presentes em quase todos os discursos e, como camada de
sensibilidade, substantivos de sentido genérico.
"""

import re

# ---------------------------------------------------------------------------
# Paradigmas verbais completos (classe fechada)
# ---------------------------------------------------------------------------
_SER = """sou és é somos sois são era eras éramos eram fui foi fomos foram
serei será seremos serão seria seriam seja sejam fosse fossem for forem
sendo sido"""

_ESTAR = """estou está estamos estão estava estavam estive esteve estiveram
estarei estará estarão estaria estariam esteja estejam estivesse estivessem
estiver estiverem estando"""

_TER = """tenho tem temos têm tinha tinham tive teve tiveram terei terá terão
teria teriam tenha tenham tivesse tivessem tiver tiverem tendo tido"""

_HAVER = """hei há havemos hão havia haviam houve houveram haverá haverão
haveria haveriam haja hajam houvesse houvessem houver houverem havendo havido"""

_PODER = """posso pode podemos podem podia podiam pude pôde puderam poderei
poderá poderão poderia poderiam possa possam pudesse pudessem puder puderem
podendo"""

_DEVER = """devo deve devemos devem devia deviam deverá deverão deveria
deveriam deva devam devendo"""

_IR = """vou vai vamos vão ia iam irei irá irão iria iriam indo"""

_FAZER = """faço faz fazemos fazem fazia faziam fiz fez fizeram farei fará
farão faria fariam faça façam fizesse fizessem fizer fizerem fazendo feito"""

_CONECTIVOS_FALTANTES = """tão entanto porquanto conquanto outrossim doravante
consoante amiúde deveras acaso porventura"""

# As listas sao unidas com espaco entre elas. Sem o separador, a ultima forma
# de cada paradigma se fundia com a primeira do seguinte e ambas se perdiam.
VERBOS_AUXILIARES = set(' '.join([_SER, _ESTAR, _TER, _HAVER, _PODER, _DEVER,
                                  _IR, _FAZER, _CONECTIVOS_FALTANTES]).split())

# ---------------------------------------------------------------------------
# Classes fechadas: paradigmas completos
# ---------------------------------------------------------------------------
# A camada 1 original trazia as formas mais comuns de cada classe fechada, mas
# nao os paradigmas inteiros (faltavam, por exemplo, "sem", "desses", "meus",
# "muitos", "ninguem"). Como o criterio da camada e a classe da palavra, e nao
# a sua frequencia, os paradigmas sao declarados aqui por extenso: preposicoes,
# contracoes, artigos, pronomes (pessoais, possessivos, demonstrativos,
# indefinidos, relativos), conjuncoes e adverbios de base nao derivados.
# Formas com menos de tres letras sao descartadas na tokenizacao e nao
# precisam constar.
_CLASSE_FECHADA = """
ante após até com contra desde entre para per perante por sem sob sobre trás através além aquém dentro fora diante
dos das nos nas pelo pela pelos pelas aos dum duma num numa nuns numas deste desta destes destas desse dessa desses dessas
daquele daquela daqueles daquelas disto disso daquilo neste nesta nestes nestas nesse nessa nesses nessas naquele naquela
naqueles naquelas nisto nisso naquilo àquele àquela àqueles àquelas àquilo dele dela deles delas nele nela neles nelas
comigo contigo consigo conosco convosco doutro doutra noutro noutra dali daqui daí donde aonde
uma uns umas
ele ela nós vós eles elas lhe nos vos lhes los las mim
meu minha meus minhas teu tua teus tuas seu sua seus suas nosso nossa nossos nossas vosso vossa vossos vossas
este esta estes estas esse essa esses essas aquele aquela aqueles aquelas isto isso aquilo mesmo mesma mesmos mesmas
próprio própria próprios próprias tal tais
algum alguma alguns algumas nenhum nenhuma nenhuns nenhumas todo toda todos todas tudo outro outra outros outras
muito muita muitos muitas pouco pouca poucos poucas certo certa certos certas vário vária vários várias tanto tanta tantos tantas
quanto quanta quantos quantas qualquer quaisquer cada alguém ninguém outrem algo nada demais ambos ambas
que quem qual quais cujo cuja cujos cujas onde quando como
nem mas porém contudo todavia entretanto pois portanto porque embora conquanto enquanto conforme
não sim também somente apenas ainda mais menos tão quão quase aqui ali agora então depois antes sempre nunca jamais talvez assim bem
hoje ontem amanhã
"""
CLASSE_FECHADA = set(_CLASSE_FECHADA.split())

# ---------------------------------------------------------------------------
# Reorganizacao a partir das camadas originais
# ---------------------------------------------------------------------------
# Itens que estavam na camada 4 mas sao gramaticais e migram para a camada 1
_MIGRAM_PARA_C1 = {
    'podem', 'devem', 'estão', 'sejam', 'somos', 'temos', 'estamos',
    'podemos', 'devemos', 'sempre', 'nunca', 'jamais', 'sobretudo',
    'menos', 'contra', 'qualquer', 'própria', 'alguns', 'algumas',
    'melhor', 'pior', 'maior', 'menor', 'mesma',
}

# Palavras preservadas por serem substantivos de conteudo, nunca removidas
PRESERVAR = {'estado', 'estados', 'vida', 'ano', 'anos', 'paz', 'segurança',
             'desenvolvimento', 'direitos', 'conselho', 'povo', 'povos'}


def construir(C1, C2, C3, C4):
    """Devolve (C1_gramatical, C2_protocolar, C3_ubiquo, C4_vago)."""
    c1 = (set(C1) | VERBOS_AUXILIARES | CLASSE_FECHADA | (set(C4) & _MIGRAM_PARA_C1)) - PRESERVAR
    c2 = set(C2) - PRESERVAR
    c3 = set(C3) - PRESERVAR
    c4 = (set(C4) - _MIGRAM_PARA_C1 - VERBOS_AUXILIARES) - PRESERVAR
    return c1, c2, c3, c4


def tokenizar(texto, stop):
    """Tokenizacao: hifen vira espaco, faixa acentuada completa,
    sem limiar arbitrario de comprimento (apenas descarte de tokens com menos
    de 3 caracteres, ruido de digitalizacao)."""
    t = texto.lower().replace('-', ' ')
    t = re.sub(r'[^a-zà-ÿ\s]', ' ', t)
    return ' '.join(w for w in t.split() if w not in stop and len(w) >= 3)
