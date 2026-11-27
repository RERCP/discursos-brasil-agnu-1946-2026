# -*- coding: utf-8 -*-
"""
Funções de preparação do corpus usadas por analise_principal.py.

Reúne a limpeza do texto (retirada de saudações, notas da edição e nomes de
pessoas), a atribuição de cada ano a um período, as camadas da lista de
exclusão e o dicionário temático (DICIONARIOS_V3, com onze categorias e 140
termos). O arquivo não é executado sozinho: analise_principal.py o executa no
próprio espaço de nomes.
"""
import re

# ---------------------------------------------------------------------------
# Limpeza do texto
# ---------------------------------------------------------------------------
def limpar_html(texto):
    mapa = [('&quot;','"'),('&amp;','&'),('&iacute;','í'),('&ordf;','ª'),
            ('&aacute;','á'),('&eacute;','é'),('&ccedil;','ç'),
            ('&atilde;','ã'),('&otilde;','õ'),('&#8220;','"'),
            ('&#8221;','"'),('&#8216;',"'"),('&#8217;',"'")]
    for ent, ch in mapa:
        texto = texto.replace(ent, ch)
    return texto

def remover_notas_biograficas(texto):
    texto = re.sub(
        r'\n\d{1,3}\s+[A-ZÁÉÍÓÚÀÃÕÇ][^\n]{0,80}'
        r'(?:nascido|nascida|Bacharel|Doutor|Doutora|'
        r'Adido|Cônsul|Embaixador\s+Extraordinário)'
        r'.*?(?=\n\d{1,3}\s|\n[A-ZÁÉÍÓÚ]|\Z)',
        '\n', texto, flags=re.DOTALL
    )
    texto = re.sub(
        r'(?:Bacharel|Doutor[a]?)\s+em\s+'
        r'(?:Direito|Ciências|Letras|Medicina|Filosofia|Engenharia)'
        r'[^.]{0,300}\.', ' ', texto
    )
    texto = re.sub(
        r'(?:Adido|Cônsul|Terceiro\s+(?:Secretário|Oficial)|'
        r'Segundo\s+Secretário|Primeiro\s+Secretário|'
        r'Ministro\s+de\s+Primeira\s+Classe|Ministro\s+Plenipotenciário)'
        r'[^.]{0,200}\.', ' ', texto
    )
    texto = re.sub(
        r'(?:Jurídicas\s+e\s+Sociais|Ciências\s+e\s+Letras)'
        r'\s+pela\s+Faculdade[^.]{0,150}\.', ' ', texto
    )
    texto = re.sub(
        r'(?<=\n)Faculdade\s+(?:de|do|da)\s+[A-Z][^.]{0,100}\.', ' ', texto
    )
    texto = re.sub(r'Classe,?\s+por\s+merecimento[^.]{0,100}\.', ' ', texto)
    texto = re.sub(r'por\s+concurso,?\s+em\s+\d', ' ', texto)
    texto = re.sub(r'\bem\s+\d{1,2}/\d{1,2}/\d{2,4}\b', ' ', texto)
    texto = re.sub(r'†[^.]{0,80}\d{4}\s*\.?', ' ', texto)
    texto = re.sub(r'(?:^|\n)\d{1,3}\s*\n', '\n', texto, flags=re.MULTILINE)
    return texto

_NOMES_REGEX = re.compile('|'.join([
    r'Fernando\s+Henrique\s+Cardoso', r'Fernando\s+Henrique\b', r'\bHenrique\s+Cardoso\b',
    r'Luiz\s+Inácio\s+Lula\s+da\s+Silva', r'Luiz\s+Inácio\s+Lula', r'\bLula\s+da\s+Silva\b',
    r'Kofi\s+Annan', r'\bAnnan\b', r'Ban\s+Ki[- ]?[Mm]oon', r'\bKimoon\b',
    r'Boutros\s+Boutros[- ]?Ghali', r'Javier\s+Pérez\s+de\s+Cuéllar', r'Kurt\s+Waldheim',
    r'António\s+Guterres', r'Antonio\s+Guterres', r'\bGuterres\b',
    r'João\s+Figueiredo', r'\bFigueiredo\b', r'José\s+Sarney\b', r'\bSarney\b',
    r'Fernando\s+Collor', r'\bCollor\b', r'Itamar\s+Franco\b', r'Ernesto\s+Geisel', r'\bGeisel\b',
    r'Luiz\s+Felipe\s+Lampreia', r'\bLampreia\b', r'Celso\s+Amorim\b', r'\bAmorim\b(?!\s+Neto)',
    r'Celso\s+Lafer\b', r'\bLafer\b', r'Ramiro\s+Saraiva\s+Guerreiro',
    r'Antonio\s+Francisco\s+Azeredo\s+da\s+Silveira', r'Azeredo\s+da\s+Silveira',
    r'Affonso\s+Arinos', r'Vasco\s+Leitão\s+da\s+Cunha',
    r'Nelson\s+Mandela', r'Donald\s+Trump\b', r'Didier\s+Opertti', r'Razali\s+Ismail', r'\bRazali\b',
]), re.IGNORECASE)

def remover_nomes_pessoais(texto):
    return _NOMES_REGEX.sub(' ', texto)

def remover_chapeu(texto):
    """
    Remove chapeu jornalistico antes do inicio protocolar (web 2012-2025).

    A busca fica restrita aos primeiros 600 caracteres do texto, onde estao as
    saudacoes protocolares. Uma mencao incidental a "Senhor Secretario-Geral"
    no meio do discurso nao e confundida com a abertura. O padrao reconhece
    tambem a saudacao nominal ("Senhor Fulano de Tal, Presidente da..."). Se
    nao ha saudacao na janela, o texto e mantido integralmente.
    """
    janela = texto[:600]
    for pat in [
        r'Senhor[a]?\s+(?:[A-ZÁÉÍÓÚ][\wÁÉÍÓÚÀÃÕÇáéíóúàãõç]*'
        r'(?:\s+[A-ZÁÉÍÓÚ][\wÁÉÍÓÚÀÃÕÇáéíóúàãõç]*){0,3},?\s+)?'
        r'(?:Presidente\s+da\s+Assembl|Presidente\s+da\s+Septuag|'
        r'Presidente\s+da\s+Sexag|Secretário[- ]Geral)',
        r'Senhora\s+Presidenta\s+da\s+Assembl',
        r'Caros?\s+(?:chefes\s+de\s+Estado|líderes)',
        r'Excelentíssimo',
    ]:
        m = re.search(pat, janela)
        if m and m.start() > 120:
            return texto[m.start():]
    return texto

def limpar(texto):
    texto = limpar_html(texto)
    texto = remover_notas_biograficas(texto)
    texto = remover_nomes_pessoais(texto)
    texto = remover_chapeu(texto)
    return re.sub(r'\s+', ' ', texto).strip()


# ---------------------------------------------------------------------------
# Periodos
# ---------------------------------------------------------------------------
def periodo(ano):
    if ano <= 1963: return 'República Populista (1946–1963)'
    if ano <= 1984: return 'Ditadura Militar (1964–1984)'
    if ano <= 1994: return 'Redemocratização (1985–1994)'
    if ano <= 2002: return 'FHC (1995–2002)'
    if ano <= 2010: return 'Lula 1+2 (2003–2010)'
    if ano <= 2015: return 'Dilma (2011–2015)'
    if ano <= 2018: return 'Temer (2016–2018)'
    if ano <= 2022: return 'Bolsonaro (2019–2022)'
    return 'Lula 3 (2023–)'

ORDEM_P = ['República Populista (1946–1963)','Ditadura Militar (1964–1984)',
           'Redemocratização (1985–1994)','FHC (1995–2002)','Lula 1+2 (2003–2010)',
           'Dilma (2011–2015)','Temer (2016–2018)','Bolsonaro (2019–2022)','Lula 3 (2023–)']

RUPTURA = {'Lula 1+2 (2003–2010)', 'Bolsonaro (2019–2022)'}


# ---------------------------------------------------------------------------
# Camadas da lista de exclusao
# ---------------------------------------------------------------------------
_C1 = set("""
a à ao aos aquela aquelas aquele aqueles aquilo as até com como da das de do dos
e é em entre era eram essa essas esse esses esta estas este estes eu foi foram há
isso isto já lhe lhes mais mas me mesmo meu minha muito na nas não nem no nos
nossa nossas nosso nossos nós num numa o os ou para pela pelas pelo pelos por que
quando se seu seus sob sobre sua suas também te tem têm ter toda todas todo todos
um uma uns bem desta deste disto desse dessa nesse nessa neste nesta nisto aqui
ali onde então depois antes ainda agora outro outra outros outras qual quais cada
vez ele ela eles elas dele dela deles delas nele nela neles nelas cujo cuja cujos
cujas quem tudo nada tanto quanto assim apenas mesmo porém contudo entretanto
todavia portanto logo pois porque embora desde durante mediante através conforme
segundo além apesar enquanto ser estar ter haver poder dever querer saber fazer
dois três quatro cinco primeiro segunda terceiro primeira quarta quinta será
seria sendo tendo fazendo podendo devendo estando tal tais tanta tantos tantas
nenhum nenhuma algum alguma
""".split())

_C2 = set("""
senhor senhora senhoras senhores excelência excelências vossa vosso ilustre
eminente delegação delegações representante representantes membros sessão sessões
assembleia debate pronunciamento discurso intervenção declaração york nova janeiro
sede reunião conferência obrigado agradeço agradecer saúdo congratulo felicito
cumprimento cumprimentar secretáriogeral secretario secretária presidência carta
""".split())

_C3 = set("""
brasil brasileiro brasileira brasileiros brasileiras nações unidas onu
organização republica república presidente presidenta ministro ministra chanceler
embaixador senador delegado geral nacional federal mundo país países global
mundial internacional internacionais
""".split())

_C4 = set("""
novo nova novos novas grande grandes importante importantes principal principais
especial necessário necessária possível impossível hoje amanhã atual atualmente
presente futuro passado problema problemas questão questões situação situações
área áreas campo campos setor plano planos forma formas meio modo modos maneira
processo processos resultado resultados objetivo objetivos medida medidas ação
ações esforço esforços trabalho aspecto ponto pontos base bases parte partes
nível grau tipo tipos caso casos fato momento papel papéis função funções cargo
caminho rumo direção longo curto alto baixo real verdadeiro concreto prático
difícil fácil humano humana humanos humanas poder poderes força forças capacidade
capacidades interesse interesses necessidade necessidades prioridade acordo
acordos apoio posição posições visão visões espírito consciência vontade
compromisso esperança confiança solidariedade respeito responsabilidade
comunidade sociedade povo povos humanidade história tradição experiência lição
governo governos estado estados sistema sistemas participação recurso recursos
realidade condições relações política políticas econômico econômica social
sociais econômicas econômicos progresso potências ordem região latina sentido
tarefa mesma homem tempo vezes preciso muitos trabalhos dificuldades dentro
diante busca verdade construção setembro últimos contribuição francisco quadro
somos temos estamos propósitos africana africano sempre contra menos podem devem
qualquer própria alguns algumas melhor pior maior menor devemos podemos
sobretudo nunca jamais apenas estão sejam agenda criação entendimento coletiva
soluções desafios externa compromissos decisões meios valores universal comum
""".split())

STOP = _C1 | _C2 | _C3 | _C4


# ---------------------------------------------------------------------------
# Dicionario tematico
# ---------------------------------------------------------------------------
DICIONARIOS_V3 = {
    'Autonomia e Soberania': [
        'soberania', 'soberano', 'soberanos', 'soberana',
        'autodeterminação', 'auto-determinação',
        'não-intervenção', 'não intervenção', 'não ingerência',
        'ingerência', 'integridade territorial',
        'assuntos internos', 'independência nacional',
        'livre determinação dos povos',
    ],
    'Multilateralismo Ativo': [
        'multilateral', 'multilateralismo',
        'carta das nações unidas', 'direito internacional',
        'sistema internacional', 'governança global',
        'normas internacionais', 'foro multilateral',
        'solução pacífica', 'resolução pacífica',
        'segurança coletiva', 'manutenção da paz', 'operações de paz',
    ],
    'Direitos Humanos e Democracia': [
        'direitos humanos', 'liberdades fundamentais',
        'direitos fundamentais', 'democracia', 'democrático', 'democrática',
        'estado de direito', 'dignidade humana',
        'proteção dos direitos', 'violação dos direitos',
        'responsabilidade de proteger', 'igualdade de direitos',
        'regimes democráticos',
    ],
    'Desenvolvimento e Assimetria N-S': [
        'países em desenvolvimento', 'países desenvolvidos',
        'norte-sul', 'norte sul', 'dívida externa',
        'financiamento do desenvolvimento', 'ajuda ao desenvolvimento',
        'cooperação sul-sul', 'objetivos do milênio', 'agenda 2030',
        'metas do milênio', 'fome', 'pobreza extrema',
        'insegurança alimentar', 'desigualdade', 'odm', 'ods',
    ],
    'Contestação à Ordem Unipolar': [
        'unilateralismo', 'unilateral', 'ao arrepio do direito',
        'uso da força', 'hegemonia', 'hegemônico', 'imperialismo',
        'corrida armamentista', 'guerra fria', 'blocos de poder',
        'bipolaridade', 'equilíbrio do terror',
    ],
    'Desarmamento e Não-Proliferação': [
        'desarmamento', 'desarmamento nuclear', 'armas nucleares',
        'não proliferação', 'não-proliferação',
        'tratado de não proliferação',
        'armas de destruição em massa', 'armas de destruição',
        'zona livre de armas nucleares', 'tlatelolco',
        'testes nucleares', 'armas químicas',
        'comitê de desarmamento', 'proliferação nuclear',
    ],
    'Meio Ambiente e Diplomacia Climática': [
        'desenvolvimento sustentável', 'mudança climática',
        'mudanças climáticas', 'aquecimento global',
        'emissões de gases', 'gases de efeito estufa',
        'desmatamento', 'amazônia', 'biodiversidade',
        'protocolo de kyoto', 'acordo de paris',
        'conferência do clima', 'biocombustíveis',
        'floresta tropical', 'cop',
    ],
    'Reforma da Arquitetura Internacional': [
        'reforma do conselho', 'reforma do conselho de segurança',
        'ampliação do conselho', 'membro permanente', 'assento permanente',
        'representatividade do conselho', 'democratização da onu',
        'democratização das relações internacionais',
        'reforma das nações unidas', 'composição do conselho',
    ],
    'Integração Regional e Liderança Sul-Americana': [
        'integração regional', 'integração da américa', 'mercosul',
        'unasul', 'celac', 'américa do sul', 'liderança regional',
        'integração sul-americana', 'cúpula sul-americana',
    ],
    'Comércio e Inserção Econômica': [
        'comércio internacional', 'livre comércio', 'barreiras comerciais',
        'protecionismo', 'rodada de doha',
        'organização mundial do comércio', 'omc',
        'acesso a mercados', 'subsídios agrícolas',
        'negociações comerciais', 'abertura comercial',
    ],
    'Projeção de Conquistas Domésticas': [
        'crescimento econômico', 'redução da pobreza',
        'geração de empregos', 'criação de empregos',
        'produto interno bruto', 'pib', 'superávit',
        'bolsa família', 'programas sociais', 'distribuição de renda',
        'reforma econômica', 'inclusão social',
    ],
}

DICIONARIO_V1_PAZ_SEGURANCA = ['paz', 'guerra', 'conflito', 'terrorismo', 'desarmamento', 'nuclear']
DICIONARIOS_V1 = {
    'Soberania / Autonomia':        ['soberania','autodeterminação','ingerência','não-intervenção','autonomia'],
    'Multilateralismo':             ['multilateral','conselho segurança','organização nações','carta nações'],
    'Desenvolvimento / Desigualdade': ['desenvolvimento','pobreza','fome','desigualdade','dívida'],
    'Meio Ambiente / Clima':        ['amazônia','desmatamento','clima','emissões','ambiental','sustentável'],
    'Reforma da ONU':               ['reforma','representatividade','democratização','membro permanente'],
    'Paz e Segurança':              DICIONARIO_V1_PAZ_SEGURANCA,
    'Contexto Doméstico':           ['economia','emprego','inflação','crescimento','pib','social'],
}
