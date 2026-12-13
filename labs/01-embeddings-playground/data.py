"""Dados pequenos e controlados para os experimentos do lab 01."""

# Frases agrupadas por tema — usadas no heatmap e na projeção 2D.
SENTENCES_BY_TOPIC: dict[str, list[str]] = {
    "Proteção de dados": [
        "O titular pode revogar o consentimento a qualquer momento.",
        "A empresa deve informar a finalidade do tratamento dos dados pessoais.",
        "Dados sensíveis incluem origem racial, saúde e convicção religiosa.",
        "O controlador precisa indicar um encarregado pelo tratamento de dados.",
        "Vazamentos de dados devem ser comunicados à autoridade nacional.",
        "O cidadão tem direito de saber quais dados uma empresa guarda sobre ele.",
    ],
    "Futebol": [
        "O atacante marcou de cabeça nos acréscimos do segundo tempo.",
        "O árbitro anulou o gol por impedimento após consultar o VAR.",
        "O time venceu o campeonato com duas rodadas de antecedência.",
        "O goleiro defendeu o pênalti e garantiu a classificação.",
        "A torcida lotou o estádio para a final da Copa.",
        "O técnico mudou o esquema tático no intervalo da partida.",
    ],
    "Culinária": [
        "Bata os ovos com o açúcar até formar um creme claro.",
        "Deixe a massa do pão descansar por uma hora antes de assar.",
        "O feijão fica mais macio se ficar de molho na noite anterior.",
        "Refogue a cebola e o alho no azeite antes de colocar o arroz.",
        "Asse o bolo de cenoura em forno preaquecido a 180 graus.",
        "Tempere o peixe com limão, sal e ervas frescas.",
    ],
    "Programação": [
        "O garbage collector da JVM libera objetos sem referência.",
        "Use async e await para não bloquear o event loop do Node.js.",
        "A consulta SQL ficou lenta porque faltava um índice na tabela.",
        "Testes unitários devem ser rápidos e independentes entre si.",
        "O deploy falhou porque a variável de ambiente não estava definida.",
        "Um container Docker empacota a aplicação com suas dependências.",
    ],
}

# Pares (pergunta, passagem relevante) para medir recuperação.
# As perguntas evitam repetir as palavras da passagem: é aí que a busca semântica brilha.
QUERY_PASSAGE_PAIRS: list[tuple[str, str]] = [
    ("Posso desistir da autorização que dei para usarem minhas informações?",
     "O titular pode revogar o consentimento a qualquer momento, mediante manifestação expressa."),
    ("Quem fiscaliza o cumprimento das regras de privacidade no Brasil?",
     "A Autoridade Nacional de Proteção de Dados é o órgão responsável por zelar, implementar e "
     "fiscalizar o cumprimento da lei em todo o território nacional."),
    ("Informações sobre religião e saúde têm proteção especial?",
     "Dado pessoal sensível é aquele sobre origem racial ou étnica, convicção religiosa, opinião "
     "política, dado referente à saúde ou à vida sexual, dado genético ou biométrico."),
    ("O que a empresa precisa fazer se sofrer um ataque hacker que expõe clientes?",
     "O controlador deverá comunicar à autoridade nacional e ao titular a ocorrência de incidente "
     "de segurança que possa acarretar risco ou dano relevante aos titulares."),
    ("Por quanto tempo o provedor guarda os registros de acesso aos sites?",
     "O provedor de aplicações de internet deverá manter os respectivos registros de acesso a "
     "aplicações de internet, sob sigilo, em ambiente controlado e de segurança, pelo prazo de 6 meses."),
    ("A operadora pode deixar meu streaming mais lento que outros serviços?",
     "O responsável pela transmissão, comutação ou roteamento tem o dever de tratar de forma "
     "isonômica quaisquer pacotes de dados, sem distinção por conteúdo, origem e destino, "
     "serviço, terminal ou aplicação."),
    ("Como consigo documentos públicos de um ministério?",
     "Qualquer interessado poderá apresentar pedido de acesso a informações aos órgãos e entidades, "
     "por qualquer meio legítimo, devendo o pedido conter a identificação do requerente e a "
     "especificação da informação requerida."),
    ("Quanto tempo o governo tem para responder meu pedido de informação?",
     "Não sendo possível conceder o acesso imediato, o órgão ou entidade deverá, em prazo não "
     "superior a 20 dias, comunicar a data, local e modo para se realizar a consulta."),
    ("Criança pode ter os dados usados sem os pais saberem?",
     "O tratamento de dados pessoais de crianças deverá ser realizado com o consentimento "
     "específico e em destaque dado por pelo menos um dos pais ou pelo responsável legal."),
    ("A empresa precisa ter alguém responsável por privacidade?",
     "O controlador deverá indicar encarregado pelo tratamento de dados pessoais, cuja identidade "
     "e informações de contato deverão ser divulgadas publicamente."),
    ("Posso levar meus dados de um banco para outro?",
     "O titular tem direito à portabilidade dos dados a outro fornecedor de serviço ou produto, "
     "mediante requisição expressa."),
    ("Um site pode ser obrigado a remover conteúdo ofensivo?",
     "O provedor de aplicações de internet somente poderá ser responsabilizado civilmente por danos "
     "decorrentes de conteúdo gerado por terceiros se, após ordem judicial específica, não tomar "
     "as providências para tornar indisponível o conteúdo apontado como infringente."),
]

# Passagens extras que não respondem nenhuma pergunta: "distratores".
DISTRACTORS: list[str] = [
    "O atacante marcou de cabeça nos acréscimos do segundo tempo.",
    "Asse o bolo de cenoura em forno preaquecido a 180 graus.",
    "A consulta SQL ficou lenta porque faltava um índice na tabela.",
    "Esta Lei entra em vigor na data de sua publicação.",
    "Os prazos previstos nesta Lei serão contados em dias corridos.",
    "O provedor de conexão à internet deverá manter os registros de conexão pelo prazo de 1 ano.",
]
