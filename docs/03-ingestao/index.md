# 3. Ingestão e parsing: do arquivo ao texto útil

!!! abstract "Objetivos do módulo"
    - Entender por que a ingestão define o teto de qualidade de todo o RAG.
    - Conhecer as dificuldades de cada formato (PDF, HTML, Office, tabelas, imagens) e as ferramentas para cada um.
    - Saber limpar, deduplicar e enriquecer documentos com metadados úteis.
    - Desenhar uma ingestão **incremental e idempotente**, que aguenta documentos novos, alterados e apagados.

---

## 3.1 A etapa mais subestimada

Nenhuma técnica de recuperação recupera um texto que a ingestão estragou. Se o parser trocou a ordem das colunas, colou o rodapé no meio de um artigo ou perdeu a tabela, o embedding vai representar lixo com toda a fidelidade. Em times que operam RAG em produção, é comum ouvir que a maior parte do ganho veio de **melhorar a ingestão**, não de trocar o modelo.

```mermaid
flowchart LR
    A["Fontes<br/>PDF, HTML, DOCX,<br/>planilhas, wikis, tickets"] --> B["Extração<br/>(parsing)"]
    B --> C["Limpeza e<br/>normalização"]
    C --> D["Enriquecimento<br/>metadados, ids, ACL"]
    D --> E["Chunking<br/>(módulo 4)"]
    E --> F["Embeddings +<br/>banco vetorial (mód. 5)"]
    style B fill:#fff3e0,stroke:#f47230
    style C fill:#fff3e0,stroke:#f47230
    style D fill:#fff3e0,stroke:#f47230
```

Os três passos destacados são o assunto deste módulo. Para um dev Java, pense num pipeline de ETL: *extract* (parsing), *transform* (limpeza e enriquecimento), *load* (chunking e indexação). Os problemas também são os de ETL: formatos inconsistentes, dados sujos, cargas incrementais e reprocessamento.

## 3.2 Por que PDF é difícil

PDF é um formato de **impressão**, não de conteúdo. Por dentro, uma página é uma lista de instruções do tipo "desenhe o glifo *A* na posição (72, 540)". Não há parágrafos, títulos, colunas nem tabelas, só caracteres posicionados. O extrator precisa **reconstruir** a estrutura a partir da geometria, e erra de jeitos previsíveis:

| Problema | O que acontece | Efeito no RAG |
|---|---|---|
| Quebra de linha por largura | "tratamento de dados\npessoais" | frases partidas; o splitter corta no `\n` errado |
| Texto justificado | "o  titular  tem  direito" | espaços extras (inofensivo para embeddings, ruim para BM25 com n-gramas) |
| Cabeçalho e rodapé | "Página 7 de 28", nome do órgão, em toda página | ruído repetido que aproxima chunks sem relação |
| Duas colunas | lê a linha 1 da coluna A, depois a linha 1 da coluna B | texto embaralhado |
| Hifenização | "trata-\nmento" | palavra quebrada vira duas palavras estranhas |
| Tabelas | células viram linhas soltas, sem cabeçalho | números sem contexto: "15 | 30 | 2%" |
| PDF escaneado | só imagens, nenhum texto | extração vazia; precisa de OCR |
| Texto riscado, notas | o PDF não diz que o texto foi revogado | conteúdo **errado** entra no índice |

A última linha merece destaque no nosso corpus: o texto da LGPD na Câmara traz trechos revogados (riscados no HTML) e notas como "(Inciso com redação dada pela Lei nº 13.853, de 8/7/2019)". No HTML, o riscado é a tag `<strike>` e dá para removê-lo; no PDF, essa informação some.

## 3.3 Ferramentas de extração

Não existe "o melhor parser": cada um troca velocidade, fidelidade de layout e custo de um jeito.

| Ferramenta | Tipo | Bom para | Observações |
|---|---|---|---|
| [pypdf](https://pypdf.readthedocs.io/) | biblioteca, texto puro | PDFs digitais simples | rápido, sem dependências; nenhuma noção de layout (usado no lab 03) |
| [pdfplumber](https://github.com/jsvine/pdfplumber) | biblioteca, com geometria | tabelas simples, recortes por coordenada | expõe caracteres, linhas e retângulos |
| [PyMuPDF](https://pymupdf.readthedocs.io/) / `pymupdf4llm` | biblioteca, saída Markdown | PDF → Markdown rápido, com títulos e tabelas | licença AGPL (atenção em produto comercial) |
| [Docling](https://github.com/docling-project/docling) (IBM) | pipeline com modelos de layout | PDFs complexos, tabelas, ordem de leitura, OCR | open source (MIT); mais lento, roda em CPU |
| [Unstructured](https://github.com/Unstructured-IO/unstructured) | pipeline multiformato | PDF, DOCX, PPTX, HTML, e-mail…, com "elementos" tipados | versão open source e API paga |
| [MarkItDown](https://github.com/microsoft/markitdown) (Microsoft) | conversor para Markdown | Office, PDF, HTML, de forma rápida | pensado para alimentar LLMs; layout simples |
| [Trafilatura](https://trafilatura.readthedocs.io/) | extrator de HTML | páginas web: tira menu, rodapé e anúncios | ótimo para crawling |
| Tesseract / EasyOCR | OCR | documentos escaneados | qualidade depende muito da digitalização |
| Azure Document Intelligence, AWS Textract, Google Document AI | serviços gerenciados | formulários, tabelas, OCR em escala | pagos por página; bons em documentos ruins |
| LLM multimodal (Claude, Gemini, modelos abertos de visão) | "leia esta página" | layouts caóticos, gráficos, manuscritos | caro por página; pode alucinar; verifique |

Uma regra prática:

```mermaid
flowchart TD
    A{"Você controla<br/>a fonte?"} -->|"sim"| B["Use o formato estruturado<br/>(HTML, Markdown, API, banco)<br/>e não o PDF"]
    A -->|"não"| C{"O PDF tem<br/>camada de texto?"}
    C -->|"não (escaneado)"| D["OCR (Tesseract, Docling)<br/>ou serviço gerenciado"]
    C -->|"sim"| E{"Layout complexo?<br/>colunas, tabelas"}
    E -->|"não"| F["pypdf / pymupdf4llm<br/>+ limpeza"]
    E -->|"sim"| G["Docling / Unstructured<br/>ou LLM multimodal"]
```

O primeiro nó é o mais importante e o mais ignorado: **se existe uma versão estruturada da mesma informação, use-a.** No nosso corpus, a mesma lei existe como HTML (com `<strike>` marcando o que foi revogado) e como PDF. Foi por isso que o `download_corpus.py` partiu do HTML.

## 3.4 Limpeza e normalização

Limpeza é específica do domínio, mas os passos se repetem:

1. **Normalizar o texto**: Unicode (NFC), espaços, quebras de linha, hifenização no fim de linha, aspas tipográficas.
2. **Remover boilerplate**: cabeçalhos e rodapés repetidos, menus, avisos de cookies, assinaturas de e-mail. Uma heurística simples: linhas que aparecem em mais de X% das páginas.
3. **Remover o que é conteúdo errado**: no nosso caso, texto revogado e notas editoriais. Em outros domínios: versões antigas de políticas, rascunhos, respostas automáticas.
4. **Deduplicar**: duplicatas exatas (hash do texto normalizado) e quase duplicatas (MinHash/SimHash, ou similaridade de embedding acima de ~0,95). Duplicatas ocupam o top-k com a mesma informação e empurram para fora o chunk que traria algo novo.
5. **Preservar a estrutura**: títulos, listas e tabelas em Markdown ajudam o chunking (módulo 4) e o LLM. Prefira converter para Markdown a converter para texto puro.

!!! warning "Limpeza também remove informação"
    Cada regex de limpeza é uma hipótese sobre os dados. No lab 03, a regex que remove "(Redação dada pela Lei…)" acertou; uma versão mais gulosa removeria parênteses legítimos do texto legal. Teste a limpeza com exemplos reais e revise uma amostra do resultado a olho.

### Tabelas

Tabelas são o calcanhar de Aquiles do RAG. Opções, da mais simples para a mais robusta:

- **Tabela em Markdown** dentro do chunk: funciona para tabelas pequenas; o LLM lê Markdown bem.
- **Uma linha por chunk com o cabeçalho repetido**: "Prazo de sigilo — grau: reservado; prazo: 5 anos". Bom para tabelas longas consultadas linha a linha.
- **Resumo da tabela** gerado por LLM, indexado no lugar da tabela, com a tabela original guardada para entregar ao LLM na geração (é o padrão *multi-vector* / parent-child do módulo 4).
- **Levar para um banco relacional** e consultar com SQL (Text-to-SQL, módulo 11), quando a pergunta é agregação ("quantos…", "qual a soma…").

## 3.5 Metadados: o que guardar e por quê

Metadados são os campos que acompanham cada chunk. Eles servem a quatro coisas:

| Uso | Exemplos de campos | Módulo |
|---|---|---|
| **Citação** | título, URL, página, seção, artigo | 7 |
| **Filtro** | tipo de documento, produto, idioma, data, cliente | 5, 6 |
| **Permissão** | grupos/usuários com acesso (ACL), nível de sigilo | 12 |
| **Manutenção** | id do documento, hash do conteúdo, versão, data de ingestão, parser usado | 3.6 |

Três conselhos práticos:

- **Extraia metadados na ingestão, não depois.** O número do artigo, a seção e a página só são fáceis de obter enquanto o documento está inteiro. No lab 03, cada chunk sabe a página e o artigo em que começa porque guardamos os offsets antes de partir o texto.
- **Guarde o necessário para filtrar como colunas tipadas**, não como texto livre. "Data de publicação" como data permite `>=`; como string "15/8/2018", não.
- **Permissão é metadado obrigatório em ambiente corporativo.** Um RAG que ignora a ACL vaza documentos: o usuário pergunta e o LLM resume o que ele não podia ler. Filtre por permissão **na busca**, não depois da geração.

## 3.6 Ingestão incremental e idempotente

O primeiro protótipo reindexa tudo a cada execução. Em produção, documentos chegam, mudam e são apagados todo dia, e reindexar tudo fica caro. O desenho clássico:

```mermaid
flowchart TD
    S["Fonte<br/>(lista de documentos)"] --> H["Para cada documento:<br/>id estável + hash do conteúdo"]
    H --> Q{"Já existe no<br/>registro?"}
    Q -->|"não"| N["Novo: parse, chunk,<br/>embed, insere"]
    Q -->|"sim, hash igual"| P["Sem mudança: pula"]
    Q -->|"sim, hash diferente"| U["Alterado: apaga os chunks<br/>antigos do documento<br/>e insere os novos"]
    R["Ids no registro que<br/>sumiram da fonte"] --> D["Apagado: remove os chunks"]
```

Os ingredientes:

- **Id estável do documento** (URL, caminho, id no sistema de origem) e **id determinístico do chunk** (`doc_id#n` ou um hash). Com ids determinísticos, reprocessar o mesmo documento faz *upsert* em vez de duplicar: a operação fica **idempotente**.
- **Hash do conteúdo** normalizado para detectar mudança sem comparar texto.
- **Um registro** (tabela ou arquivo) de documento → hash → ids dos chunks, para saber o que apagar.
- **Versão do pipeline** (parser, chunker, modelo de embedding) no metadado. Mudou o modelo de embedding? Os vetores antigos ficam incompatíveis e **tudo** precisa ser reindexado (módulo 2). Mudou só o chunker? Idem.

O LangChain tem uma implementação pronta desse padrão: a função `index` de `langchain_core.indexing`, que usa um `RecordManager` (o registro acima) e oferece modos de limpeza `incremental` e `full`. O LlamaIndex tem o equivalente na `IngestionPipeline` com `docstore`.

## 3.7 Ingestão com LangChain

O LangChain representa tudo como `Document`: `page_content` (texto) e `metadata` (dicionário). Loaders transformam arquivos em `Document`s; splitters transformam `Document`s em chunks, também `Document`s.

```python
from langchain_core.documents import Document
from pypdf import PdfReader

def load_pdf(path):
    reader = PdfReader(path)
    pages, page_starts, offset = [], [], 0
    for page in reader.pages:
        text = page.extract_text() or ""
        page_starts.append(offset)          # onde cada página começa no texto inteiro
        pages.append(text)
        offset += len(text) + 1
    return Document(page_content="\n".join(pages),
                    metadata={"source": str(path), "page_starts": page_starts})
```

!!! info "`langchain-community` foi descontinuado"
    Por anos, os loaders prontos (`PyPDFLoader`, `TextLoader`, `WebBaseLoader`…) moravam no pacote `langchain-community`. Em 2026, o LangChain anunciou o fim dele ([anúncio](https://github.com/langchain-ai/langchain-community/issues/674)): as integrações passam a viver em pacotes dedicados (`langchain-docling`, `langchain-unstructured`, `langchain-pymupdf4llm`…) e a recomendação para casos simples é escrever o loader no código da aplicação. O lab 03 segue esse caminho: o loader acima tem 15 linhas e você controla cada metadado. Material antigo (inclusive cursos) ainda usa `from langchain_community.document_loaders import ...`; o conceito é o mesmo.

## 3.8 Experimento: a mesma lei em três formatos

O lab 03 indexa o mesmo corpus a partir de três fontes, com o mesmo splitter, o mesmo modelo de embedding e o mesmo golden set (33 perguntas respondíveis):

| Fonte | Chunks | hit@1 | hit@5 | MRR@5 |
|---|---|---|---|---|
| Markdown limpo (do HTML, sem texto revogado nem notas) | 142 | **57,6%** | **90,9%** | **0,706** |
| PDF oficial, texto cru do `pypdf` | 153 | 36,4% | 90,9% | 0,585 |
| PDF com limpeza (junta linhas, remove notas editoriais) | 144 | 54,5% | 81,8% | 0,659 |

O que os números dizem:

- **O PDF cru derruba o hit@1 de 58% para 36%.** O artigo certo ainda aparece no top-5, mas cai de posição: as notas editoriais repetidas ("redação dada pela Lei nº 13.853…") aparecem em dezenas de chunks e os deixam parecidos entre si, e o texto revogado compete com o vigente.
- **Uma limpeza de 15 linhas recupera quase tudo no hit@1** (54,5%). Ainda há perda no hit@5, provavelmente pelo texto revogado, que o PDF não marca e a limpeza não consegue remover.
- **Cuidado com o tamanho da amostra**: com 33 perguntas, cada pergunta vale 3 pontos percentuais. Diferenças de 3 a 6 pontos podem ser ruído; a queda de 21 pontos no hit@1 não é.

!!! lab "Na prática"
    O [lab 03](../labs.md#lab-03-o-mesmo-rag-com-langchain) roda esse experimento com `uv run rag03 compare-sources`. Desafio: troque o `pypdf` pelo `pymupdf4llm` ou pelo Docling e compare.

## 3.9 Armadilhas comuns

- **Confiar no parser sem olhar a saída.** Abra uma amostra de chunks e leia. Dez minutos de leitura acham problemas que nenhuma métrica mostra.
- **Indexar a versão errada**: rascunho, documento revogado, política antiga. Metadado de vigência e um processo de remoção resolvem.
- **Perder a estrutura** ao converter para texto puro: títulos e listas ajudam o chunking e o LLM.
- **Esquecer a ACL**: o RAG vira um canal de vazamento de dados.
- **Reindexar tudo a cada execução**, ou o oposto: nunca apagar os chunks de documentos removidos, que continuam respondendo perguntas com informação velha.
- **Ignorar o idioma**: documentos misturados (português e inglês) com um modelo de embedding monolíngue.

## Autoavaliação

??? question "1. Por que \"usar a fonte estruturada em vez do PDF\" costuma ser o maior ganho de ingestão?"
    Porque o PDF descarta a estrutura (parágrafos, títulos, tabelas, marcações como texto revogado) e o parser precisa adivinhá-la a partir da geometria. Na fonte estruturada (HTML, Markdown, API, banco), a estrutura já está lá: não há o que reconstruir nem errar.

??? question "2. No experimento do lab 03, o PDF cru manteve o hit@5 e derrubou o hit@1. Como explicar?"
    O conteúdo certo continua no índice, então aparece entre os 5 primeiros. Mas o ruído (notas editoriais repetidas, texto revogado, quebras de linha) deixa muitos chunks parecidos entre si e com a pergunta, e o chunk certo perde a primeira posição para vizinhos ruidosos.

??? question "3. Para que serve o hash do conteúdo numa ingestão incremental?"
    Para detectar se um documento mudou sem comparar o texto inteiro: se o hash for igual ao registrado, pula; se for diferente, apaga os chunks antigos daquele documento e indexa os novos. Junto com ids determinísticos, torna a ingestão idempotente.

??? question "4. Você trocou o modelo de embedding. O que precisa reprocessar?"
    Todos os vetores: os antigos estão em outro espaço vetorial e não são comparáveis com as perguntas embeddadas pelo modelo novo. Parsing e chunking podem ser reaproveitados se estiverem guardados. Por isso vale salvar a versão do modelo como metadado.

??? question "5. Onde aplicar o controle de acesso num RAG corporativo, e por que não depois da geração?"
    Na busca, como filtro de metadados: os chunks que o usuário não pode ler nem chegam ao LLM. Depois da geração é tarde: o LLM já pode ter resumido ou citado o conteúdo proibido na resposta.

## Referências

- LangChain. [Document loaders](https://docs.langchain.com/oss/python/integrations/document_loaders) (lista de integrações).
- LangChain. [Sunsetting `langchain-community`](https://github.com/langchain-ai/langchain-community/issues/674).
- Auer et al. (2024). [Docling Technical Report](https://arxiv.org/abs/2408.09869) (IBM Research).
- [Unstructured — documentação](https://docs.unstructured.io/open-source/introduction/overview).
- Microsoft. [MarkItDown](https://github.com/microsoft/markitdown).
- Barbaresi (2021). [Trafilatura: A Web Scraping Library and Command-Line Tool for Text Discovery and Extraction](https://aclanthology.org/2021.acl-demo.15/).
- Broder (1997). [On the resemblance and containment of documents](https://ieeexplore.ieee.org/document/666900) — a origem do MinHash, para deduplicação.
- Barnett et al. (2024). [Seven Failure Points When Engineering a Retrieval Augmented Generation System](https://arxiv.org/abs/2401.05856) — vários pontos de falha nascem na ingestão.
