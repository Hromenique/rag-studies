package dev.ragstudies.lab11;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.ollama.OllamaChatModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.service.Result;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Linha de comando do lab 11. Rode com {@code mvn -q exec:java -Dexec.args="..."}:
 *
 * <pre>
 *   index  [--store memory|pgvector] [--hybrid]     (re)indexa o corpus
 *   search "pergunta" [-k 5] [--store ...] [--hybrid] só recuperação
 *   ask    "pergunta" [-k 5] [--store ...]          RAG completo com o Ollama
 *   eval   [--store ...] [--hybrid] [--golden qa_lexical]  hit rate@k e MRR no golden set (sem LLM)
 *   embed  "texto" ...                               imprime vetores (para comparar com o Python)
 * </pre>
 */
public final class Main {

    // labs/11-rag-java -> raiz do repositório (rode os comandos de dentro da pasta do lab)
    private static final Path ROOT = Path.of("").toAbsolutePath().getParent().getParent();
    private static final Path CORPUS = ROOT.resolve("datasets/corpus");
    private static final Path GOLDEN_DIR = ROOT.resolve("datasets/golden");
    private static final Path HERE = Path.of("").toAbsolutePath();

    private record Options(String command, String text, int k, Stores.Kind store, boolean hybrid, boolean rebuild,
                           String golden) {}

    public static void main(String[] args) throws IOException {
        Locale.setDefault(Locale.of("pt", "BR"));
        if (args.length == 0) {
            System.err.println("uso: index | search \"pergunta\" | ask \"pergunta\" | eval | embed \"texto\"");
            System.exit(2);
        }
        Options o = parse(args);
        if (o.command().equals("embed")) {
            embed(Arrays.copyOfRange(args, 1, args.length));
            return;
        }

        E5Embeddings e5 = new E5Embeddings(HERE.resolve("models/multilingual-e5-small"));
        List<TextSegment> chunks = Corpus.chunkAll(Corpus.load(CORPUS), 1200, 1);
        EmbeddingStore<TextSegment> store = Stores.open(
                o.store(), o.hybrid(), o.rebuild() || o.command().equals("index"),
                HERE.resolve(".cache"), chunks, e5.passages());

        switch (o.command()) {
            case "index" -> System.out.printf("%d chunks no store %s%n", chunks.size(), o.store());
            case "search" -> {
                List<EmbeddingMatch<TextSegment>> hits = search(store, e5, o.text(), o.k());
                for (int i = 0; i < hits.size(); i++) {
                    EmbeddingMatch<TextSegment> h = hits.get(i);
                    System.out.printf("%d. [%.3f] %s%n   %s%n", i + 1, h.score(),
                            Corpus.source(h.embedded()), preview(h.embedded().text()));
                }
            }
            case "ask" -> ask(store, e5, o.text(), o.k());
            case "eval" -> eval(store, e5, GOLDEN_DIR.resolve(o.golden() + ".jsonl"));
            default -> throw new IllegalArgumentException("comando desconhecido: " + o.command());
        }
    }

    static List<EmbeddingMatch<TextSegment>> search(
            EmbeddingStore<TextSegment> store, E5Embeddings e5, String question, int k) {
        return store.search(EmbeddingSearchRequest.builder()
                .queryEmbedding(e5.queries().embed(question).content())
                .query(question) // usado só na busca híbrida do pgvector (parte full-text)
                .maxResults(k)
                .build()).matches();
    }

    /** RAG completo: AI Service + retriever + um injetor que formata os trechos como no lab 02. */
    private static void ask(EmbeddingStore<TextSegment> store, E5Embeddings e5, String question, int k) {
        ChatModel llm = OllamaChatModel.builder()
                .baseUrl(System.getenv().getOrDefault("OLLAMA_HOST_URL", "http://localhost:11434"))
                .modelName(System.getenv().getOrDefault("RAG_OLLAMA_MODEL", "gemma3:4b"))
                .temperature(0.0)
                .numCtx(8192)
                .timeout(Duration.ofMinutes(5))
                .build();

        var retriever = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(store)
                .embeddingModel(e5.queries()) // a pergunta recebe o prefixo "query: "
                .maxResults(k)
                .build();

        var augmentor = DefaultRetrievalAugmentor.builder()
                .contentRetriever(retriever)
                // O injetor padrão junta os trechos com "\n\n". Este os numera em XML, para o
                // modelo citar [1], [2]... (módulo 7). É um lambda: ContentInjector é uma interface funcional.
                .contentInjector((contents, message) -> UserMessage.from(
                        formatContext(contents) + "\n\nPergunta: " + ((UserMessage) message).singleText()))
                .build();

        Assistente assistente = AiServices.builder(Assistente.class)
                .chatModel(llm)
                .retrievalAugmentor(augmentor)
                .build();

        long start = System.nanoTime();
        Result<String> result = assistente.responder(question);
        System.out.println(result.content());
        System.out.println("\nFontes:");
        List<Content> sources = result.sources();
        for (int i = 0; i < sources.size(); i++) {
            System.out.printf("  [%d] %s%n", i + 1, Corpus.source(sources.get(i).textSegment()));
        }
        System.out.printf("%n(%.0f s, %s)%n", (System.nanoTime() - start) / 1e9, result.tokenUsage());
    }

    static String formatContext(List<Content> contents) {
        StringBuilder sb = new StringBuilder("<documentos>\n");
        for (int i = 0; i < contents.size(); i++) {
            TextSegment s = contents.get(i).textSegment();
            sb.append("<documento id=\"").append(i + 1).append("\" fonte=\"")
                    .append(escape(Corpus.source(s), true)).append("\">\n")
                    .append(escape(s.text(), false)).append("\n</documento>\n");
        }
        return sb.append("</documentos>").toString();
    }

    private static String escape(String s, boolean quotes) {
        String out = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
        return quotes ? out.replace("\"", "&quot;").replace("'", "&#x27;") : out;
    }

    /** Hit rate@k e MRR@k, com a mesma regra do lab 02: algum chunk do artigo esperado no top-k? */
    private static void eval(EmbeddingStore<TextSegment> store, E5Embeddings e5, Path golden) throws IOException {
        ObjectMapper json = new ObjectMapper();
        List<JsonNode> items = new ArrayList<>();
        for (String line : Files.readAllLines(golden)) {
            if (line.isBlank()) continue;
            JsonNode item = json.readTree(line);
            if (item.path("answerable").asBoolean(true)) items.add(item);
        }
        int[] ks = {1, 3, 5, 10};
        int[] ranks = new int[items.size()];
        for (int i = 0; i < items.size(); i++) {
            JsonNode item = items.get(i);
            List<EmbeddingMatch<TextSegment>> hits = search(store, e5, item.get("question").asText(), 10);
            ranks[i] = 0;
            for (int r = 0; r < hits.size() && ranks[i] == 0; r++) {
                if (matches(hits.get(r).embedded(), item.get("expected"))) ranks[i] = r + 1;
            }
        }
        System.out.printf("%s: %d perguntas respondíveis%n%n| k | Hit rate@k | MRR@k |%n|---|---|---|%n", golden.getFileName(), items.size());
        for (int k : ks) {
            double hit = 0;
            double rr = 0;
            for (int rank : ranks) {
                if (rank > 0 && rank <= k) {
                    hit++;
                    rr += 1.0 / rank;
                }
            }
            System.out.printf("| %d | %.1f%% | %.3f |%n", k, 100 * hit / ranks.length, rr / ranks.length);
        }
    }

    static boolean matches(TextSegment chunk, JsonNode expected) {
        List<String> ids = Arrays.asList(chunk.metadata().getString("article_ids").split(","));
        for (JsonNode e : expected) {
            if (e.get("doc").asText().equals(chunk.metadata().getString("doc"))
                    && ids.contains(e.get("article").asText())) {
                return true;
            }
        }
        return false;
    }

    /** Vetores em JSON, para conferir que Java e Python produzem o mesmo embedding. */
    private static void embed(String[] texts) throws IOException {
        E5Embeddings e5 = new E5Embeddings(HERE.resolve("models/multilingual-e5-small"));
        List<float[]> out = new ArrayList<>();
        for (String t : texts) out.add(e5.queries().embed(t).content().vector());
        System.out.println(new ObjectMapper().writeValueAsString(out));
    }

    private static String preview(String text) {
        String flat = text.replaceAll("\\s+", " ");
        return flat.length() > 160 ? flat.substring(0, 160) + "…" : flat;
    }

    private static Options parse(String[] args) {
        String command = args[0];
        String text = null;
        int k = 5;
        Stores.Kind store = Stores.Kind.MEMORY;
        boolean hybrid = false;
        boolean rebuild = false;
        String golden = "qa";
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "-k" -> k = Integer.parseInt(args[++i]);
                case "--store" -> store = Stores.Kind.valueOf(args[++i].toUpperCase(Locale.ROOT));
                case "--hybrid" -> hybrid = true;
                case "--rebuild" -> rebuild = true;
                case "--golden" -> golden = args[++i]; // qa (padrão) ou qa_lexical
                default -> text = text == null ? args[i] : text;
            }
        }
        if (hybrid && store != Stores.Kind.PGVECTOR) {
            throw new IllegalArgumentException("--hybrid só existe com --store pgvector");
        }
        if ((command.equals("search") || command.equals("ask")) && text == null) {
            throw new IllegalArgumentException(command + " precisa de uma pergunta entre aspas");
        }
        return new Options(command, text, k, store, hybrid, rebuild, golden);
    }
}
