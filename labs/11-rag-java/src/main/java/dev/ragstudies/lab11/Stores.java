package dev.ragstudies.lab11;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.store.embedding.pgvector.PgVectorEmbeddingStore;
import dev.langchain4j.store.embedding.pgvector.PgVectorEmbeddingStore.SearchMode;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Onde os vetores ficam. Os dois implementam a mesma interface {@link EmbeddingStore}, então o
 * resto do código não muda ao trocar um pelo outro (como o {@code VectorStore} do LangChain Python).
 *
 * <ul>
 *   <li>{@code memory}: busca exata (força bruta) na JVM, salva num arquivo JSON. Bom para estudo e
 *       para corpora pequenos como o nosso (152 chunks).</li>
 *   <li>{@code pgvector}: o Postgres do lab 05 ({@code docker compose up -d postgres}). Aceita
 *       busca híbrida (vetor + full-text do Postgres, fundidos por RRF).</li>
 * </ul>
 */
public final class Stores {

    public enum Kind { MEMORY, PGVECTOR }

    private static final String TABLE = "lab11_chunks";

    private Stores() {}

    /** Abre o store; se estiver vazio (ou {@code rebuild}), indexa os chunks. */
    public static EmbeddingStore<TextSegment> open(
            Kind kind, boolean hybrid, boolean rebuild, Path cacheDir,
            List<TextSegment> chunks, EmbeddingModel passages) {
        return switch (kind) {
            case MEMORY -> memory(rebuild, cacheDir, chunks, passages);
            case PGVECTOR -> pgvector(hybrid, rebuild, chunks, passages);
        };
    }

    private static EmbeddingStore<TextSegment> memory(
            boolean rebuild, Path cacheDir, List<TextSegment> chunks, EmbeddingModel passages) {
        Path file = cacheDir.resolve("memory-store.json");
        if (!rebuild && Files.exists(file)) {
            return InMemoryEmbeddingStore.fromFile(file);
        }
        InMemoryEmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
        index(store, chunks, passages);
        try {
            Files.createDirectories(cacheDir);
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        store.serializeToFile(file);
        return store;
    }

    private static EmbeddingStore<TextSegment> pgvector(
            boolean hybrid, boolean rebuild, List<TextSegment> chunks, EmbeddingModel passages) {
        PgVectorEmbeddingStore store = PgVectorEmbeddingStore.builder()
                .host(env("PGHOST", "localhost"))
                .port(Integer.parseInt(env("PGPORT", "5432")))
                .database(env("PGDATABASE", "rag"))
                .user(env("PGUSER", "rag"))
                .password(env("PGPASSWORD", "rag")) // credenciais do docker-compose do lab 05 (só estudo)
                .table(TABLE)
                .dimension(passages.dimension())
                .createTable(true)
                .dropTableFirst(rebuild)
                .searchMode(hybrid ? SearchMode.HYBRID : SearchMode.VECTOR)
                .textSearchConfig("portuguese") // stemming e stopwords em português no full-text
                .build();
        // a tabela persiste entre execuções: só indexa se estiver vazia (ou com --rebuild)
        boolean empty = store.search(EmbeddingSearchRequest.builder()
                .queryEmbedding(passages.embed("lei").content())
                .query("lei")
                .maxResults(1).build()).matches().isEmpty();
        if (rebuild || empty) {
            index(store, chunks, passages);
        }
        return store;
    }

    private static void index(EmbeddingStore<TextSegment> store, List<TextSegment> chunks, EmbeddingModel passages) {
        long start = System.nanoTime();
        List<Embedding> vectors = passages.embedAll(chunks).content();
        store.addAll(vectors, chunks);
        System.err.printf("indexados %d chunks em %.1f s%n", chunks.size(), (System.nanoTime() - start) / 1e9);
    }

    private static String env(String name, String fallback) {
        String v = System.getenv(name);
        return v == null || v.isBlank() ? fallback : v;
    }
}
