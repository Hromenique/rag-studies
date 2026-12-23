package dev.ragstudies.lab11;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.OnnxEmbeddingModel;
import dev.langchain4j.model.embedding.onnx.PoolingMode;
import dev.langchain4j.model.output.Response;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.ProxySelector;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;

/**
 * O mesmo {@code intfloat/multilingual-e5-small} dos labs Python, rodando em processo na JVM via
 * ONNX Runtime ({@link OnnxEmbeddingModel}). Sem servidor, sem Python.
 *
 * <p>Os modelos E5 exigem prefixos: {@code "query: "} na pergunta e {@code "passage: "} nos
 * documentos (módulo 2, seção 2.6). O {@code EmbeddingModel} do LangChain4j não sabe disso, então
 * expomos duas "visões" do mesmo modelo: {@link #passages()} para indexar e {@link #queries()}
 * para buscar. Esquecer o prefixo não dá erro nenhum: só piora a recuperação em silêncio.
 */
public final class E5Embeddings {

    private static final String REPO = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/onnx/";
    private static final List<String> FILES = List.of("model.onnx", "tokenizer.json");

    private final EmbeddingModel model;

    public E5Embeddings(Path modelDir) {
        download(modelDir);
        // O E5 usa mean pooling (média dos vetores dos tokens), como o sentence-transformers faz.
        this.model = new OnnxEmbeddingModel(
                modelDir.resolve("model.onnx"), modelDir.resolve("tokenizer.json"), PoolingMode.MEAN);
    }

    public EmbeddingModel passages() {
        return new Prefixed(model, "passage: ");
    }

    public EmbeddingModel queries() {
        return new Prefixed(model, "query: ");
    }

    /** Baixa o modelo ONNX (~470 MB) e o tokenizer na primeira execução. */
    private static void download(Path dir) {
        try {
            Files.createDirectories(dir);
            HttpClient http = HttpClient.newBuilder()
                    .followRedirects(HttpClient.Redirect.NORMAL) // o Hugging Face redireciona para a CDN
                    .proxy(ProxySelector.getDefault())          // respeita -Dhttps.proxyHost, se houver
                    .build();
            for (String file : FILES) {
                Path target = dir.resolve(file);
                if (Files.exists(target)) continue;
                System.err.println("baixando " + file + " do Hugging Face (só na primeira vez)...");
                Path partial = dir.resolve(file + ".part");
                HttpResponse<Path> resp = http.send(
                        HttpRequest.newBuilder(URI.create(REPO + file)).build(),
                        HttpResponse.BodyHandlers.ofFile(partial));
                if (resp.statusCode() != 200) {
                    throw new IOException("HTTP " + resp.statusCode() + " ao baixar " + file);
                }
                Files.move(partial, target, StandardCopyOption.ATOMIC_MOVE);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        }
    }

    /** Decorator: acrescenta o prefixo antes de delegar ao modelo de verdade. */
    private record Prefixed(EmbeddingModel delegate, String prefix) implements EmbeddingModel {

        @Override
        public Response<List<Embedding>> embedAll(List<TextSegment> segments) {
            List<TextSegment> prefixed = segments.stream()
                    .map(s -> TextSegment.from(prefix + s.text(), s.metadata()))
                    .toList();
            return delegate.embedAll(prefixed);
        }

        @Override
        public int dimension() {
            return delegate.dimension();
        }

        @Override
        public String modelName() {
            return "intfloat/multilingual-e5-small (" + prefix.strip() + ")";
        }
    }
}
