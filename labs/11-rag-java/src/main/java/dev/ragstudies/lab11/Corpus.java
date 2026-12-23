package dev.ragstudies.lab11;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Carrega o corpus ({@code datasets/corpus/*.md}) e divide em chunks.
 *
 * <p>É uma tradução linha a linha de {@code labs/02-rag-do-zero/.../documents.py}: mesmas regras,
 * mesmos limites, mesmos metadados. Assim os dois labs produzem <em>os mesmos</em> 152 chunks e
 * dá para comparar Python e Java medindo a recuperação no mesmo golden set.
 *
 * <p>O LangChain4j tem divisores prontos ({@code DocumentSplitters.recursive(...)}); aqui o
 * divisor é nosso porque o objetivo é reproduzir o lab 02. O módulo 13 mostra os prontos.
 */
public final class Corpus {

    /** Um documento de origem (uma lei inteira), com o cabeçalho YAML já lido. */
    public record Document(String docId, String title, String text, Map<String, String> metadata) {}

    // UNICODE_CHARACTER_CLASS: \s e \d com o mesmo significado do Python (que é Unicode por padrão).
    private static final int FLAGS = Pattern.UNICODE_CHARACTER_CLASS;
    // "Art. 5º", "Art. 10.", "Art. 18-A" ...
    private static final Pattern ARTICLE = Pattern.compile(
            "^Art\\.\\s*(\\d+[º°]?(?:-[A-Z])?)", FLAGS | Pattern.CASE_INSENSITIVE);
    private static final Pattern PARAGRAPH_BREAK = Pattern.compile("\\n\\s*\\n", FLAGS);
    private static final Pattern SENTENCE_BREAK = Pattern.compile("(?<=[.;:])\\s+", FLAGS);

    private Corpus() {}

    /** Carrega todos os {@code .md} do diretório, em ordem alfabética (como o {@code sorted(glob)} do Python). */
    public static List<Document> load(Path corpusDir) {
        try (Stream<Path> files = Files.list(corpusDir)) {
            List<Document> docs = new ArrayList<>();
            for (Path path : files.filter(p -> p.toString().endsWith(".md")).sorted().toList()) {
                String raw = Files.readString(path);
                String name = path.getFileName().toString();
                String docId = name.substring(0, name.length() - 3);
                Map<String, String> meta = new LinkedHashMap<>();
                String body = parseFrontMatter(raw, meta);
                docs.add(new Document(docId, meta.getOrDefault("title", docId), body, meta));
            }
            if (docs.isEmpty()) {
                throw new IllegalStateException("Nenhum .md em " + corpusDir
                        + ". Rode antes: uv run python datasets/scripts/download_corpus.py");
            }
            return docs;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Lê um cabeçalho {@code ---}/{@code ---} com linhas {@code chave: valor}; devolve o corpo. */
    static String parseFrontMatter(String raw, Map<String, String> meta) {
        if (!raw.startsWith("---")) {
            return raw;
        }
        int end = raw.indexOf("---", 3);
        String header = raw.substring(3, end);
        for (String line : header.strip().split("\n")) {
            int colon = line.indexOf(':');
            String key = colon < 0 ? line : line.substring(0, colon);
            String value = colon < 0 ? "" : line.substring(colon + 1);
            meta.put(key.strip(), stripQuotes(value.strip()));
        }
        return raw.substring(end + 3).stripLeading();
    }

    private static String stripQuotes(String s) {
        int start = 0;
        int end = s.length();
        while (start < end && s.charAt(start) == '"') start++;
        while (end > start && s.charAt(end - 1) == '"') end--;
        return s.substring(start, end);
    }

    static List<String> paragraphs(String text) {
        List<String> out = new ArrayList<>();
        for (String p : PARAGRAPH_BREAK.split(text)) {
            if (!p.strip().isEmpty()) out.add(p.strip());
        }
        return out;
    }

    /** Quebra um parágrafo maior que {@code maxChars} em frases (último recurso: corte bruto). */
    static List<String> splitLong(String paragraph, int maxChars) {
        if (paragraph.length() <= maxChars) return List.of(paragraph);
        List<String> pieces = new ArrayList<>();
        String current = "";
        for (String sentence : SENTENCE_BREAK.split(paragraph)) {
            while (sentence.length() > maxChars) { // frase gigante: corte bruto
                pieces.add(sentence.substring(0, maxChars));
                sentence = sentence.substring(maxChars);
            }
            if (!current.isEmpty() && current.length() + 1 + sentence.length() > maxChars) {
                pieces.add(current);
                current = sentence;
            } else {
                current = (current + " " + sentence).strip();
            }
        }
        if (!current.isEmpty()) pieces.add(current);
        return pieces;
    }

    static String articleLabel(List<String> articles) {
        List<String> unique = new ArrayList<>(new LinkedHashSet<>(articles));
        if (unique.isEmpty()) return "";
        if (unique.size() == 1) return "Art. " + unique.getFirst();
        return "Arts. " + unique.getFirst() + " a " + unique.getLast();
    }

    private record Para(String text, String article) {}

    private static int joinedLength(List<Para> items) {
        int total = 0;
        for (Para p : items) total += p.text().length();
        return total + 2 * Math.max(items.size() - 1, 0); // "\n\n" entre parágrafos
    }

    /**
     * Agrupa parágrafos consecutivos em chunks de até {@code maxChars} caracteres, com os últimos
     * {@code overlapParagraphs} parágrafos repetidos no início do chunk seguinte.
     */
    public static List<TextSegment> chunk(Document doc, int maxChars, int overlapParagraphs) {
        List<Para> paras = new ArrayList<>();
        String currentArticle = null;
        for (String para : paragraphs(doc.text())) {
            Matcher m = ARTICLE.matcher(para);
            if (m.find()) currentArticle = m.group(1);
            for (String piece : splitLong(para, maxChars)) paras.add(new Para(piece, currentArticle));
        }

        List<TextSegment> chunks = new ArrayList<>();
        List<Para> window = new ArrayList<>();
        for (Para para : paras) {
            List<Para> candidate = new ArrayList<>(window);
            candidate.add(para);
            if (!window.isEmpty() && joinedLength(candidate) > maxChars) {
                chunks.add(flush(doc, window, chunks.size()));
                window = overlapParagraphs > 0
                        ? new ArrayList<>(window.subList(Math.max(0, window.size() - overlapParagraphs), window.size()))
                        : new ArrayList<>();
                List<Para> withOverlap = new ArrayList<>(window);
                withOverlap.add(para);
                // se a sobreposição + o novo parágrafo ainda estouram, descarta a sobreposição
                if (joinedLength(withOverlap) > maxChars) window = new ArrayList<>();
            }
            window.add(para);
        }
        if (!window.isEmpty()) chunks.add(flush(doc, window, chunks.size()));
        return chunks;
    }

    private static TextSegment flush(Document doc, List<Para> window, int index) {
        List<String> texts = new ArrayList<>();
        List<String> articles = new ArrayList<>();
        for (Para p : window) {
            texts.add(p.text());
            if (p.article() != null) articles.add(p.article());
        }
        LinkedHashSet<String> ids = new LinkedHashSet<>();
        for (String a : articles) ids.add(a.replaceAll("[º°]", "")); // "18", "55-K"... sem repetir

        Metadata meta = Metadata.from(doc.metadata());
        meta.put("title", doc.title());
        meta.put("doc", doc.docId());
        meta.put("chunk_id", doc.docId() + "#" + index);
        meta.put("articles", articleLabel(articles)); // rótulo para citação: "Arts. 5º a 7º"
        meta.put("article_ids", String.join(",", ids)); // para filtros e avaliação: "5,6,7"
        return TextSegment.from(String.join("\n\n", texts), meta);
    }

    public static List<TextSegment> chunkAll(List<Document> docs, int maxChars, int overlapParagraphs) {
        List<TextSegment> all = new ArrayList<>();
        for (Document d : docs) all.addAll(chunk(d, maxChars, overlapParagraphs));
        return all;
    }

    /** Rótulo legível da origem, usado nas citações (ex.: "LGPD, Art. 7º"). */
    public static String source(TextSegment segment) {
        Metadata m = segment.metadata();
        String title = m.getString("short_title") != null ? m.getString("short_title") : m.getString("title");
        String articles = m.getString("articles");
        return articles == null || articles.isEmpty() ? title : title + ", " + articles;
    }
}
