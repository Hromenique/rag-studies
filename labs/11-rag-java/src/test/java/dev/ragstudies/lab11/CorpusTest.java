package dev.ragstudies.lab11;

import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.rag.content.Content;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Testes sem rede e sem modelo: só as regras de chunking, citação e avaliação. */
class CorpusTest {

    private static Corpus.Document doc(String text) {
        return new Corpus.Document("lgpd", "Lei X", text, Map.of("short_title", "LGPD"));
    }

    @Test
    void frontMatterIsParsedAndQuotesRemoved() {
        Map<String, String> meta = new LinkedHashMap<>();
        String body = Corpus.parseFrontMatter("---\ntitle: \"Lei 1\"\nshort_title: L1\n---\n\nTexto", meta);
        assertEquals("Lei 1", meta.get("title"));
        assertEquals("L1", meta.get("short_title"));
        assertEquals("Texto", body);
    }

    @Test
    void chunksTrackArticlesAndOverlapOneParagraph() {
        String text = "Art. 1º " + "a".repeat(500) + "\n\nArt. 2º " + "b".repeat(500)
                + "\n\nArt. 3º " + "c".repeat(500);
        List<TextSegment> chunks = Corpus.chunk(doc(text), 1200, 1);
        assertEquals(2, chunks.size());
        assertEquals("1,2", chunks.get(0).metadata().getString("article_ids"));
        assertEquals("Arts. 1º a 2º", chunks.get(0).metadata().getString("articles"));
        // o art. 2º se repete no início do segundo chunk (sobreposição de 1 parágrafo)
        assertTrue(chunks.get(1).text().startsWith("Art. 2º"));
        assertEquals("2,3", chunks.get(1).metadata().getString("article_ids"));
        assertEquals("lgpd#1", chunks.get(1).metadata().getString("chunk_id"));
        assertEquals("LGPD, Arts. 2º a 3º", Corpus.source(chunks.get(1)));
    }

    @Test
    void longParagraphIsSplitBySentence() {
        String sentence = "x".repeat(300) + ".";
        List<String> pieces = Corpus.splitLong(String.join(" ", List.of(sentence, sentence, sentence)), 650);
        assertEquals(2, pieces.size());
        assertTrue(pieces.stream().allMatch(p -> p.length() <= 650));
    }

    @Test
    void articleWithLetterSuffixKeepsItsId() {
        List<TextSegment> chunks = Corpus.chunk(doc("Art. 55-J Compete à ANPD:\n\nI - zelar"), 1200, 1);
        assertEquals("55-J", chunks.getFirst().metadata().getString("article_ids"));
    }

    @Test
    void goldenMatchUsesDocAndArticle() throws Exception {
        TextSegment chunk = TextSegment.from("...", Metadata.from(Map.of("doc", "lgpd", "article_ids", "18,19")));
        var json = new ObjectMapper();
        assertTrue(Main.matches(chunk, json.readTree("[{\"doc\": \"lgpd\", \"article\": \"19\"}]")));
        assertFalse(Main.matches(chunk, json.readTree("[{\"doc\": \"lai\", \"article\": \"19\"}]")));
        assertFalse(Main.matches(chunk, json.readTree("[{\"doc\": \"lgpd\", \"article\": \"1\"}]")));
    }

    @Test
    void contextIsNumberedAndEscaped() {
        TextSegment s = TextSegment.from("a < b", Metadata.from(Map.of("short_title", "LGPD", "articles", "Art. 1º")));
        String ctx = Main.formatContext(List.of(Content.from(s)));
        assertTrue(ctx.contains("<documento id=\"1\" fonte=\"LGPD, Art. 1º\">"));
        assertTrue(ctx.contains("a &lt; b"));
    }

    @Test
    void realCorpusHas152Chunks() {
        // mesmo número do lab 02 (Python): prova de que a tradução do chunking é fiel
        Path corpus = Path.of("").toAbsolutePath().getParent().getParent().resolve("datasets/corpus");
        assertEquals(152, Corpus.chunkAll(Corpus.load(corpus), 1200, 1).size());
    }
}
