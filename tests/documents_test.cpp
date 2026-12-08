/* tests/documents_test.cpp -- files in a chat message (core/server/documents.h).
 *
 * The request path runs against a stand-in for rad-pdf (FakeReader replaces DocReader::run), so a
 * PDF's pages, their order, the picture budget, the limits and the cache are checked without
 * pdfium. The last cases run the real rad-pdf on PDFs written here, when the build has one
 * (RAD_PDF_EXE, set with RAD_PDFIUM_DIR).
 */
#include "server_fakes.h"
#include "server/documents.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

std::string b64(const std::string& s) { return base64_encode(s.data(), s.size()); }

/* Starts as a PDF does, which is all expand_document looks at before the reader. */
const std::string kPdf = "%PDF-1.7\nfake";

struct FakeReader : DocReader {
    DocPages pages;
    DocError fail = DocError::None;
    std::vector<int64_t> asked;   /* each run's page_pixels */

    explicit FakeReader(DocOptions o = {}) : DocReader(with_on(std::move(o))) {}
    static DocOptions with_on(DocOptions o) { o.enabled = true; return o; }

    int run(const std::vector<uint8_t>&, int64_t page_pixels, int64_t max_pages, DocPages* out,
            DocError* e, int64_t* n_pages, std::string* why) override {
        asked.push_back(page_pixels);
        if (fail != DocError::None) { *e = fail; *why = "fake refusal"; return RAD_E_INVAL; }
        if ((int64_t)pages.size() > max_pages) {
            *e = DocError::TooManyPages;
            *n_pages = (int64_t)pages.size();
            return RAD_E_INVAL;
        }
        for (DocPage p : pages) {
            if (page_pixels == 0) { p.png.clear(); p.w = p.h = 0; }
            out->push_back(std::move(p));
        }
        return RAD_OK;
    }
};

DocPage page(const std::string& text, const std::string& png) {
    DocPage p;
    p.text = text;
    p.w = p.h = 32;
    p.png.assign(png.begin(), png.end());
    return p;
}

json file_part(const std::string& name, const std::string& data, const char* detail = nullptr) {
    json f = { { "file_data", data } };
    if (!name.empty()) f["filename"] = name;
    json p = { { "type", "file" }, { "file", f } };
    if (detail) p["detail"] = detail;
    return p;
}

std::string body_of(const json& parts) {
    return json{ { "messages", json::array({ json{ { "role", "user" }, { "content", parts } } }) } }.dump();
}

/* A request through the chat parser with `reader` and, unless `vision` is false, a picture model. */
struct Run {
    Fixture f;
    FakeMultimodal mm;
    OaiRequest r;
    ApiError e;
    int rc = 0;
    Run(DocReader* reader, const json& parts, bool vision = true) {
        OaiDeps d = f.odeps();
        d.docs = reader;
        OaiLimits lim = f.limits();
        if (vision) {
            d.mm = &mm;
            lim.allow_image = true;
        }
        rc = parse_chat_request(body_of(parts), d, lim, &r, &e);
    }
    const std::string& prompt() const { return f.tmpl.last_prompt; }
};

}  // namespace

/* Each page becomes its header, its picture where a picture part would go, and its text, in page
 * order; the pictures reach the processor in that order, and a page with no text says so. The
 * picture is drawn to the default budget, 1568 tokens of the processor's grid. */
TEST(a_pdf_becomes_each_pages_header_picture_and_text) {
    FakeReader rd;
    rd.pages = { page("Alpha", "PNG1"), page("", "PNG2") };
    Run t(&rd, json::array({ json{ { "type", "text" }, { "text", "Read this" } },
                             file_part("a.pdf", "data:application/pdf;base64," + b64(kPdf)) }));
    REQUIRE(t.rc == RAD_OK);
    CHECK_EQ(t.prompt(), std::string("<user>Read this"
                                     "--- a.pdf, page 1 of 2 ---\n<__media__>Alpha"
                                     "--- a.pdf, page 2 of 2 ---\n<__media__>(no text on this page)"
                                     "<assistant>"));
    REQUIRE(t.mm.got.size() == 2);
    CHECK(t.mm.got[0].first == MediaKind::Image);
    CHECK(t.mm.got[0].second == std::vector<uint8_t>({ 'P', 'N', 'G', '1' }));
    CHECK(t.mm.got[1].second == std::vector<uint8_t>({ 'P', 'N', 'G', '2' }));
    REQUIRE(rd.asked.size() == 1);
    CHECK_EQ(rd.asked[0], (int64_t)1568 * 784);
}

/* A model with no vision, or --document-layers text, reads each page's header and text and no
 * picture is drawn; --document-layers image sends the pictures alone. */
TEST(the_layers_choose_picture_text_or_both) {
    {
        FakeReader rd;
        rd.pages = { page("Alpha", "PNG1"), page("", "PNG2") };
        Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf)) }), /*vision=*/false);
        REQUIRE(t.rc == RAD_OK);
        CHECK_EQ(t.prompt(), std::string("<user>--- a.pdf, page 1 of 2 ---\nAlpha"
                                         "--- a.pdf, page 2 of 2 ---\n(no text on this page, and no "
                                         "picture of it was sent)<assistant>"));
        CHECK(t.mm.got.empty());
        CHECK_EQ(rd.asked.at(0), (int64_t)0);
    }
    {
        DocOptions o;
        o.layers = DocOptions::Layers::Text;
        FakeReader rd(o);
        rd.pages = { page("Alpha", "PNG1") };
        Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf)) }));
        REQUIRE(t.rc == RAD_OK);
        CHECK_EQ(t.prompt(), std::string("<user>--- a.pdf, page 1 of 1 ---\nAlpha<assistant>"));
        CHECK(t.mm.got.empty());
    }
    {
        DocOptions o;
        o.layers = DocOptions::Layers::Image;
        FakeReader rd(o);
        rd.pages = { page("Alpha", "PNG1") };
        Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf)) }));
        REQUIRE(t.rc == RAD_OK);
        CHECK_EQ(t.prompt(), std::string("<user>--- a.pdf, page 1 of 1 ---\n<__media__><assistant>"));
        CHECK_EQ(t.mm.got.size(), (size_t)1);
    }
}

/* `detail` sets the budget a page's picture is drawn to: low 512 tokens, high twice the default. */
TEST(detail_sets_the_picture_budget) {
    const std::pair<const char*, int64_t> cases[] = { { "low", 512 }, { "auto", 1568 }, { "high", 3136 } };
    for (auto [detail, want] : cases) {
        FakeReader rd;
        rd.pages = { page("x", "PNG") };
        Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf), detail) }));
        REQUIRE(t.rc == RAD_OK);
        CHECK_EQ(rd.asked.at(0), want * 784);
    }
    FakeReader rd;
    Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf), "max") }));
    CHECK_EQ(t.rc, (int)RAD_E_INVAL);
    CHECK_EQ(t.e.param, std::string("messages[].content[].detail"));
}

/* A text file is one text part under its name, whether its type is declared or only its name says
 * so; a file that is neither text nor a PDF is refused by its type. */
TEST(a_text_file_is_read_and_other_files_are_refused_by_type) {
    FakeReader rd;
    {
        Run t(&rd, json::array({ file_part("notes.md", b64("# Notes\nline")),
                                 file_part("", "data:text/csv;base64," + b64("a,b\n1,2")) }));
        REQUIRE(t.rc == RAD_OK);
        CHECK_EQ(t.prompt(), std::string("<user>--- notes.md ---\n# Notes\nline"
                                         "--- document 2 ---\na,b\n1,2<assistant>"));
    }
    {
        Run t(&rd, json::array({ file_part("x.png", "data:image/png;base64," + b64("\x89PNG\r\n")) }));
        CHECK_EQ(t.rc, (int)RAD_E_UNSUPPORTED);
        CHECK(t.e.message.find("\"image/png\"") != std::string::npos);
    }
    {   /* Text that is not UTF-8 is not served as text. */
        Run t(&rd, json::array({ file_part("x.txt", b64(std::string("ok\xff\xfe", 4))) }));
        CHECK_EQ(t.rc, (int)RAD_E_UNSUPPORTED);
    }
    CHECK(rd.asked.empty());
}

/* What the server cannot serve is refused by name: files with --documents off, a Files-API id, a
 * URL, a part with no data, and a reader's failure. */
TEST(what_cannot_be_read_is_refused_by_name) {
    {
        Run t(nullptr, json::array({ file_part("a.pdf", b64(kPdf)) }));
        CHECK_EQ(t.rc, (int)RAD_E_UNSUPPORTED);
        CHECK(t.e.message.find("--documents") != std::string::npos);
    }
    FakeReader rd;
    {
        Run t(&rd, json::array({ json{ { "type", "file" }, { "file", { { "file_id", "file-1" } } } } }));
        CHECK_EQ(t.rc, (int)RAD_E_UNSUPPORTED);
        CHECK_EQ(t.e.param, std::string("messages[].content[].file.file_id"));
    }
    {
        Run t(&rd, json::array({ json{ { "type", "file" },
                                       { "file", { { "file_url", "https://example.com/a.pdf" } } } } }));
        CHECK_EQ(t.rc, (int)RAD_E_UNSUPPORTED);
        CHECK_EQ(t.e.param, std::string("messages[].content[].file.file_url"));
    }
    {
        Run t(&rd, json::array({ json{ { "type", "file" }, { "file", { { "filename", "a.pdf" } } } } }));
        CHECK_EQ(t.rc, (int)RAD_E_INVAL);
        CHECK_EQ(t.e.param, std::string("messages[].content[].file.file_data"));
    }
    {
        rd.fail = DocError::Password;
        Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf)) }));
        CHECK_EQ(t.rc, (int)RAD_E_INVAL);
        CHECK_EQ(t.e.status, 400);
        CHECK(t.e.message.find("fake refusal") != std::string::npos);
    }
}

/* --document-max-pages bounds a request's files together, and the refusal says what took it. */
TEST(the_page_limit_counts_every_file_in_the_request) {
    DocOptions o;
    o.max_pages = 3;
    FakeReader rd(o);
    rd.pages = { page("1", "P"), page("2", "P") };
    {
        Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf)) }));
        CHECK_EQ(t.rc, (int)RAD_OK);
    }
    Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf)), file_part("b.pdf", b64(kPdf + " ")) }));
    CHECK_EQ(t.rc, (int)RAD_E_INVAL);
    CHECK(t.e.message.find("--document-max-pages") != std::string::npos);
    CHECK(t.e.message.find("earlier files took 2") != std::string::npos);
}

/* A chat client sends the whole conversation every turn: the same file at the same budget is read
 * once, and at another budget read again. A cache of 0 reads every time. */
TEST(a_file_sent_again_is_read_once) {
    FakeReader rd;
    rd.pages = { page("x", "PNG") };
    const json part = file_part("a.pdf", b64(kPdf));
    { Run t(&rd, json::array({ part })); CHECK_EQ(t.rc, (int)RAD_OK); }
    { Run t(&rd, json::array({ part })); CHECK_EQ(t.rc, (int)RAD_OK); }
    CHECK_EQ(rd.runs(), (int64_t)1);
    CHECK_EQ(rd.hits(), (int64_t)1);
    { Run t(&rd, json::array({ file_part("a.pdf", b64(kPdf), "low") })); CHECK_EQ(t.rc, (int)RAD_OK); }
    CHECK_EQ(rd.runs(), (int64_t)2);

    DocOptions o;
    o.cache_bytes = 0;
    FakeReader none(o);
    none.pages = rd.pages;
    { Run t(&none, json::array({ part })); CHECK_EQ(t.rc, (int)RAD_OK); }
    { Run t(&none, json::array({ part })); CHECK_EQ(t.rc, (int)RAD_OK); }
    CHECK_EQ(none.runs(), (int64_t)2);
}

/* A file's text never stands for a picture: the media marker spelled in it is dropped, so the
 * request is served rather than refused for spelling it. */
TEST(a_files_text_cannot_spell_the_media_marker) {
    FakeReader rd;
    rd.pages = { page("a<__media__>b", "PNG") };
    Run t(&rd, json::array({ file_part("a<__media__>.pdf", b64(kPdf)) }));
    REQUIRE(t.rc == RAD_OK);
    CHECK_EQ(t.prompt(), std::string("<user>--- a.pdf, page 1 of 1 ---\n<__media__>ab<assistant>"));
    CHECK_EQ(t.mm.got.size(), (size_t)1);
}

/* The Responses API's input_file reaches the chat path as it is; Anthropic's document block
 * becomes a file part after its context, a text source an inline text file, and a content source
 * its own blocks. URL sources and citations are refused. */
TEST(the_responses_and_anthropic_file_shapes_become_the_chat_ones) {
    OaiLimits lim;
    std::string chat, echo, label;
    ApiError e;
    CHECK_OK(responses_to_chat(R"({"input":[{"role":"user","content":[
        {"type":"input_file","filename":"a.pdf","file_data":"data:application/pdf;base64,QQ=="}]}]})",
                               lim, &chat, &echo, &e));
    json c = json::parse(chat);
    json p = c["messages"][0]["content"][0];
    CHECK_EQ(p.value("type", ""), std::string("input_file"));
    CHECK_EQ(p.value("filename", ""), std::string("a.pdf"));

    CHECK_OK(anthropic_to_chat(R"({"max_tokens":8,"messages":[{"role":"user","content":[
        {"type":"document","title":"a.pdf","context":"from the board",
         "source":{"type":"base64","media_type":"application/pdf","data":"QQ=="}},
        {"type":"document","source":{"type":"text","media_type":"text/plain","data":"hello"}},
        {"type":"document","source":{"type":"content","content":[{"type":"text","text":"chunk"}]}}
        ]}]})", lim, &chat, &label, &e));
    c = json::parse(chat);
    const json parts = c["messages"][0]["content"];
    REQUIRE(parts.size() == 4);
    CHECK_EQ(parts[0].value("text", ""), std::string("from the board"));
    CHECK_EQ(parts[1].value("type", ""), std::string("file"));
    CHECK_EQ(parts[1]["file"].value("filename", ""), std::string("a.pdf"));
    CHECK_EQ(parts[1]["file"].value("file_data", ""), std::string("data:application/pdf;base64,QQ=="));
    CHECK_EQ(parts[2]["file"].value("text", ""), std::string("hello"));
    CHECK_EQ(parts[3].value("text", ""), std::string("chunk"));

    CHECK(anthropic_to_chat(R"({"max_tokens":8,"messages":[{"role":"user","content":[
        {"type":"document","source":{"type":"url","url":"https://example.com/a.pdf"}}]}]})",
                            lim, &chat, &label, &e) < 0);
    CHECK_EQ(e.param, std::string("messages[].content[].source.type"));
    CHECK(anthropic_to_chat(R"({"max_tokens":8,"messages":[{"role":"user","content":[
        {"type":"document","citations":{"enabled":true},
         "source":{"type":"base64","media_type":"application/pdf","data":"QQ=="}}]}]})",
                            lim, &chat, &label, &e) < 0);
    CHECK_EQ(e.param, std::string("messages[].content[].citations"));
}

/* ================================================================== the real rad-pdf */

#ifdef RAD_PDF_EXE
namespace {

/* A PDF of the given page contents: Helvetica as F1, US Letter unless `page_keys` says otherwise,
 * `extra` objects and `trailer` keys appended (an /Encrypt dictionary). Offsets are exact. */
std::string make_pdf(const std::vector<std::string>& contents, const std::string& page_keys = "",
                     const std::vector<std::string>& extra = {}, const std::string& trailer = "",
                     const std::string& box = "0 0 612 792") {
    std::vector<std::string> objs;
    std::string kids;
    for (size_t i = 0; i < contents.size(); ++i) kids += std::to_string(4 + 2 * i) + " 0 R ";
    objs.push_back("<< /Type /Catalog /Pages 2 0 R >>");
    objs.push_back("<< /Type /Pages /Kids [" + kids + "] /Count " + std::to_string(contents.size()) + " >>");
    objs.push_back("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    for (size_t i = 0; i < contents.size(); ++i) {
        objs.push_back("<< /Type /Page /Parent 2 0 R /MediaBox [" + box + "] /Resources << /Font << "
                       "/F1 3 0 R >> >> /Contents " + std::to_string(5 + 2 * i) + " 0 R " +
                       page_keys + " >>");
        objs.push_back("<< /Length " + std::to_string(contents[i].size()) + " >>\nstream\n" +
                       contents[i] + "\nendstream");
    }
    for (const std::string& x : extra) objs.push_back(x);
    std::string s = "%PDF-1.4\n";
    std::vector<size_t> at;
    for (size_t i = 0; i < objs.size(); ++i) {
        at.push_back(s.size());
        s += std::to_string(i + 1) + " 0 obj\n" + objs[i] + "\nendobj\n";
    }
    const size_t xref = s.size();
    s += "xref\n0 " + std::to_string(objs.size() + 1) + "\n0000000000 65535 f \n";
    for (size_t o : at) {
        char line[24];
        std::snprintf(line, sizeof line, "%010zu 00000 n \n", o);
        s += line;
    }
    s += "trailer\n<< /Size " + std::to_string(objs.size() + 1) + " /Root 1 0 R " + trailer +
         " >>\nstartxref\n" + std::to_string(xref) + "\n%%EOF\n";
    return s;
}

std::string text_page(const std::string& t) { return "BT /F1 24 Tf 72 700 Td (" + t + ") Tj ET"; }

DocOptions real_options() {
    DocOptions o;
    o.enabled = true;
    o.reader = RAD_PDF_EXE;
    o.step = 32;
    o.token_pixels = 1024;
    o.min_pixels = 65536;
    o.max_pixels = 16777216;
    o.timeout_s = 30;
    return o;
}

struct Read {
    std::shared_ptr<const DocPages> pages;
    DocError e = DocError::None;
    int64_t n = 0;
    std::string why;
    int rc = 0;
    Read(DocReader& r, const std::string& pdf, int64_t page_pixels, int64_t max_pages = 100) {
        rc = r.read(std::vector<uint8_t>(pdf.begin(), pdf.end()), page_pixels, max_pages, &pages,
                    &e, &n, &why);
        if (rc != RAD_OK) std::fprintf(stderr, "    rad-pdf: %s\n", why.c_str());
    }
};

}  // namespace

/* A page's text comes out as written and its picture inside the budget, on the grid, upright; a
 * blank page has no text; a sideways page is drawn sideways. */
TEST(rad_pdf_reads_text_and_draws_each_page_on_the_grid) {
    DocReader r(real_options());
    REQUIRE(r.available());
    const int64_t px = 1568 * 1024;
    Read a(r, make_pdf({ text_page("Hello PDF"), "" }), px);
    REQUIRE(a.rc == RAD_OK);
    REQUIRE(a.pages->size() == 2);
    const DocPage& p = (*a.pages)[0];
    CHECK_EQ(p.text, std::string("Hello PDF"));
    CHECK(p.w > 0 && p.h > p.w);
    CHECK(p.w % 32 == 0 && p.h % 32 == 0);
    CHECK((int64_t)p.w * p.h <= px);
    CHECK((int64_t)p.w * p.h > px * 3 / 4);
    REQUIRE(p.png.size() > 8);
    CHECK(std::string(p.png.begin(), p.png.begin() + 4) == "\x89PNG");
    CHECK((*a.pages)[1].text.empty());

    Read text_only(r, make_pdf({ text_page("Hello PDF") }), 0);
    REQUIRE(text_only.rc == RAD_OK);
    CHECK((*text_only.pages)[0].png.empty());
    CHECK_EQ((*text_only.pages)[0].text, std::string("Hello PDF"));

    Read turned(r, make_pdf({ text_page("Side") }, "/Rotate 90"), px);
    REQUIRE(turned.rc == RAD_OK);
    CHECK((*turned.pages)[0].w > (*turned.pages)[0].h);

    /* A sliver of a page: the short side rounds up to one step and the long side gives way, so
     * the picture stays inside the budget. */
    Read sliver(r, make_pdf({ "" }, "", {}, "", "0 0 1 3000"), px);
    REQUIRE(sliver.rc == RAD_OK);
    const DocPage& s = (*sliver.pages)[0];
    CHECK_EQ(s.w, 32);
    CHECK(s.h % 32 == 0 && (int64_t)s.w * s.h <= px && (int64_t)s.w * s.h > px - 32 * 32);
}

/* A document past the page limit, a file that is not a PDF, and a locked one fail with their own
 * errors, and the server goes on reading the next file. */
TEST(rad_pdf_refuses_what_it_cannot_read_and_the_next_read_works) {
    DocReader r(real_options());
    REQUIRE(r.available());
    Read many(r, make_pdf({ text_page("1"), text_page("2"), text_page("3") }), 0, 2);
    CHECK(many.rc != RAD_OK);
    CHECK(many.e == DocError::TooManyPages);
    CHECK_EQ(many.n, (int64_t)3);

    Read junk(r, "%PDF-1.4\nthis is not a PDF at all", 0);
    CHECK(junk.rc != RAD_OK);
    CHECK(junk.e == DocError::Format);

    /* The standard handler with a user password nobody knows. */
    const std::string enc = "<< /Filter /Standard /V 1 /R 2 /O <" + std::string(64, 'A') +
                            "> /U <" + std::string(64, 'B') + "> /P -4 >>";
    Read locked(r, make_pdf({ text_page("secret") }, "", { enc },
                            "/Encrypt 6 0 R /ID [<00112233445566778899AABBCCDDEEFF> "
                            "<00112233445566778899AABBCCDDEEFF>]"), 0);
    CHECK(locked.rc != RAD_OK);
    CHECK(locked.e == DocError::Password);

    Read after(r, make_pdf({ text_page("still here") }), 0);
    REQUIRE(after.rc == RAD_OK);
    CHECK_EQ((*after.pages)[0].text, std::string("still here"));
}
#endif

RAD_TEST_MAIN()
