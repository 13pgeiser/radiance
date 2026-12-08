/* rad-pdf -- reads one PDF for the server's document parts (core/server/documents.h).
 *
 * The server starts one per document and talks to it over pipes: the PDF on stdin, its pages on
 * stdout. It runs apart from the server for two reasons. PDF parsing is the classic memory-safety
 * hazard (Chromium runs this same library only in sandboxed child processes), so a crash or a hang
 * here must fail one request and nothing else. And pdfium is not thread-safe ("None of the PDFium
 * APIs are thread-safe", fpdfview.h), so one process a document is also what lets several
 * documents be read at once.
 *
 *   rad-pdf --max-pages N [--page-pixels P --step S --min-pixels A --max-pixels B]
 *           [--max-mem-mib M] [--max-cpu-s C]
 *
 * Each page's text, and with --page-pixels a picture of it: the page drawn white-backed, with its
 * annotations and filled-in form fields, at the size whose area is at most P pixels and whose sides
 * are multiples of S, its aspect kept (then raised to A pixels if smaller; B caps it), so a vision
 * processor that sizes pictures the same way leaves it as drawn.
 *
 * Output on success (exit 0), every integer a little-endian u32:
 *   "RADPDF1\n", n_pages, then per page: text_len, text (UTF-8), w, h, w*h*3 bytes of RGB
 *   (w = h = 0 without --page-pixels).
 * On failure a nonzero exit and one line on stderr:
 *   2 password        the document needs a password
 *   3 security        its encryption is a scheme pdfium does not read
 *   4 format <why>    not a PDF, or damaged past reading
 *   5 pages <n>       it has n pages, more than --max-pages
 *   6 page <i> <why>  page i (1-based) could not be read
 *   1 <why>           usage, memory or I/O
 */
#include <fpdf_formfill.h>
#include <fpdf_text.h>
#include <fpdfview.h>

#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(int code, const std::string& why) {
    std::fprintf(stderr, "%s\n", why.c_str());
    std::fflush(stderr);
    std::_Exit(code);
}

void put_u32(std::string* out, uint32_t v) {
    const char b[4] = { (char)(v & 0xff), (char)((v >> 8) & 0xff), (char)((v >> 16) & 0xff),
                        (char)((v >> 24) & 0xff) };
    out->append(b, 4);
}

void write_all(const void* p, size_t n) {
    const char* c = (const char*)p;
    while (n > 0) {
        const ssize_t w = ::write(1, c, n);
        if (w < 0) die(1, "write failed");   // the server went away; nothing to tell it
        c += w;
        n -= (size_t)w;
    }
}

void utf8(std::string* s, uint32_t cp) {
    if (cp < 0x80) {
        s->push_back((char)cp);
    } else if (cp < 0x800) {
        s->push_back((char)(0xc0 | (cp >> 6)));
        s->push_back((char)(0x80 | (cp & 0x3f)));
    } else if (cp < 0x10000) {
        s->push_back((char)(0xe0 | (cp >> 12)));
        s->push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        s->push_back((char)(0x80 | (cp & 0x3f)));
    } else {
        s->push_back((char)(0xf0 | (cp >> 18)));
        s->push_back((char)(0x80 | ((cp >> 12) & 0x3f)));
        s->push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        s->push_back((char)(0x80 | (cp & 0x3f)));
    }
}

/* A page's text as code points, without what reads as noise to a model: pdfium's generated CR of
 * each CRLF, control characters but newline and tab, unmapped characters (0), noncharacters and
 * lone surrogates. A line-end hyphen stays a hyphen: no de-hyphenation, the picture shows layout. */
std::string page_text(FPDF_TEXTPAGE tp) {
    std::string raw;
    const int n = FPDFText_CountChars(tp);
    for (int i = 0; i < n; ++i) {
        uint32_t u = FPDFText_GetUnicode(tp, i);
        if (u >= 0xd800 && u <= 0xdbff && i + 1 < n) {   // a pair split across two indices
            const uint32_t lo = FPDFText_GetUnicode(tp, i + 1);
            if (lo >= 0xdc00 && lo <= 0xdfff) {
                u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00);
                ++i;
            }
        }
        if (FPDFText_IsHyphen(tp, i) == 1) u = '-';
        if (u == 0 || u == '\r' || (u >= 0xd800 && u <= 0xdfff) || u == 0xfffe || u == 0xffff ||
            u > 0x10ffff)
            continue;
        if (u < 0x20 && u != '\n' && u != '\t') continue;
        if (u >= 0x7f && u < 0xa0) continue;
        utf8(&raw, u);
    }
    /* Trailing blanks off each line, at most one empty line in a row, none at either end. */
    std::string out;
    size_t pos = 0;
    int empties = 0;
    while (pos <= raw.size()) {
        size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) nl = raw.size();
        std::string line = raw.substr(pos, nl - pos);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty()) {
            if (!out.empty() && ++empties == 1) out += '\n';
        } else {
            empties = 0;
            out += line;
            out += '\n';
        }
        pos = nl + 1;
    }
    while (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

/* The picture's sides: area at most `px` (then at least `min_px`), multiples of `step`, the page's
 * aspect kept, as a smart_resize would size it. */
void picture_size(double wpt, double hpt, int64_t px, int64_t step, int64_t min_px, int64_t max_px,
                  int32_t* w, int32_t* h) {
    if (max_px > 0) px = std::min(px, max_px);
    const double beta = std::sqrt(wpt * hpt / (double)px);   // points a pixel
    int64_t ww = std::max<int64_t>(step, (int64_t)std::floor(wpt / beta / step) * step);
    int64_t hh = std::max<int64_t>(step, (int64_t)std::floor(hpt / beta / step) * step);
    /* A sliver of a page rounds its short side up to one step; the long side then gives way. */
    if (ww * hh > px) {
        if (ww > hh) ww = std::max<int64_t>(step, px / hh / step * step);
        else         hh = std::max<int64_t>(step, px / ww / step * step);
    }
    if (min_px > 0 && ww * hh < min_px) {
        const double up = std::sqrt((double)min_px / (wpt * hpt));
        ww = std::max<int64_t>(step, (int64_t)std::ceil(wpt * up / step) * step);
        hh = std::max<int64_t>(step, (int64_t)std::ceil(hpt * up / step) * step);
    }
    *w = (int32_t)ww;
    *h = (int32_t)hh;
}

int64_t arg_int(int argc, char** argv, int* i) {
    if (*i + 1 >= argc) die(1, std::string("missing value for ") + argv[*i]);
    char* end = nullptr;
    const long long v = std::strtoll(argv[++*i], &end, 10);
    if (!end || *end || v < 0) die(1, std::string("bad value for ") + argv[*i - 1]);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t max_pages = 0, page_px = 0, step = 1, min_px = 0, max_px = 0, mem_mib = 2048, cpu_s = 120;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--max-pages") max_pages = arg_int(argc, argv, &i);
        else if (a == "--page-pixels") page_px = arg_int(argc, argv, &i);
        else if (a == "--step") step = std::max<int64_t>(1, arg_int(argc, argv, &i));
        else if (a == "--min-pixels") min_px = arg_int(argc, argv, &i);
        else if (a == "--max-pixels") max_px = arg_int(argc, argv, &i);
        else if (a == "--max-mem-mib") mem_mib = arg_int(argc, argv, &i);
        else if (a == "--max-cpu-s") cpu_s = arg_int(argc, argv, &i);
        else die(1, "unknown option " + a);
    }
    if (max_pages <= 0) die(1, "--max-pages is required");

    /* The limits go on before a byte of the document is read. */
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    prctl(PR_SET_PDEATHSIG, 9 /* SIGKILL */, 0, 0, 0);
    const struct rlimit as = { (rlim_t)mem_mib << 20, (rlim_t)mem_mib << 20 };
    const struct rlimit cpu = { (rlim_t)cpu_s, (rlim_t)cpu_s };
    const struct rlimit fsize = { 0, 0 };
    if (mem_mib > 0) setrlimit(RLIMIT_AS, &as);
    if (cpu_s > 0) setrlimit(RLIMIT_CPU, &cpu);
    setrlimit(RLIMIT_FSIZE, &fsize);

    std::vector<uint8_t> pdf;
    {
        uint8_t buf[1 << 16];
        for (;;) {
            const ssize_t r = ::read(0, buf, sizeof buf);
            if (r < 0) die(1, "read failed");
            if (r == 0) break;
            pdf.insert(pdf.end(), buf, buf + r);
        }
    }

    FPDF_LIBRARY_CONFIG cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.version = 2;
    FPDF_InitLibraryWithConfig(&cfg);

    FPDF_DOCUMENT doc = FPDF_LoadMemDocument64(pdf.data(), pdf.size(), nullptr);
    if (!doc) {
        const unsigned long e = FPDF_GetLastError();
        if (e == FPDF_ERR_PASSWORD) die(2, "password");
        if (e == FPDF_ERR_SECURITY) die(3, "security");
        die(4, e == FPDF_ERR_FILE || e == FPDF_ERR_FORMAT ? "format not a PDF, or damaged past reading"
                                                          : "format unreadable (pdfium error " +
                                                                std::to_string(e) + ")");
    }
    const int n = FPDF_GetPageCount(doc);
    if (n < 0) die(4, "format no page tree");
    if (n > max_pages) die(5, "pages " + std::to_string(n));

    FPDF_FORMFILLINFO ffi;
    std::memset(&ffi, 0, sizeof ffi);
    ffi.version = 1;   // no XFA; the plain build has no JavaScript either
    FPDF_FORMHANDLE form = FPDFDOC_InitFormFillEnvironment(doc, &ffi);

    std::string out = "RADPDF1\n";
    put_u32(&out, (uint32_t)n);
    write_all(out.data(), out.size());
    std::vector<uint8_t> rgb;
    for (int i = 0; i < n; ++i) {
        FPDF_PAGE page = FPDF_LoadPage(doc, i);
        if (!page) die(6, "page " + std::to_string(i + 1) + " could not be loaded");
        if (form) FORM_OnAfterLoadPage(page, form);

        std::string text;
        if (FPDF_TEXTPAGE tp = FPDFText_LoadPage(page)) {
            text = page_text(tp);
            FPDFText_ClosePage(tp);
        }
        int32_t w = 0, h = 0;
        if (page_px > 0) {
            const double wpt = FPDF_GetPageWidthF(page), hpt = FPDF_GetPageHeightF(page);
            if (!(wpt > 0) || !(hpt > 0) || !std::isfinite(wpt) || !std::isfinite(hpt))
                die(6, "page " + std::to_string(i + 1) + " has no size");
            picture_size(wpt, hpt, page_px, step, min_px, max_px, &w, &h);
            FPDF_BITMAP bmp = FPDFBitmap_Create(w, h, 0);   // BGRx
            if (!bmp) die(1, "page " + std::to_string(i + 1) + ": no memory for a " +
                                 std::to_string(w) + "x" + std::to_string(h) + " picture");
            FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xffffffff);
            FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);
            if (form) FPDF_FFLDraw(form, bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);
            const uint8_t* src = (const uint8_t*)FPDFBitmap_GetBuffer(bmp);
            const int stride = FPDFBitmap_GetStride(bmp);
            rgb.resize((size_t)w * h * 3);
            for (int32_t y = 0; y < h; ++y) {
                const uint8_t* s = src + (size_t)y * stride;
                uint8_t* d = rgb.data() + (size_t)y * w * 3;
                for (int32_t x = 0; x < w; ++x, s += 4, d += 3) {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                }
            }
            FPDFBitmap_Destroy(bmp);
        }
        if (form) FORM_OnBeforeClosePage(page, form);
        FPDF_ClosePage(page);

        std::string head;
        put_u32(&head, (uint32_t)text.size());
        write_all(head.data(), head.size());
        write_all(text.data(), text.size());
        head.clear();
        put_u32(&head, (uint32_t)w);
        put_u32(&head, (uint32_t)h);
        write_all(head.data(), head.size());
        if (w > 0) write_all(rgb.data(), rgb.size());
    }
    if (form) FPDFDOC_ExitFormFillEnvironment(form);
    FPDF_CloseDocument(doc);
    FPDF_DestroyLibrary();
    return 0;
}
