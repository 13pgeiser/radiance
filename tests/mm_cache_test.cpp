/* mm_cache_test.cpp -- the encoder's output by content and prepared media by its bytes
 * (core/mm/cache.h), and the media bridge's memo over them (core/server/adapters.h).
 *
 * What is checked is what would serve one picture's rows for another, or keep a buffer nobody can
 * reach: a key that tells apart every encoder input, a budget that holds, and a memo that answers
 * only while the rows are there and only a caller that reads rows.
 */
#include "rad_test.h"
#include "rad_builder.h"
#include "mm/cache.h"
#include "mm/imaging.h"
#include "mm/media.h"
#include "mm/processor.h"
#include "server/adapters.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

namespace {

/* A picture whose encoder input is one segment of `rows` rows, content key `key`. */
std::shared_ptr<mm::Item> picture(uint64_t key, int32_t rows) {
    auto it = std::make_shared<mm::Item>();
    it->n_seg = 1;
    it->seg_rows = rows;
    it->key_hi = key;
    it->key_lo = ~key;
    it->expand.assign((size_t)rows + 2, 9);
    return it;
}

/* What the engine leaves after a pass: rows of `width` written, the patches dropped. */
void encode(mm::Item& it, int64_t width, uint16_t fill) {
    it.embd = mm::Rows::alloc(it.n_rows() * width);
    for (uint16_t& x : it.embd) x = fill;
    it.encoded = true;
    it.pixels.clear();
}

/* The Qwen3.8 processor configuration, as a converted container states it (mm_test.cpp's). */
mm::VisionConfig qwen_cfg() {
    mm::VisionConfig c;
    c.patch = 16;
    c.temporal = 2;
    c.merge = 2;
    c.image_min_pixels = 65536;
    c.image_max_pixels = 16777216;
    c.video_min_pixels = 4096;
    c.video_max_pixels = 25165824;
    c.tok_image = 248056;
    c.tok_video = 248057;
    c.tok_start = 248053;
    c.tok_end = 248054;
    c.max_patches = 16384;
    return c;
}

}  /* namespace */

/* Rows are found while some item holds them, so two live requests with one picture run the tower
 * once; with no budget nothing outlives its items. */
TEST(rows_are_shared_while_an_item_holds_them) {
    mm::MediaCache c(4, 0, 0);
    CHECK(!c.retains());
    auto a = picture(1, 10);
    encode(*a, 4, 7);
    c.publish(*a);
    auto b = picture(1, 10);
    CHECK(c.attach(*b));
    CHECK(b->encoded);
    CHECK(b->embd.data() == a->embd.data());
    CHECK_EQ((int)b->embd.size(), 40);
    auto other = picture(2, 10);
    CHECK(!c.attach(*other));
    CHECK(!other->encoded);
    a.reset();
    b.reset();
    auto again = picture(1, 10);
    CHECK(!c.attach(*again));
    CHECK_EQ(c.stats().kept_bytes, 0);
    CHECK_EQ(c.stats().attached, 1);
}

/* The content key covers patches, grid, tiling and kind; the rest of what a pass stages from an
 * item (the patch order, an audio clip's real and staged frames, the separators) and the row width
 * are told apart too, so no item gets rows its own encoder input would not have made. */
TEST(a_rows_key_tells_apart_what_the_content_key_leaves_out) {
    mm::MediaCache c(4, 4, 0);
    auto a = picture(5, 10);
    encode(*a, 4, 1);
    c.publish(*a);
    auto raster = picture(5, 10);
    raster->patch_raster = true;
    CHECK(!c.attach(*raster));
    auto clip = picture(5, 10);
    clip->kind = mm::Kind::Audio;
    CHECK(!c.attach(*clip));
    auto short_clip = picture(5, 10);
    short_clip->valid = 3;
    CHECK(!c.attach(*short_clip));
    auto chunked = picture(5, 10);
    chunked->chunk_staged = 8;
    chunked->chunk_read = 6;
    CHECK(!c.attach(*chunked));
    CHECK(mm::rows_key(*a) == mm::rows_key(*picture(5, 10)));
    /* Rows of another width are not a match: an item of this cache's 8-wide encoder needs 80. */
    mm::MediaCache wide(8, 0, 0);
    wide.publish(*a);
    auto w = picture(5, 10);
    CHECK(!wide.attach(*w));
}

/* With a budget, rows outlive their items, least recently used first out; a buffer over the
 * whole budget is not kept at all, rather than emptying the cache and then leaving itself. */
TEST(kept_rows_outlive_their_items_and_the_oldest_leave_first) {
    /* 1000 rows of 4 is 8000 bytes, so 20000 holds two and their bookkeeping. */
    mm::MediaCache c(4, 0, 20000);
    CHECK(c.retains());
    {
        auto a = picture(1, 1000), b = picture(2, 1000);
        encode(*a, 4, 1);
        encode(*b, 4, 2);
        c.publish(*a);
        c.publish(*b);
    }
    CHECK_EQ(c.stats().kept_rows, 2);
    auto a2 = picture(1, 1000);
    REQUIRE(c.attach(*a2));                         /* touches 1: 2 is now the oldest */
    CHECK_EQ((int)a2->embd[17], 1);
    {
        auto d = picture(3, 1000);
        encode(*d, 4, 3);
        c.publish(*d);
    }
    CHECK_EQ(c.stats().kept_rows, 2);
    CHECK(!c.attach(*picture(2, 1000)));
    auto d2 = picture(3, 1000);
    CHECK(c.attach(*d2));
    CHECK_EQ((int)d2->embd[0], 3);
    CHECK(c.stats().kept_bytes <= 20000);
    {
        auto big = picture(4, 4000);                /* 32000 bytes */
        encode(*big, 4, 4);
        c.publish(*big);
    }
    CHECK(!c.attach(*picture(4, 4000)));
    CHECK_EQ(c.stats().kept_rows, 2);
}

/* What an encoder call does with the queue it took: an encoded item is skipped, one only the queue
 * holds (its request ended while it waited) is dropped, one whose rows exist takes them, and of the
 * rest the first of each key leads and its twins follow it. An item that differs in anything the
 * pass stages is no twin. */
TEST(a_call_makes_twins_follow_one_leader_and_drops_what_only_the_queue_holds) {
    mm::MediaCache c(4, 0, 0);
    auto held = picture(9, 10);
    encode(*held, 4, 3);
    c.publish(*held);
    auto done = picture(8, 10);
    encode(*done, 4, 2);
    auto gone = picture(1, 10);
    auto a = picture(2, 10), twin = picture(2, 10), takes = picture(9, 10), b = picture(3, 10),
         b_twin = picture(3, 10), other = picture(2, 11);
    b->n_seg = b_twin->n_seg = 2;
    std::vector<std::shared_ptr<mm::Item>> q = { done, gone, a, twin, takes, b, b_twin, other };
    gone.reset();

    mm::EncodeGroups g;
    mm::group_encodes(&q, &c, &g);
    CHECK(q.empty());
    CHECK_EQ(g.dropped, 1);
    CHECK_EQ(g.shared, 1);
    CHECK(takes->encoded);
    CHECK(takes->embd.data() == held->embd.data());
    REQUIRE_EQ(g.lead.size(), (size_t)3);
    CHECK(g.lead[0] == a);
    CHECK(g.lead[1] == b);
    CHECK(g.lead[2] == other);
    REQUIRE_EQ(g.follow.size(), (size_t)2);
    CHECK(g.follow[0].first == twin);
    CHECK_EQ(g.follow[0].second, (size_t)0);
    CHECK(g.follow[1].first == b_twin);
    CHECK_EQ(g.follow[1].second, (size_t)1);

    /* The passes: a and `other` are done, b has one of its two segments left. */
    for (mm::Item* it : { a.get(), other.get() }) {
        it->embd = mm::Rows::alloc(it->n_rows() * 4);
        for (uint16_t& x : it->embd) x = (uint16_t)(5 + it->seg_rows);
        it->enc_next = it->n_seg;
        it->pixels.assign(8, 1);
    }
    b->enc_next = 1;
    std::vector<std::shared_ptr<mm::Item>> left;
    CHECK_EQ(mm::settle_encodes(&g, &c, &left), 1);
    CHECK(a->encoded && other->encoded);
    CHECK(a->pixels.empty());
    CHECK(twin->encoded);
    CHECK(twin->embd.data() == a->embd.data());
    CHECK(!b->encoded && !b_twin->encoded);
    REQUIRE_EQ(left.size(), (size_t)2);
    CHECK(left[0] == b);                            /* the leader ahead of its twin, as queued */
    CHECK(left[1] == b_twin);
    CHECK_EQ(c.stats().followed, 1);
    /* What a finished leader made is published: the next item of its key takes it. */
    auto later = picture(2, 10);
    CHECK(c.attach(*later));
    CHECK(later->embd.data() == a->embd.data());

    /* The next call takes up b where it stopped; its twin follows it again. */
    b->enc_next = 2;
    q = left;
    left.clear();
    mm::group_encodes(&q, &c, &g);
    REQUIRE_EQ(g.lead.size(), (size_t)1);
    CHECK(g.lead[0] == b);
    CHECK_EQ(g.follow.size(), (size_t)1);
    b->embd = mm::Rows::alloc(b->n_rows() * 4);
    CHECK_EQ(mm::settle_encodes(&g, &c, &left), 1);
    CHECK(left.empty());
    CHECK(b->encoded && b_twin->encoded);
    CHECK(b_twin->embd.data() == b->embd.data());
}

/* The memo serves a processing call again only while the rows of what it made are kept, as a
 * fresh item: encoded, sharing the rows, without patches, its per-request flags clear. */
TEST(the_prepared_memo_answers_while_the_rows_are_kept) {
    mm::MediaCache c(4, 0, 1 << 20);
    auto a = picture(9, 10);
    a->pixels.assign(40, 5);
    const mm::Hash128 k = mm::hash128("abc", 3, 1);
    c.remember(k, *a);
    CHECK(c.prepared(k) == nullptr);                /* not encoded yet: nothing to serve */
    a->queued = true;
    encode(*a, 4, 3);
    c.publish(*a);
    auto p = c.prepared(k);
    REQUIRE(p != nullptr);
    CHECK(p.get() != a.get());
    CHECK(p->encoded);
    CHECK(!p->queued);
    CHECK(p->pixels.empty());
    CHECK(p->embd.data() == a->embd.data());
    CHECK(p->expand == a->expand);
    CHECK(mm::rows_key(*p) == mm::rows_key(*a));
    CHECK_EQ(c.stats().prepared, 1);
    CHECK(c.prepared(mm::hash128("abd", 3, 1)) == nullptr);
    CHECK(c.prepared(mm::hash128("abc", 3, 2)) == nullptr);    /* other options, other seed */
    /* An item with no rows was encoded when it was made and needs none. */
    auto none = picture(10, 0);
    none->encoded = true;
    const mm::Hash128 kn = mm::hash128("none", 4, 1);
    c.remember(kn, *none);
    auto pn = c.prepared(kn);
    REQUIRE(pn != nullptr);
    CHECK(pn->encoded);
    /* Without a budget there is no memo: nothing would keep the rows it needs. */
    mm::MediaCache off(4, 0, 0);
    off.remember(k, *a);
    off.publish(*a);
    CHECK(off.prepared(k) == nullptr);
}

/* A picture sent again with the conversation: the bridge processes the bytes once, and the second
 * call returns an item that already has the first one's rows. Another option the processor reads
 * is another picture to it, and a caller that stages patches itself always gets patches. */
TEST(a_bridge_with_the_cache_processes_a_picture_sent_again_once) {
    if (!mm::decoder_available()) SKIP("no media decoder in this build");
    mm::Processor proc;
    auto one_token = [](const std::string&) { return std::vector<int32_t>{ 1 }; };
    REQUIRE(proc.init(qwen_cfg(), one_token) >= 0);
    std::vector<uint8_t> rgb(64 * 48 * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (uint8_t)((i * 2654435761u) >> 13);
    std::vector<uint8_t> png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(rgb.data(), 64, 48, 3, "png", 0, &png, &why), RAD_OK);

    mm::MediaCache cache(8, 0, (int64_t)64 << 20);
    server::MultimodalBridge br(&proc, RAD_MM_IMAGE, &cache);
    server::MediaOpts o;
    o.encoded_ok = true;
    std::shared_ptr<mm::Item> a, b, c, d;
    REQUIRE_EQ(br.prepare(server::MediaKind::Image, png, o, &a, &why), RAD_OK);
    REQUIRE(a != nullptr);
    CHECK(!a->encoded);
    CHECK(!a->pixels.empty());
    /* Before it is encoded a resend is processed again. */
    REQUIRE_EQ(br.prepare(server::MediaKind::Image, png, o, &b, &why), RAD_OK);
    CHECK(!b->encoded);
    CHECK(mm::rows_key(*b) == mm::rows_key(*a));
    encode(*a, 8, 11);
    cache.publish(*a);

    REQUIRE_EQ(br.prepare(server::MediaKind::Image, png, o, &b, &why), RAD_OK);
    CHECK(b->encoded);
    CHECK(b->embd.data() == a->embd.data());
    CHECK(b->expand == a->expand);
    CHECK(b->pixels.empty());
    CHECK_EQ(cache.stats().prepared, 1);

    server::MediaOpts several = o;
    several.several_pictures = true;
    REQUIRE_EQ(br.prepare(server::MediaKind::Image, png, several, &c, &why), RAD_OK);
    CHECK(!c->pixels.empty());
    server::MediaOpts stager;
    REQUIRE_EQ(br.prepare(server::MediaKind::Image, png, stager, &d, &why), RAD_OK);
    CHECK(!d->encoded);
    CHECK(!d->pixels.empty());
    CHECK_EQ(cache.stats().prepared, 1);
}

RAD_TEST_MAIN()
