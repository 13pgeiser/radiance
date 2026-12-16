/* ckpt_store_test.cpp -- unit tests for CheckpointStore (pinned host RAM mode). */
#include "rad_test.h"

#include "mem/ckpt_store.h"

namespace {

using namespace rad;

TEST(memory_mode_preserves_host_arena_allocator_semantics) {
    CheckpointStore store;
    REQUIRE_EQ(store.open(1024, 1024 * 4), RAD_OK);
    CHECK(store.enabled());
    CHECK_EQ(store.slot_bytes(), 1024ll);
    CHECK_EQ(store.capacity(), 4ll);
    CHECK_EQ(store.cap_bytes(), 4096ll);
    CHECK_EQ(store.pinned_bytes(), 4096ll);
    CHECK_EQ(store.used_slots(), 0ll);
    CHECK_EQ(store.free_slots(), 4ll);

    int32_t s0 = store.alloc();
    int32_t s1 = store.alloc();
    CHECK(s0 >= 0 && s1 >= 0 && s0 != s1);
    CHECK(store.in_use(s0));
    CHECK(store.in_use(s1));
    CHECK(store.at(s0) != nullptr);
    CHECK(store.at(s1) != nullptr);
    CHECK_EQ(store.used_slots(), 2ll);

    store.free(s0);
    store.free(s0);  /* idempotent double-free */
    CHECK(!store.in_use(s0));
    CHECK_EQ(store.used_slots(), 1ll);

    store.close();
    CHECK(!store.enabled());
}

}  /* namespace */

RAD_TEST_MAIN()
