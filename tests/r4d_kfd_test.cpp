/* r4d_kfd_test.cpp -- the KFD topology and live-queue reader (libr4d/r4d_kfd.h).
 *
 * Each case builds sysfs under a root directory, laid out as the amdkfd driver lays it out on a
 * four-R9700 box: a CPU node 0 with gpu_id 0, then one node per card with its gpu_id and a
 * properties file, and /sys/class/kfd/kfd/proc/<pid>/queues/<q>/{type,gpuid} for live queues.
 * Values are written without a trailing newline where the driver writes them that way.
 *
 *   Topology  every card by PCI address with its domain, its gpu_id and unique id, the SDMA
 *             and XGMI SDMA counts kept apart; any partial node makes it unknown
 *   Queues    by pid, a vanished process is "none", an unreadable one "unknown", never zero
 */
#include "rad_test.h"

#include "r4d_kfd.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

struct Root {
    std::string dir;
    Root() {
        std::string tmpl = radtest::tmp_path("kfd.XXXXXX");
        dir = mkdtemp(tmpl.data()) ? tmpl : "";
    }
    ~Root() {
        std::error_code ec;
        if (!dir.empty()) {
            /* Undo any chmod a case made, so the tree can be removed. */
            for (auto it = fs::recursive_directory_iterator(dir, ec);
                 !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
                ::chmod(it->path().c_str(), it->is_directory(ec) ? 0755 : 0644);
            fs::remove_all(dir, ec);
        }
    }
    void put(const std::string& rel, const std::string& text) const {
        const fs::path p = fs::path(dir) / rel.substr(1);
        fs::create_directories(p.parent_path());
        std::ofstream(p) << text;
    }
    void mkdir(const std::string& rel) const { fs::create_directories(fs::path(dir) / rel.substr(1)); }
    void rm(const std::string& rel) const {
        std::error_code ec;
        fs::remove_all(fs::path(dir) / rel.substr(1), ec);
    }
};

const char* kTopo = "/sys/class/kfd/kfd/topology/nodes/";
const char* kProc = "/sys/class/kfd/kfd/proc/";

void cpu_node(const Root& r, int n) {
    const std::string d = kTopo + std::to_string(n);
    r.put(d + "/gpu_id", "0\n");
    r.put(d + "/properties", "cpu_cores_count 32\nsimd_count 0\nlocation_id 0\ndomain 0\n"
                             "num_sdma_engines 0\nnum_sdma_xgmi_engines 0\n"
                             "num_sdma_queues_per_engine 0\nnum_cp_queues 0\n");
}

/* A gfx1201 node at bus `bus` (device 0, function 0), as this box reports it. `drop` leaves one
 * property key out. */
void gpu_node(const Root& r, int n, unsigned id, int bus, const char* unique, int domain = 0,
              const std::string& drop = "") {
    const std::string d = kTopo + std::to_string(n);
    r.put(d + "/gpu_id", std::to_string(id));
    std::string p;
    auto kv = [&](const std::string& k, const std::string& v) {
        if (k != drop) p += k + " " + v + "\n";
    };
    kv("cpu_cores_count", "0");
    kv("simd_count", "128");
    kv("gfx_target_version", "120001");
    kv("location_id", std::to_string(bus << 8));
    kv("domain", std::to_string(domain));
    kv("drm_render_minor", std::to_string(128 + n));
    kv("num_sdma_engines", "2");
    kv("num_sdma_xgmi_engines", "0");
    kv("num_sdma_queues_per_engine", "6");
    kv("num_cp_queues", "4");
    if (unique) kv("unique_id", unique);
    r.put(d + "/properties", p);
}

/* This box's four cards, in its topology order (not bus order). */
void four_cards(const Root& r) {
    cpu_node(r, 0);
    gpu_node(r, 1, 23810, 0x43, "17585071019256278814");
    gpu_node(r, 2, 3701, 0x46, "8664227310561449484");
    gpu_node(r, 3, 33599, 0x23, "10093186955051653079");
    gpu_node(r, 4, 44339, 0x03, "16550117050758481519");
}

void queue(const Root& r, long pid, int q, int type, unsigned gpu) {
    const std::string d = kProc + std::to_string(pid) + "/queues/" + std::to_string(q);
    r.put(d + "/type", std::to_string(type));
    r.put(d + "/gpuid", std::to_string(gpu));
    r.put(d + "/size", "1048576");
}

}  // namespace

TEST(each_card_is_found_by_its_pci_address_with_the_domain) {
    Root r;
    four_cards(r);
    const R4DKfdTopology t = r4d_kfd_topology(r.dir);
    REQUIRE(t.known);
    REQUIRE_EQ(t.gpus.size(), (size_t)4);
    const R4DKfdNode* g = r4d_kfd_by_bdf(t, "0000:43:00.0");
    REQUIRE(g != nullptr);
    CHECK_EQ(g->gpu_id, (uint32_t)23810);
    CHECK_EQ(g->node, 1);
    CHECK_EQ(g->sdma_queues(), 12LL);
    CHECK_EQ(g->sdma_xgmi_queues(), 0LL);
    CHECK_EQ(g->cp_queues, 4LL);
    CHECK_EQ(g->gfx_target_version, 120001LL);
    /* 17585071019256278814 does not fit int64; it is read whole, and named as ROCr names it. */
    CHECK_EQ(g->unique_id, (uint64_t)17585071019256278814ULL);
    CHECK_EQ(g->uuid(), std::string("GPU-f40ab8ec1cc96f1e"));
    CHECK(r4d_kfd_by_bdf(t, "0000:03:00.0") != nullptr);
    CHECK_EQ(r4d_kfd_by_bdf(t, "0000:03:00.0")->gpu_id, (uint32_t)44339);
    CHECK(r4d_kfd_by_gpu_id(t, 3701) == r4d_kfd_by_bdf(t, "0000:46:00.0"));
    /* The same bus in another PCI domain is another card. */
    CHECK(r4d_kfd_by_bdf(t, "0001:43:00.0") == nullptr);
}

TEST(a_card_in_another_domain_keeps_its_domain) {
    Root r;
    cpu_node(r, 0);
    gpu_node(r, 1, 100, 0x03, "1");
    gpu_node(r, 2, 200, 0x03, "2", 1);
    const R4DKfdTopology t = r4d_kfd_topology(r.dir);
    REQUIRE(t.known);
    REQUIRE(r4d_kfd_by_bdf(t, "0001:03:00.0") != nullptr);
    CHECK_EQ(r4d_kfd_by_bdf(t, "0001:03:00.0")->gpu_id, (uint32_t)200);
    CHECK_EQ(r4d_kfd_by_bdf(t, "0000:03:00.0")->gpu_id, (uint32_t)100);
}

/* Nodes are read in numeric order, so node 10 comes after node 9. */
TEST(nodes_are_read_in_numeric_order) {
    Root r;
    cpu_node(r, 0);
    for (int n = 1; n <= 10; ++n) gpu_node(r, n, 1000 + n, n, std::to_string(n).c_str());
    const R4DKfdTopology t = r4d_kfd_topology(r.dir);
    REQUIRE(t.known);
    REQUIRE_EQ(t.gpus.size(), (size_t)10);
    for (int i = 0; i < 10; ++i) CHECK_EQ(t.gpus[(size_t)i].node, i + 1);
}

TEST(a_missing_or_partial_topology_is_unknown_never_zero) {
    {
        Root r;  /* no KFD at all */
        const R4DKfdTopology t = r4d_kfd_topology(r.dir);
        CHECK(!t.known);
        CHECK(!t.why.empty());
        CHECK(t.gpus.empty());
    }
    for (const char* key : { "num_sdma_engines", "num_sdma_xgmi_engines",
                             "num_sdma_queues_per_engine", "num_cp_queues", "location_id",
                             "domain" }) {
        Root r;
        four_cards(r);
        gpu_node(r, 3, 33599, 0x23, "10093186955051653079", 0, key);
        const R4DKfdTopology t = r4d_kfd_topology(r.dir);
        CHECK(!t.known);
        CHECK(t.why.find("nodes/3") != std::string::npos);
    }
    {
        Root r;  /* a node without its properties file */
        four_cards(r);
        r.rm(std::string(kTopo) + "2/properties");
        CHECK(!r4d_kfd_topology(r.dir).known);
    }
    {
        Root r;  /* a gpu_id that is not a number */
        four_cards(r);
        r.put(std::string(kTopo) + "2/gpu_id", "x\n");
        CHECK(!r4d_kfd_topology(r.dir).known);
    }
    {
        Root r;  /* an empty gpu_id */
        four_cards(r);
        r.put(std::string(kTopo) + "2/gpu_id", "");
        CHECK(!r4d_kfd_topology(r.dir).known);
    }
}

TEST(a_node_without_a_unique_id_has_no_uuid) {
    Root r;
    cpu_node(r, 0);
    gpu_node(r, 1, 100, 0x03, nullptr);
    const R4DKfdTopology t = r4d_kfd_topology(r.dir);
    REQUIRE(t.known);
    CHECK_EQ(t.gpus[0].unique_id, (uint64_t)0);
    CHECK(t.gpus[0].uuid().empty());
}

TEST(two_nodes_with_one_id_or_address_are_ambiguous) {
    {
        Root r;
        cpu_node(r, 0);
        gpu_node(r, 1, 100, 0x03, "1");
        gpu_node(r, 2, 100, 0x04, "2");
        const R4DKfdTopology t = r4d_kfd_topology(r.dir);
        CHECK(!t.known);
        CHECK(t.why.find("gpu_id") != std::string::npos);
    }
    {
        Root r;
        cpu_node(r, 0);
        gpu_node(r, 1, 100, 0x03, "1");
        gpu_node(r, 2, 200, 0x03, "2");
        CHECK(!r4d_kfd_topology(r.dir).known);
    }
    {
        Root r;
        cpu_node(r, 0);
        gpu_node(r, 1, 100, 0x03, "7");
        gpu_node(r, 2, 200, 0x04, "7");
        CHECK(!r4d_kfd_topology(r.dir).known);
    }
}

TEST(live_queues_are_read_by_pid_type_and_card) {
    Root r;
    four_cards(r);
    /* As production holds them at rest: compute queues only. */
    queue(r, 4242, 0, 0, 23810);
    queue(r, 4242, 1, 0, 23810);
    queue(r, 4242, 2, 1, 23810);
    queue(r, 4242, 3, 1, 3701);
    queue(r, 4242, 10, 4, 3701);
    queue(r, 4242, 11, 0, 44339);
    queue(r, 4242, 12, 5, 44339);  /* on a named engine: counted with SDMA */
    queue(r, 4242, 13, 2, 44339);  /* any other type: counted apart */
    std::vector<R4DKfdQueue> qs;
    std::string why;
    REQUIRE_EQ((int)r4d_kfd_queues(r.dir, 4242, &qs, &why), (int)R4D_KFD_OK);
    REQUIRE_EQ(qs.size(), (size_t)8);
    const std::vector<uint32_t> cards = { 23810, 3701, 33599, 44339 };
    R4DKfdCounts c(cards.size());
    r4d_kfd_count(qs, cards, &c);
    CHECK_EQ(c.n[0][0], 2);
    CHECK_EQ(c.n[0][1], 1);
    CHECK_EQ(c.n[1][1], 1);
    CHECK_EQ(c.n[1][2], 1);
    CHECK_EQ(c.n[2][0] + c.n[2][1] + c.n[2][2] + c.n[2][3], 0);
    CHECK_EQ(c.n[3][0], 1);
    CHECK_EQ(c.n[3][1], 1);
    CHECK_EQ(c.n[3][3], 1);
    /* A card the caller does not list is not counted. */
    R4DKfdCounts one(1);
    r4d_kfd_count(qs, { 3701 }, &one);
    CHECK_EQ(one.n[0][1], 1);
    CHECK_EQ(one.n[0][2], 1);
    CHECK_EQ(one.n[0][0], 0);

    std::vector<long> pids;
    REQUIRE(r4d_kfd_pids(r.dir, &pids, &why));
    REQUIRE_EQ(pids.size(), (size_t)1);
    CHECK_EQ(pids[0], 4242L);
}

TEST(a_process_without_a_kfd_context_holds_none) {
    Root r;
    four_cards(r);
    r.mkdir(kProc);
    std::vector<R4DKfdQueue> qs;
    std::string why;
    CHECK_EQ((int)r4d_kfd_queues(r.dir, 77, &qs, &why), (int)R4D_KFD_NONE);
    CHECK(qs.empty());
    /* With a context and no queues yet: read in full, and empty. */
    r.mkdir(std::string(kProc) + "78/queues");
    CHECK_EQ((int)r4d_kfd_queues(r.dir, 78, &qs, &why), (int)R4D_KFD_OK);
    CHECK(qs.empty());
}

TEST(an_unreadable_or_malformed_queue_is_unknown_never_zero) {
    {
        Root r;  /* a context without its queues directory */
        r.mkdir(std::string(kProc) + "90");
        std::vector<R4DKfdQueue> qs;
        std::string why;
        CHECK_EQ((int)r4d_kfd_queues(r.dir, 90, &qs, &why), (int)R4D_KFD_UNKNOWN);
        CHECK(!why.empty());
    }
    {
        Root r;  /* a type that is not a number */
        queue(r, 91, 0, 1, 100);
        r.put(std::string(kProc) + "91/queues/0/type", "sdma");
        std::vector<R4DKfdQueue> qs;
        std::string why;
        CHECK_EQ((int)r4d_kfd_queues(r.dir, 91, &qs, &why), (int)R4D_KFD_UNKNOWN);
    }
    {
        Root r;  /* a queue whose gpuid file cannot be read: permission, not a race */
        queue(r, 92, 0, 1, 100);
        queue(r, 92, 1, 1, 100);
        const std::string f = r.dir + kProc + "92/queues/1/gpuid";
        ::chmod(f.c_str(), 0);
        std::vector<R4DKfdQueue> qs;
        std::string why;
        const R4DKfdRead got = r4d_kfd_queues(r.dir, 92, &qs, &why);
        /* Root reads a mode-0 file regardless; the case means something only when it cannot. */
        if (::geteuid() != 0) CHECK_EQ((int)got, (int)R4D_KFD_UNKNOWN);
    }
    {
        Root r;  /* the proc directory itself is absent: the pid list is unknown */
        std::vector<long> pids;
        std::string why;
        CHECK(!r4d_kfd_pids(r.dir, &pids, &why));
        CHECK(!why.empty());
    }
}

/* A queue listed and then destroyed (its directory gone by the time its files are read) is not
 * counted. r4d_kfd_queue_one is handed the listed name, as r4d_kfd_queues hands it after listing. */
TEST(a_queue_destroyed_while_read_is_left_out) {
    Root r;
    queue(r, 93, 0, 1, 100);
    const std::string qdir = r.dir + kProc + "93/queues";
    R4DKfdQueue x;
    std::string why;
    CHECK_EQ((int)r4d_kfd_queue_one(qdir, "0", &x, &why), (int)R4D_KFD_OK);
    CHECK_EQ(x.type, 1);
    CHECK_EQ(x.gpu_id, (uint32_t)100);
    CHECK_EQ((int)r4d_kfd_queue_one(qdir, "7", &x, &why), (int)R4D_KFD_NONE);
}

/* A queue directory that is still there but lacks an attribute is an incomplete view: unknown,
 * never a lower count. */
TEST(a_present_but_incomplete_queue_is_unknown) {
    {
        Root r;
        queue(r, 94, 0, 1, 100);
        r.mkdir(std::string(kProc) + "94/queues/1");
        std::vector<R4DKfdQueue> qs;
        std::string why;
        CHECK_EQ((int)r4d_kfd_queues(r.dir, 94, &qs, &why), (int)R4D_KFD_UNKNOWN);
        CHECK(why.find("queues/1/type") != std::string::npos);
    }
    {
        Root r;
        queue(r, 95, 0, 1, 100);
        r.rm(std::string(kProc) + "95/queues/0/gpuid");
        std::vector<R4DKfdQueue> qs;
        std::string why;
        CHECK_EQ((int)r4d_kfd_queues(r.dir, 95, &qs, &why), (int)R4D_KFD_UNKNOWN);
        CHECK(why.find("queues/0/gpuid") != std::string::npos);
    }
}

TEST(sysfs_numbers_parse_whole_or_not_at_all) {
    uint64_t v = 0;
    CHECK(r4d_kfd_u64("3701", &v));
    CHECK_EQ(v, (uint64_t)3701);
    CHECK(r4d_kfd_u64("12\n", &v));
    CHECK_EQ(v, (uint64_t)12);
    CHECK(r4d_kfd_u64("18446744073709551615", &v));
    CHECK(!r4d_kfd_u64("18446744073709551616", &v));
    CHECK(!r4d_kfd_u64("", &v));
    CHECK(!r4d_kfd_u64("\n", &v));
    CHECK(!r4d_kfd_u64("-1", &v));
    CHECK(!r4d_kfd_u64("12 13", &v));
    CHECK(!r4d_kfd_u64("0x10", &v));
}

RAD_TEST_MAIN()
