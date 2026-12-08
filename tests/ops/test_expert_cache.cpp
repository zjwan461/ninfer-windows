// ExpertCache: LRU placement bookkeeping for the P7 host-resident expert path.

#include "ops/sparse_moe/expert_cache/expert_cache.h"

#include <cstdio>
#include <cstdlib>

namespace {

using ninfer::ops::detail::ExpertCache;

int g_failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

} // namespace

int main() {
    ExpertCache cache(2);
    check(cache.capacity() == 2 && cache.size() == 0, "empty cache");
    check(cache.first_free_slot() == 0, "first free slot");
    check(cache.lookup(0, 0) == -1, "miss on empty cache");
    check(cache.statistics().misses == 1, "miss counted");

    check(cache.insert(0, 3, 0), "insert A");
    check(cache.insert(1, 7, 1), "insert B");
    check(cache.size() == 2, "two entries");
    check(!cache.insert(2, 1, 0), "occupied slot rejected");
    check(cache.first_free_slot() == -1, "no free slot");

    check(cache.lookup(0, 3) == 0, "hit A");
    check(cache.lookup(1, 7) == 1, "hit B");

    // Order after the lookups: A is LRU (B was touched last).
    check(cache.reserve_slot(true) == 0, "reserve evicts LRU slot");
    check(cache.statistics().evictions == 1, "eviction counted");
    check(cache.lookup(0, 3) == -1, "evicted entry is gone");
    check(cache.insert(2, 1, 0), "insert C into reserved slot");
    check(cache.lookup(2, 1) == 0, "hit C");

    check(cache.erase(1, 7), "erase B");
    check(cache.first_free_slot() == 1, "slot freed");
    check(cache.size() == 1, "size after erase");
    check(!cache.erase(9, 9), "erase unknown entry");

    cache.clear();
    check(cache.size() == 0 && cache.first_free_slot() == 0, "clear resets");

    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("OK expert_cache\n");
    return EXIT_SUCCESS;
}