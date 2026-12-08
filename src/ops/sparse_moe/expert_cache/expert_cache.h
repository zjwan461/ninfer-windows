#pragma once

// P7 (host-resident experts, device hot cache) placement bookkeeping. This is
// the LRU layer only: it decides which (layer, expert) pair occupies which
// device slot. It owns no memory and performs no transfer; the caller owns the
// slot bytes and the streaming.

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ninfer::ops::detail {

class ExpertCache {
public:
    struct Statistics {
        std::uint64_t lookups    = 0;
        std::uint64_t hits       = 0;
        std::uint64_t misses     = 0;
        std::uint64_t evictions  = 0;
        std::uint64_t insertions = 0;
    };

    explicit ExpertCache(std::size_t slot_capacity)
        : slots_(slot_capacity, kNone), entries_(slot_capacity) {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            entries_[i].next_free = static_cast<std::int32_t>(i + 1 < entries_.size() ? i + 1 : kNone);
        }
    }

    std::size_t capacity() const noexcept { return slots_.size(); }
    std::size_t size() const noexcept { return live_; }
    const Statistics& statistics() const noexcept { return stats_; }

    // Slot holding (layer, expert), or -1. A hit refreshes recency.
    std::int32_t lookup(std::uint32_t layer, std::uint32_t expert) noexcept {
        ++stats_.lookups;
        const auto found = index_.find(key(layer, expert));
        if (found == index_.end()) {
            ++stats_.misses;
            return -1;
        }
        touch(found->second);
        ++stats_.hits;
        return entries_[found->second].slot;
    }

    // Places (layer, expert) into `slot`, which must be free (a slot returned
    // by reserve_slot). Returns false when the slot is occupied.
    bool insert(std::uint32_t layer, std::uint32_t expert, std::int32_t slot) noexcept {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) { return false; }
        if (slots_[static_cast<std::size_t>(slot)] != kNone) { return false; }
        if (index_.count(key(layer, expert)) != 0) { return false; }
        const std::int32_t node = allocate_node();
        if (node == kNone) { return false; }
        Entry& entry      = entries_[static_cast<std::size_t>(node)];
        entry.layer       = layer;
        entry.expert      = expert;
        entry.slot        = slot;
        slots_[static_cast<std::size_t>(slot)] = node;
        index_[key(layer, expert)]             = node;
        link_back(node);
        ++live_;
        ++stats_.insertions;
        return true;
    }

    // Claims the least-recently-used slot, dropping its previous owner. Returns
    // -1 when the cache is not full and nothing has been inserted yet; callers
    // that want a free slot loop over reserve_free_slot() instead.
    std::int32_t reserve_slot(bool evict) noexcept {
        if (live_ == 0) { return -1; }
        if (!evict && live_ >= slots_.size()) { return -1; }
        const std::int32_t victim = head_;
        const std::int32_t slot   = entries_[static_cast<std::size_t>(victim)].slot;
        erase_node(victim);
        ++stats_.evictions;
        return slot;
    }

    // Frees the slot holding (layer, expert) without recording an eviction.
    bool erase(std::uint32_t layer, std::uint32_t expert) noexcept {
        const auto found = index_.find(key(layer, expert));
        if (found == index_.end()) { return false; }
        erase_node(found->second);
        return true;
    }

    std::int32_t first_free_slot() const noexcept {
        for (std::size_t slot = 0; slot < slots_.size(); ++slot) {
            if (slots_[slot] == kNone) { return static_cast<std::int32_t>(slot); }
        }
        return -1;
    }

    void clear() noexcept {
        slots_.assign(slots_.size(), kNone);
        index_.clear();
        head_ = kNone;
        tail_ = kNone;
        live_ = 0;
        free_head_ = 0;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            entries_[i].next_free = static_cast<std::int32_t>(i + 1 < entries_.size() ? i + 1 : kNone);
        }
    }

private:
    static constexpr std::int32_t kNone = -1;

    struct Entry {
        std::uint32_t layer     = 0;
        std::uint32_t expert    = 0;
        std::int32_t slot       = kNone;
        std::int32_t prev       = kNone;
        std::int32_t next       = kNone;
        std::int32_t next_free  = kNone;
    };

    static std::uint64_t key(std::uint32_t layer, std::uint32_t expert) noexcept {
        return (static_cast<std::uint64_t>(layer) << 32) | expert;
    }

    std::int32_t allocate_node() noexcept {
        if (free_head_ == kNone) { return kNone; }
        const std::int32_t node = free_head_;
        free_head_               = entries_[static_cast<std::size_t>(node)].next_free;
        return node;
    }

    void release_node(std::int32_t node) noexcept {
        Entry& entry      = entries_[static_cast<std::size_t>(node)];
        entry.next_free   = free_head_;
        entry.slot        = kNone;
        entry.prev        = kNone;
        entry.next        = kNone;
        free_head_        = node;
    }

    void link_back(std::int32_t node) noexcept {
        Entry& entry = entries_[static_cast<std::size_t>(node)];
        entry.prev   = tail_;
        entry.next   = kNone;
        if (tail_ != kNone) { entries_[static_cast<std::size_t>(tail_)].next = node; }
        tail_ = node;
        if (head_ == kNone) { head_ = node; }
    }

    void touch(std::int32_t node) noexcept {
        if (node == tail_) { return; }
        unlink(node);
        link_back(node);
    }

    void unlink(std::int32_t node) noexcept {
        Entry& entry = entries_[static_cast<std::size_t>(node)];
        if (entry.prev != kNone) { entries_[static_cast<std::size_t>(entry.prev)].next = entry.next; }
        else { head_ = entry.next; }
        if (entry.next != kNone) { entries_[static_cast<std::size_t>(entry.next)].prev = entry.prev; }
        else { tail_ = entry.prev; }
        entry.prev = kNone;
        entry.next = kNone;
    }

    void erase_node(std::int32_t node) noexcept {
        Entry& entry = entries_[static_cast<std::size_t>(node)];
        slots_[static_cast<std::size_t>(entry.slot)] = kNone;
        index_.erase(key(entry.layer, entry.expert));
        unlink(node);
        release_node(node);
        --live_;
    }

    std::vector<std::int32_t> slots_;
    std::vector<Entry> entries_;
    std::unordered_map<std::uint64_t, std::int32_t> index_;
    std::int32_t head_      = kNone;
    std::int32_t tail_      = kNone;
    std::int32_t free_head_ = 0;
    std::size_t live_       = 0;
    Statistics stats_;
};

} // namespace ninfer::ops::detail