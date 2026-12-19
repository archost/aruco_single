#pragma once

#include <cstdint>

namespace aruco_single {

// One instance per video stream. Keep this object off the task stack.
class Detector {
public:
    static constexpr int width = 320, height = 240;
    static constexpr int none = -1;

    // Input is a tightly packed 320x240 grayscale frame. Never retained or modified.
    // Returns a DICT_6X6_100 ID (0..99), or none.
    int detect(const uint8_t *gray);
    bool used_cache() const { return cache_hit_; }

private:
    static constexpr int w = width / 2, h = height / 2;
    static constexpr int pitch = w + 2;
    static constexpr int tile = 8, cols = w / tile, rows = h / tile;
    uint32_t active_[rows];
    uint8_t mask_[(h + 2) * pitch]{}; // permanent white sentinel around the image
    uint16_t pending_[w * h];
    uint8_t left_[h], right_[h];
    uint32_t samples_[64];
    bool have_grid_ = false, cache_hit_ = false;

    void threshold(const uint8_t *gray);
    int component(int x, int y, const uint8_t *gray);
    int decode(const uint8_t *gray) const;
};

} // namespace aruco_single
