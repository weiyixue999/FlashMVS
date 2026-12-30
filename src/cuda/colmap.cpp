#include <cstddef>
#include <cstdint>
#include <cstring>

// Skip variable-length sparse tracks in native code while JPEG workers run.
// The table is little-endian. Unaligned loads go through memcpy.
extern "C" int parse_table(const unsigned char* ptr, size_t bytes, size_t total, long long* ids,
                           double* xyz) {
    size_t pos = 8;
    for (size_t i = 0; i < total; i++) {
        if (pos > bytes || bytes - pos < 51) {
            return -1;
        }
        std::uint64_t count;
        std::memcpy(ids + i, ptr + pos, 8);
        std::memcpy(xyz + i * 3, ptr + pos + 8, 24);
        std::memcpy(&count, ptr + pos + 43, 8);
        pos += 51;
        if (count > (bytes - pos) / 8) {
            return -1;
        }
        pos += count * 8;
    }
    return 0;
}
