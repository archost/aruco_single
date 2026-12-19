#include "aruco_single.hpp"
#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main()
{
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    using aruco_single::Detector;
    static Detector detector;
    static uint8_t frame[Detector::width * Detector::height];
    while (std::fread(frame, 1, sizeof(frame), stdin) == sizeof(frame)) {
        const int id = detector.detect(frame);
        std::printf("%d %d\n", id, int(detector.used_cache()));
        std::fflush(stdout);
    }
    return std::ferror(stdin) ? 1 : 0;
}
