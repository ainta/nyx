// Convert signed i64 mask tables (m0..m31.bin, qfront.bin) into Montgomery-NTT
// device maps (m0..m31.map, qfront.map) for libt1cn.so.
//
// Usage:
//   convert_maps <ee_dir> [--only-edges]
//
// Reads <ee_dir>/m{0..31}.bin and <ee_dir>/qfront.bin (if present) and writes
// the matching .map files alongside them.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "ref.hpp"

using namespace cn;
namespace fs = std::filesystem;

namespace {

void convert_one(const fs::path& in_path, const fs::path& out_path, bool is_qfront) {
    auto* f = file(in_path.c_str(), "rb");
    auto* g = file(out_path.c_str(), "wb");
    if (!is_qfront) {
        i64 hdr[4];
        read_exact(f, hdr, 4);
        write_exact(g, hdr, 4);
    }
    for (int block = (is_qfront ? 2 : 0); block < 3; ++block) {
        vector<i64> m(N);
        read(f, m);
        run<5>([&](auto t) {
            constexpr int h = t.value;
            constexpr u p = mod<(h == 4 ? 8 : h)>();
            if (h > 2 && block != 1) return;
            vector<u> r(N);
            for (int j = 0; j < N; ++j) r[j] = signed_mod<p>(m[j]);
            ntt<N, p>(r.data());
            for (auto& z : r) z = mont<p>(z);
            save(g, r);
        });
    }
    ok(getc(f) == EOF, "extra trailing bytes in .bin mask");
    fclose(f);
    fclose(g);
}

}  // namespace

int main(int argc, char** argv) {
    fs::path dir = (argc > 1) ? fs::path(argv[1]) : fs::path("tmp/ee");
    bool only_edges = (argc > 2 && std::strcmp(argv[2], "--only-edges") == 0);

    int converted = 0;
    if (!only_edges) {
        for (int i = 0; i < 31; ++i) {
            auto in_p = dir / ("m" + std::to_string(i) + ".bin");
            auto out_p = dir / ("m" + std::to_string(i) + ".map");
            if (fs::exists(in_p)) {
                convert_one(in_p, out_p, false);
                ++converted;
            }
        }
    }
    auto m31_in = dir / "m31.bin";
    if (fs::exists(m31_in)) {
        convert_one(m31_in, dir / "m31.map", false);
        ++converted;
    }
    auto qf_in = dir / "qfront.bin";
    if (fs::exists(qf_in)) {
        convert_one(qf_in, dir / "qfront.map", true);
        ++converted;
    }
    std::printf("convert_maps: converted %d map file(s) in %s\n", converted, dir.c_str());
    return 0;
}
