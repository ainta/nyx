// Offline NTT transform of public attention masks (embank.i64 + embank.txt -> embank.ntt).
// Natural signed coefficients to bit-reversed odd evaluations in each RNS prime.
//
// Usage:
//   ntt_embank [<ee_dir>]   (default: tmp/ee)
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using U = uint32_t;
using D = uint64_t;
using I = int64_t;
using std::vector;
namespace fs = std::filesystem;

namespace {

U power(U a, U k, U p) {
    D x = a, w = 1;
    for (; k; k >>= 1, x = x * x % p)
        if (k & 1) w = w * x % p;
    return static_cast<U>(w);
}

U fast(U a, U b, U bh, U q) {
    U r = a * b - static_cast<U>((D(a) * bh) >> 32) * q;
    return r >= q ? r - q : r;
}

struct Fixed {
    int n;
    U p, w;
    vector<U> A, H;
    Fixed(int N, U q, U root) : n(N), p(q), w(power(root, 65536 / N, q)), A(n), H(n) {
        assert(power(w, N, q) == p - 1);
        D r = 1;
        for (int j = 0; j < n; j++) {
            A[j] = static_cast<U>(r);
            H[j] = static_cast<U>((r << 32) / p);
            r = r * w % p;
        }
    }
    void ntt(const I* src, U* dst) const {
        for (int j = 0; j < n; j++) {
            I x = src[j] % I(p);
            if (x < 0) x += p;
            dst[j] = fast(U(x), A[j], H[j], p);
        }
        for (int step = n / 2, mul = 2; step > 0; step /= 2, mul *= 2) {
            for (int k = 0; k < n; k += step * 2) {
                U* x = dst + k;
                U* y = x + step;
                for (int j = 0; j < step; j++) {
                    U a = x[j], b = y[j];
                    x[j] = (a + b >= p ? a + b - p : a + b);
                    U d = (a >= b ? a - b : a + p - b);
                    y[j] = fast(d, A[j * mul], H[j * mul], p);
                }
            }
        }
    }
    void verify(const I* src, U* dst) const {
        for (int i : {0, 1, n / 7, n / 2, n - 1}) {
            U k = 0;
            for (int t = n, j = i; t > 1; t >>= 1, j >>= 1) k = 2 * k + (j & 1);
            U z = power(w, 2 * k + 1, p);
            D a = 0;
            for (int j = n; j-- > 0;) {
                I b = src[j] % I(p);
                a = (a * z + (b < 0 ? b + p : b)) % p;
            }
            assert(dst[i] == a);
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    using C = std::chrono::steady_clock;
    auto begin = C::now();
    fs::path dir = (argc > 1) ? fs::path(argv[1]) : fs::path("tmp/ee");

    std::ifstream f(dir / "embank.txt");
    assert(f.good());
    int entries = 0;
    f >> entries;
    assert(entries == 16);
    U p[23], r[23];
    for (int i = 0; i < 23; i++) {
        f >> p[i] >> r[i];
        assert(p[i] < (1u << 29));
    }

    auto in_path = dir / "embank.i64";
    auto out_path = dir / "embank.ntt";
    FILE* inputs = std::fopen(in_path.c_str(), "rb");
    FILE* out = std::fopen(out_path.c_str(), "wb");
    assert(inputs && out);

    for (int i = 0; i < entries; i++) {
        std::string name;
        int rows = 0, n = 0, k = 0;
        f >> name >> rows >> n >> k;
        assert((n == 128 || n == 1024 || n == 65536) && rows > 0 && k <= 23);
        vector<I> data(size_t(rows) * n);
        vector<U> ntt(data.size() * k);
        assert(std::fread(data.data(), sizeof(I), data.size(), inputs) == data.size());

        vector<Fixed> plans;
        plans.reserve(k);
        for (int h = 0; h < k; h++) plans.emplace_back(n, p[h], r[h]);

#pragma omp parallel for schedule(static)
        for (int j = 0; j < rows * k; j++) {
            int band = j % k;
            int y = j / k;
            auto* src = data.data() + size_t(y) * n;
            auto* dst = ntt.data() + size_t(j) * n;
            plans[band].ntt(src, dst);
            if (y == 0 || y + 1 == rows || y == rows / 2) plans[band].verify(src, dst);
        }
        assert(std::fwrite(ntt.data(), sizeof(U), ntt.size(), out) == ntt.size());
        std::printf("%s %d %d %d %.4f s\n", name.c_str(), rows, n, k,
                    std::chrono::duration<double>(C::now() - begin).count());
        std::fflush(stdout);
    }
    assert(std::getc(inputs) == EOF);
    std::fclose(out);
    std::fclose(inputs);
    return 0;
}
