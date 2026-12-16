// Test-only differential harness adapted from sim/rdna35_wmma/mma_fp8.hip.
// Tests prepend the actual generated primitive/host launch; no external source dependency.
// Standalone NVIDIA E4M3FN MMA empirical model validator.
#define MMA_CUDA 0
#ifndef MMA_CPU_ONLY
#if defined(__CUDACC__) && !defined(__HIPCC__)
#undef MMA_CUDA
#define MMA_CUDA 1
#include <cuda_runtime.h>
// Keep the existing HIP call sites; direct nvcc builds need no HIP installation.
#define hipError_t cudaError_t
#define hipSuccess cudaSuccess
#define hipGetErrorString cudaGetErrorString
#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipDeviceProp_t cudaDeviceProp
#define hipGetDeviceProperties cudaGetDeviceProperties
#define hipStream_t cudaStream_t
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#define hipStreamNonBlocking cudaStreamNonBlocking
#define hipStreamDestroy cudaStreamDestroy
#define hipStreamSynchronize cudaStreamSynchronize
#define hipMemcpyAsync cudaMemcpyAsync
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipGetLastError cudaGetLastError
#else
#include <hip/hip_runtime.h>
#endif
#endif
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifndef MMA_SOURCE_SHA256
#define MMA_SOURCE_SHA256 "not recorded (build with the supplied Makefile)"
#endif
#ifndef MMA_CUDA_TARGET
#define MMA_CUDA_TARGET "not recorded (direct build)"
#endif

// CATENA_MMA_PRODUCTION_SOURCE
namespace mma_fp8 = catena_mma_fp8_sim;

namespace app {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE FP32 required");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::digits == 53, "IEEE FP64 required");
using mma_fp8::Profile;
const char* name(Profile p) { return p == Profile::Ada ? "ada" : "hopper-blackwell"; }
Profile parse_profile(const std::string& s) {
    if (s == "ada") return Profile::Ada;
    if (s == "hopper-blackwell") return Profile::HopperBlackwell;
    throw std::runtime_error("invalid model: " + s);
}
bool isnan_bits(uint32_t x) { return (x & 0x7fffffffu) > 0x7f800000u; }
bool equal(uint32_t a, uint32_t b, bool relaxed) {
    return a == b || (relaxed && isnan_bits(a) && isnan_bits(b));
}
std::string json(const std::string& s) {
    std::ostringstream o; o << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') o << '\\' << char(c);
        else if (c < 32) o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        else o << char(c);
    }
    return o.str() + '"';
}
float from_bits(uint32_t x) { float f; std::memcpy(&f, &x, 4); return f; }
uint32_t bits(float f) { uint32_t x; std::memcpy(&x, &f, 4); return x; }

// Independent FP64 reference. Decode E4M3FN directly, without integer-model helpers.
double fp8_value(uint8_t x) {
    const int e = (x >> 3) & 15, f = x & 7;
    if (e == 15 && f == 7) return std::numeric_limits<double>::quiet_NaN();
    const double value = std::ldexp(double(e ? 8+f : f),e ? e-10 : -9);
    return std::copysign(value,x & 128 ? -1. : 1.);
}
uint32_t reference(const uint8_t* a, const uint8_t* b, uint32_t c, Profile profile) {
    const int count = profile == Profile::Ada ? 16 : 32;
    const int f = profile == Profile::Ada ? 13 : 25;
    const int precision = profile == Profile::Ada ? 13 : 23;
    const int ez = profile == Profile::Ada ? -132 : -133;
    const auto exponent = [](double x, int minimum) {
        int e = 0; std::frexp(x,&e); return std::max(minimum,e-1);
    };
    for (int first = 0; first < 32; first += count) {
        double terms[33]; int exps[33];
        terms[count] = double(from_bits(c));
        exps[count] = terms[count] == 0 ? ez : exponent(terms[count],-126);
        for (int k = 0; k < count; ++k) {
            const double av = fp8_value(a[first+k]), bv = fp8_value(b[first+k]);
            terms[k] = av*bv;
            exps[k] = terms[k] == 0 ? ez : exponent(av,-6)+exponent(bv,-6);
        }
        double special = 0; bool nonfinite = false;
        for (int k = 0; k <= count; ++k) { nonfinite |= !std::isfinite(terms[k]); special += terms[k]; }
        if (nonfinite) { c = std::isnan(special) ? 0x7fffffffu : bits(float(special)); continue; }
        const int e = *std::max_element(exps,exps+count+1);
        double sum = 0;
        for (int k = 0; k <= count; ++k) sum += std::trunc(std::ldexp(terms[k],f-e));
        const double value = std::ldexp(sum,e-f);
        if (!value) { c = 0; continue; }
        int out_e = 0; std::frexp(value,&out_e);
        const int quantum = std::max(-126-precision,out_e-1-precision);
        const double truncated = std::ldexp(std::trunc(std::ldexp(value,-quantum)),quantum);
        c = truncated == 0 ? 0 : bits(float(truncated));
    }
    return c;
}
struct Tile {
    std::array<uint8_t, 512> a{};
    std::array<uint8_t, 256> bt{};
    std::array<uint32_t, 128> c{};
};
void save(const std::string& path, Profile p, const Tile& t, int iterations) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write replay: " + path);
    out << "MMA_FP8_TILE_V1 " << name(p) << ' ' << iterations << '\n' << std::hex << std::setfill('0');
    for (auto x : t.a) out << std::setw(2) << unsigned(x) << ' ';
    out << '\n'; for (auto x : t.bt) out << std::setw(2) << unsigned(x) << ' ';
    out << '\n'; for (auto x : t.c) out << std::setw(8) << x << ' ';
    out << '\n';
    if (!out) throw std::runtime_error("failed writing replay");
}
uint64_t number(const std::string& s, int base = 10) {
    if (s.empty() || s[0] == '-') throw std::runtime_error("invalid integer: " + s);
    size_t n; const auto v = std::stoull(s, &n, base);
    if (n != s.size()) throw std::runtime_error("invalid integer: " + s);
    return v;
}
struct Replay { Profile profile; Tile tile; int iterations; };
Replay read(const std::string& path) {
    std::ifstream in(path); std::string magic, model, word;
    if (!(in >> magic >> model) || magic != "MMA_FP8_TILE_V1") throw std::runtime_error("invalid replay header");
    const Profile p = parse_profile(model); Tile t;
    if (!(in >> word)) throw std::runtime_error("missing replay iteration count");
    const auto iterations = number(word);
    if (!iterations || iterations > 4096) throw std::runtime_error("invalid replay iteration count");
    const auto get = [&](uint64_t limit) {
        if (!(in >> word)) throw std::runtime_error("truncated replay");
        auto x = number(word, 16);
        if (x > limit) throw std::runtime_error("replay encoding out of range");
        return x;
    };
    for (auto& x : t.a) x = uint8_t(get(255));
    for (auto& x : t.bt) x = uint8_t(get(255));
    for (auto& x : t.c) x = uint32_t(get(0xffffffffu));
    if (in >> word) throw std::runtime_error("trailing replay data");
    return {p,t,int(iterations)};
}
struct Options {
    Profile profile = Profile::Ada;
    bool has_model = false, cpu = false, relaxed = false, no_reference = false;
    bool no_hardware = false;
    uint64_t trials = 1000, seed = 20261210;
    int batch = 128, threads = 8, replay_iterations = 1;
    std::string report, failure = "mma_fp8_failure.txt", replay, fixtures;
};
Options options(int argc, char** argv) {
    Options o;
#ifdef MMA_CPU_ONLY
    o.cpu = true;
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (++i == argc) throw std::runtime_error("missing value for " + arg);
            return argv[i];
        };
        const auto bounded = [&](int limit) {
            auto v = number(value());
            if (!v || v > uint64_t(limit)) throw std::runtime_error("out of range: " + arg);
            return int(v);
        };
        if (arg == "--model") { o.profile = parse_profile(value()); o.has_model = true; }
        else if (arg == "--trials") o.trials = number(value());
        else if (arg == "--seed") o.seed = number(value());
        else if (arg == "--batch") o.batch = bounded(4096);
        else if (arg == "--threads") o.threads = bounded(256);
        else if (arg == "--cpu-only") o.cpu = true;
        else if (arg == "--strict-nan") o.relaxed = false;
        else if (arg == "--nan-classification") o.relaxed = true;
        else if (arg == "--no-reference") o.no_reference = true;
        else if (arg == "--no-hardware") o.no_hardware = true;
        else if (arg == "--report") o.report = value();
        else if (arg == "--failure") o.failure = value();
        else if (arg == "--replay") o.replay = value();
        else if (arg == "--fixtures") o.fixtures = value();
        else if (arg == "--help") {
            std::cout << "E4M3FN m16n8k32 MMA validator\n"
                "  --model ada|hopper-blackwell  required except replay\n"
                "  --trials N --seed N   random tiles/family (1000, 20261210)\n"
                "  --batch N --threads N  GPU batch/CPU workers (128, 8)\n"
                "  --cpu-only --no-reference --strict-nan --nan-classification\n"
                "  --no-hardware  skip native MMA; still compare GPU/CPU emulation\n"
                "  --report FILE --failure FILE --replay FILE --fixtures FILE\n"
                "Directed suites always run, including with --trials 0.\n";
            std::exit(0);
        } else throw std::runtime_error("unknown argument: " + arg);
    }
    if (!o.has_model && o.replay.empty()) throw std::runtime_error("--model is required");
    if (!o.replay.empty()) {
        const auto saved = read(o.replay);
        const auto p = saved.profile;
        if (o.has_model && p != o.profile) throw std::runtime_error("replay/model conflict");
        o.profile = p;
        o.replay_iterations = saved.iterations;
    }
    return o;
}
struct RNG {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
};
uint8_t fp8(bool sign, int e, uint32_t m = 0) {
    e = std::max(-6,std::min(8,e));
    m &= 7;
    if (e == 8 && m == 7) m = 6; // maximum finite is 448
    return uint8_t((sign ? 128 : 0) | ((e+7)<<3) | m);
}
Tile random_tile(RNG& r, int family) {
    Tile t;
    const int target = int(r.next()%35)-18;
    const int ea = int(r.next()%15)-6;
    const int offsets[] = {-26,-25,-24,-23,-14,-13,-12,-1,0,1,13,23,25,100};
    const int ec = std::max(-126,std::min(127,target+offsets[r.next()%14]));
    const auto draw = [&](bool b) {
        const auto x = r.next();
        if (family == 1) return uint8_t(x);
        const int e = family == 3 ? (b ? target-ea : ea) : int((x>>8)%9)-4;
        return fp8(bool(x&128),e,uint32_t(x));
    };
    for (auto& x : t.a) x = draw(false);
    for (auto& x : t.bt) x = draw(true);
    for (auto& x : t.c) {
        const auto v = uint32_t(r.next());
        x = family == 1 ? v : (v&0x807fffff) | (uint32_t(family==3 ? ec+127 : 127)<<23);
    }
    if (family == 2) {
        t.c.fill(0);
        for (int i = 0; i < 512; i += 2) t.a[i+1] = t.a[i]^128;
        for (int i = 0; i < 256; i += 2) t.bt[i+1] = t.bt[i];
    }
    return t;
}

#ifndef MMA_CPU_ONLY
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n*sizeof(T)), "allocate"); }
    ~Buffer() { if (p) (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Stream {
    hipStream_t s{};
    Stream() { check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "create stream"); }
    ~Stream() { (void)hipStreamDestroy(s); }
};

#if MMA_CUDA
__global__ void hardware(const uint8_t* a, const uint8_t* b, const uint32_t* c,
                         uint32_t* d, int iterations) {
#if __CUDA_ARCH__ >= 890
    const int t = blockIdx.x, lane = threadIdx.x, group = lane/4, thread = lane%4;
    uint32_t af[4], bfreg[2]; float cf[4];
    for (int i = 0; i < 4; ++i) {
        const int row = group + (i%2)*8, k = thread*4 + (i/2)*16;
        af[i] = 0;
        for (int j = 0; j < 4; ++j) af[i] |= uint32_t(a[t*512+row*32+k+j]) << (8*j);
    }
    for (int i = 0; i < 2; ++i) {
        const int k = thread*4 + i*16;
        bfreg[i] = 0;
        for (int j = 0; j < 4; ++j) bfreg[i] |= uint32_t(b[t*256+group*32+k+j]) << (8*j);
    }
    for (int i = 0; i < 4; ++i)
        cf[i] = __uint_as_float(c[t*128+(group+(i/2)*8)*8+thread*2+i%2]);
    for (int r = 0; r < iterations; ++r) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=f"(cf[0]), "=f"(cf[1]), "=f"(cf[2]), "=f"(cf[3])
                     : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]),
                       "r"(bfreg[0]), "r"(bfreg[1]),
                       "f"(cf[0]), "f"(cf[1]), "f"(cf[2]), "f"(cf[3]));
    }
    for (int i = 0; i < 4; ++i)
        d[t*128+(group+(i/2)*8)*8+thread*2+i%2] = __float_as_uint(cf[i]);
#else
    // Prevent a low-architecture build from silently claiming oracle coverage.
    asm volatile("trap;");
#endif
}
#endif
struct GPU {
    Stream stream;
    Buffer<uint8_t> a, b;
    Buffer<uint32_t> c, d;
    std::string device, architecture;
    bool oracle = false, oracle_available = false;
    int oracle_binary_version = 0, oracle_ptx_version = 0;
    explicit GPU(int capacity, bool enable_oracle, Profile profile) : a(size_t(capacity)*512), b(size_t(capacity)*256),
        c(size_t(capacity)*128), d(size_t(capacity)*128) {
        hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop,0), "device properties");
        device = prop.name;
#if MMA_CUDA
        architecture = "sm_" + std::to_string(prop.major*10+prop.minor);
        // Compare the explicitly chosen model even when its name differs from
        // the device generation. A different name must not hide a mismatch.
        oracle_available = prop.major > 8 || (prop.major == 8 && prop.minor >= 9);
        // Only compare a profile against native hardware with the same arithmetic.
        // Both profiles still exercise generated emulation against the CPU reference.
        oracle = oracle_available && enable_oracle &&
            ((prop.major == 8 && profile == Profile::Ada) ||
             (prop.major >= 9 && profile == Profile::HopperBlackwell));
        if (oracle) {
            cudaFuncAttributes attributes{};
            check(cudaFuncGetAttributes(&attributes,hardware), "native MMA function attributes");
            oracle_binary_version = attributes.binaryVersion;
            oracle_ptx_version = attributes.ptxVersion;
        }
#else
        architecture = prop.gcnArchName;
        (void)enable_oracle; (void)profile;
#endif
    }
    void upload(const std::vector<Tile>& tiles) {
        std::vector<uint8_t> av, bv; std::vector<uint32_t> cv;
        for (const auto& t : tiles) {
            av.insert(av.end(), t.a.begin(), t.a.end());
            bv.insert(bv.end(), t.bt.begin(), t.bt.end());
            cv.insert(cv.end(), t.c.begin(), t.c.end());
        }
        check(hipMemcpyAsync(a.p,av.data(),av.size(),hipMemcpyHostToDevice,stream.s), "upload A");
        check(hipMemcpyAsync(b.p,bv.data(),bv.size(),hipMemcpyHostToDevice,stream.s), "upload B");
        check(hipMemcpyAsync(c.p,cv.data(),cv.size()*4,hipMemcpyHostToDevice,stream.s), "upload C");
        check(hipStreamSynchronize(stream.s), "upload synchronize");
    }
    void launch(int n, Profile p, int iterations, bool native) {
#if MMA_CUDA
        if (native) hardware<<<n,32,0,stream.s>>>(a.p,b.p,c.p,d.p,iterations);
        else
#else
        (void)native;
#endif
        {
            if (setenv("CATENA_MMA_EMULATE",name(p),1)) throw std::runtime_error("setenv");
            launch_generated(n,iterations,0);
        }
        check(hipGetLastError(), "kernel launch");
    }
    void launch_generated(int n, int iterations, int shape) {
        catena_mma_stress_launch(
            {a.p,size_t(n)*512}, {b.p,size_t(n)*256},
            {c.p,size_t(n)*128*4}, {d.p,size_t(n)*128*4},
            uint64_t(n),uint64_t(iterations),uint64_t(shape));
    }
    std::vector<uint32_t> output(int n) {
        std::vector<uint32_t> out(size_t(n)*128);
        check(hipMemcpyAsync(out.data(),d.p,out.size()*4,hipMemcpyDeviceToHost,stream.s), "download");
        check(hipStreamSynchronize(stream.s), "kernel synchronize");
        return out;
    }

};
#endif
struct Suite {
    std::string name;
    uint64_t seed = 0, tiles = 0, outputs = 0;
    uint64_t input_hash = 14695981039346656037ull, output_hash = 14695981039346656037ull;
};
void hash_word(uint64_t& hash, uint32_t word, int bytes) {
    for (int i = 0; i < bytes; ++i) { hash ^= (word >> (i*8)) & 255; hash *= 1099511628211ull; }
}

struct ValidationFailure : std::runtime_error { using std::runtime_error::runtime_error; };
struct Runner {
    Options o;
    std::vector<Suite> suites;
    uint64_t cpu_outputs = 0, reference_outputs = 0, gpu_outputs = 0, hardware_outputs = 0;
    std::string device = "CPU", architecture = "host";
    bool native_mma_available = false, native_mma_enabled = false;
    int native_binary_version = 0, native_ptx_version = 0;
#ifndef MMA_CPU_ONLY
    std::unique_ptr<GPU> gpu;
#endif
    explicit Runner(Options opt) : o(std::move(opt)) {}
    void initialize() {
#ifndef MMA_CPU_ONLY
        if (!o.cpu) {
            device = "uninitialized GPU"; architecture = "unknown";
            gpu = std::make_unique<GPU>(o.batch,!o.no_hardware,o.profile);
            device = gpu->device; architecture = gpu->architecture;
            native_mma_available = gpu->oracle_available; native_mma_enabled = gpu->oracle;
            native_binary_version = gpu->oracle_binary_version; native_ptx_version = gpu->oracle_ptx_version;
            std::cout << "Device: " << device << " (" << architecture << "), model: " << name(o.profile)
                      << "; native MMA comparison " << (native_mma_enabled ? "ENABLED" : "DISABLED") << '\n';
#if MMA_CUDA
            std::cout << "CUDA build target: " << MMA_CUDA_TARGET << "; native binary/PTX targets: "
                      << native_binary_version << '/' << native_ptx_version << '\n';
#endif
        }
#endif
    }
    [[noreturn]] void mismatch(const Tile& t, const std::string& suite, uint64_t index, int output,
                              uint32_t expected, uint32_t actual, const std::string& path, int iterations = 1) {
        save(o.failure,o.profile,t,iterations);
        std::ostringstream s;
        s << name(o.profile) << ' ' << suite << " tile=" << index << " row=" << output/8
          << " col=" << output%8 << ' ' << path << " expected=0x" << std::hex << expected
          << " actual=0x" << actual << "; replay=" << o.failure;
        throw ValidationFailure(s.str());
    }
    // CPU workers each own complete tiles; deterministic comparisons happen after join.
    std::vector<uint32_t> cpu(const std::vector<Tile>& ts, bool ref, int iterations = 1) {
        std::vector<uint32_t> out(ts.size()*128);
        const int workers = std::min(int(ts.size()),o.threads);
        std::vector<std::thread> threads;
        for (int w = 0; w < workers; ++w) threads.emplace_back([&,w] {
            for (size_t t = size_t(w); t < ts.size(); t += size_t(workers)) {
                for (int i = 0; i < 128; ++i) {
                    auto c = ts[t].c[i];
                    for (int r = 0; r < iterations; ++r)
                        c = ref ? reference(ts[t].a.data()+(i/8)*32, ts[t].bt.data()+(i%8)*32,c,o.profile)
                            : mma_fp8::dot(ts[t].a.data()+(i/8)*32,ts[t].bt.data()+(i%8)*32,c,o.profile);
                    out[t*128+i] = c;
                }
            }
        });
        for (auto& t : threads) t.join();
        return out;
    }
    void compare(const std::vector<Tile>& ts, const std::vector<uint32_t>& expected,
                 const std::vector<uint32_t>& actual, const std::string& suite, uint64_t offset,
                 const std::string& path, int iterations = 1) {
        for (size_t i = 0; i < expected.size(); ++i)
            if (!equal(expected[i],actual[i],o.relaxed))
                mismatch(ts[i/128],suite,offset+i/128,int(i%128),expected[i],actual[i],path,iterations);
    }
    void batch(const std::vector<Tile>& ts, Suite& suite) {
        if (ts.empty()) return;
        const int iterations = o.replay_iterations;
        auto expected = cpu(ts,false,iterations); cpu_outputs += expected.size();
        if (!o.no_reference) {
            compare(ts,expected,cpu(ts,true,iterations),suite.name,suite.tiles,"FP64 reference",iterations);
            reference_outputs += expected.size();
        }
#ifndef MMA_CPU_ONLY
        if (gpu) {
            gpu->upload(ts); gpu->launch(int(ts.size()),o.profile,iterations,false);
            compare(ts,expected,gpu->output(int(ts.size())),suite.name,suite.tiles,"GPU integer",iterations);
            gpu_outputs += expected.size();
            if (gpu->oracle) {
                gpu->launch(int(ts.size()),o.profile,iterations,true);
                compare(ts,expected,gpu->output(int(ts.size())),suite.name,suite.tiles,"native MMA",iterations);
                hardware_outputs += expected.size();
            }
            if (suite.name == "golden" || suite.name == "lane_mapping" || suite.name == "dependent_3") {
                    std::vector<const char*> values{name(o.profile)};
                    if (gpu->oracle) values = {nullptr,"1","0","invalid","","01","true",name(o.profile),"1"};
#if !MMA_CUDA
                    if (o.profile == Profile::HopperBlackwell) values.push_back("1");
#endif
                    for (const char* value : values) {
                        if (value ? setenv("CATENA_MMA_EMULATE",value,1) : unsetenv("CATENA_MMA_EMULATE"))
                            throw std::runtime_error("change MMA environment");
                        for (int shape = 0; shape < 3; ++shape) {
                            gpu->launch_generated(int(ts.size()),iterations,shape);
                            compare(ts,expected,gpu->output(int(ts.size())),suite.name,suite.tiles,
                                std::string("generated dispatch mode=")+(value ? value : "unset")+" shape="+std::to_string(shape),iterations);
                        }
                    }
            }
        }
#endif
        for (const auto& t : ts) {
            for (auto x : t.a) hash_word(suite.input_hash,x,1);
            for (auto x : t.bt) hash_word(suite.input_hash,x,1);
            for (auto x : t.c) hash_word(suite.input_hash,x,4);
        }
        for (auto x : expected) hash_word(suite.output_hash,x,4);
        suite.tiles += ts.size(); suite.outputs += expected.size();
    }
    template<class Generate> void suite(const std::string& label, uint64_t count, Generate generate, uint64_t seed = 0) {
        suites.push_back({label,seed,0,0}); auto& s = suites.back();
        std::vector<Tile> ts;
        for (uint64_t i = 0; i < count; ++i) {
            ts.push_back(generate(i));
            if (ts.size() == size_t(o.batch)) { batch(ts,s); ts.clear(); }
        }
        batch(ts,s);
        std::cout << label << ": " << s.tiles << " tiles, " << s.outputs << " outputs passed\n";
    }
    struct Case { std::array<uint8_t,32> a{}, b{}; uint32_t c = 0; };
    template<class Generate> void cases(const std::string& label, uint64_t count, Generate generate) {
        suite(label,(count+7)/8,[&](uint64_t t) {
            Tile tile;
            for (int j = 0; j < 8 && t*8+j < count; ++j) {
                const Case c = generate(t*8+j);
                std::copy(c.a.begin(),c.a.end(),tile.a.begin()+j*32);
                std::copy(c.b.begin(),c.b.end(),tile.bt.begin()+j*32);
                tile.c[j*8+j] = c.c;
            }
            return tile;
        });
    }
    void goldens() {
        std::vector<std::pair<Case,uint32_t>> gs;
        Case c; gs.push_back({c,0});
        c.a.fill(0x38); c.b.fill(0x38); gs.push_back({c,0x42000000});
        c = {}; c.a[0] = 1; c.b[0] = 0x38; gs.push_back({c,0x3b000000}); // 2^-9
        c.a[0] = 0x81; gs.push_back({c,0xbb000000});
        c = {}; c.a[0] = 0x7e; c.b[0] = 0x38; gs.push_back({c,0x43e00000}); // 448
        c.b[0] = 0x7e; gs.push_back({c,bits(200704.f)});
        c = {}; c.c = 1; gs.push_back({c,o.profile == Profile::Ada ? 0u : 1u});
        c.c = 0x80000001u; gs.push_back({c,o.profile == Profile::Ada ? 0u : 0x80000001u});
        c.c = 0x3f800001; gs.push_back({c,o.profile == Profile::Ada ? 0x3f800000u : 0x3f800001u});
        c.c = 0x7f7fffff; gs.push_back({c,o.profile == Profile::Ada ? 0x7f7ffc00u : 0x7f7fffffu});
        c.c = 0xff800000; gs.push_back({c,0xff800000});
        c.a[0] = 0x7f; gs.push_back({c,0x7fffffffu});
        c = {}; c.a[0] = 0xff; c.b[0] = 0; gs.push_back({c,0x7fffffffu});
        c = {}; c.c = 0xff800001; gs.push_back({c,0x7fffffffu});
        // Alignment precision within one group.
        c = {}; c.a[0] = 0x38; c.b[0] = 0x38; c.a[1] = 0xb8; c.b[1] = 0x38;
        c.c = 0x38800000; // 2^-14
        gs.push_back({c,o.profile == Profile::Ada ? 0u : c.c});
        // Group boundary: alignment retains 2^-13, but Ada's intermediate
        // 16+2^-13 result loses it during E8M13 output truncation.
        c = {}; c.a.fill(0x38); c.b.fill(0x38);
        for (int k = 16; k < 32; ++k) c.a[k] = 0xb8;
        c.c = 0x39000000; // 2^-13
        gs.push_back({c,o.profile == Profile::Ada ? 0u : c.c});
        for (size_t j = 0; j < gs.size(); ++j) {
            const auto& g = gs[j];
            const auto actual = catena_mma_fp8_sim::dot(g.first.a.data(),g.first.b.data(),g.first.c,o.profile);
            if (actual != g.second) {
                Tile t; std::copy(g.first.a.begin(),g.first.a.end(),t.a.begin());
                std::copy(g.first.b.begin(),g.first.b.end(),t.bt.begin()); t.c[0] = g.first.c;
                mismatch(t,"golden",j,0,g.second,actual,"fixed expected bits");
            }
        }
        cases("golden",gs.size(),[&](uint64_t i) { return gs[i].first; });
        suite("lane_mapping",32,[&](uint64_t k) {
            Tile t;
            for (int m = 0; m < 16; ++m) t.a[m*32+k] = fp8(m >= 8,0,uint32_t(m%8));
            for (int n = 0; n < 8; ++n) t.bt[n*32+k] = fp8(false,n-4);
            uint32_t out[128]; catena_mma_fp8_sim::tile(t.a.data(),t.bt.data(),t.c.data(),out,o.profile);
            for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
                const uint32_t expected = (m >= 8 ? 0x80000000u : 0) | (uint32_t(n-4+127)<<23) | (uint32_t(m%8)<<20);
                if (out[m*8+n] != expected) mismatch(t,"lane_mapping",k,m*8+n,expected,out[m*8+n],"exact mapping");
            }
            return t;
        });
    }
    void fixtures() {
        if (o.fixtures.empty()) return;
        std::ifstream in(o.fixtures); std::string magic, model, word;
        uint64_t count;
        if (!(in >> magic >> model >> count) || magic != "MMA_FP8_FIXTURES_V1" || parse_profile(model) != o.profile)
            throw std::runtime_error("invalid fixture header/model");
        const auto get = [&](uint64_t limit) {
            if (!(in >> word)) throw std::runtime_error("truncated fixture");
            auto v = number(word,16);
            if (v > limit) throw std::runtime_error("invalid fixture encoding");
            return v;
        };
        std::vector<Case> cs; cs.reserve(size_t(count));
        for (uint64_t i = 0; i < count; ++i) {
            Case c;
            for (auto& x : c.a) x = uint8_t(get(255));
            for (auto& x : c.b) x = uint8_t(get(255));
            c.c = uint32_t(get(0xffffffffu)); const auto expected = uint32_t(get(0xffffffffu));
            const auto actual = mma_fp8::dot(c.a.data(),c.b.data(),c.c,o.profile);
            if (!equal(expected,actual,o.relaxed)) {
                Tile t; std::copy(c.a.begin(),c.a.end(),t.a.begin()); std::copy(c.b.begin(),c.b.end(),t.bt.begin()); t.c[0] = c.c;
                mismatch(t,"python_fixture",i,0,expected,actual,"Python bits");
            }
            cs.push_back(c);
        }
        if (in >> word) throw std::runtime_error("trailing fixture data");
        cases("python_fixture",count,[&](uint64_t i) { return cs[size_t(i)]; });
    }
    void run() {
        if (!o.replay.empty()) {
            suite("replay",1,[&](uint64_t) { return read(o.replay).tile; }); return;
        }
        {
            goldens(); fixtures();
            const uint8_t vals[] = {0,0x80,1,0x87,8,0x88,0x38,0xb8,0x78,0x7e,0xfe,0x7f,0xff};
            const uint32_t accum[] = {0,0x80000000,1,0x807fffff,0x00800000,0x80800000,
                0x3f800001,0xbf800001,0x39000000,0x38800000,0x7f7fffff,0xff7fffff,
                0x7f800000,0xff800000,0x7fc00001,0xff800001,0x7fffffff};
            cases("special_values",13ull*13*13*13*17,[&](uint64_t i) {
                Case c; c.c = accum[i%17]; i/=17;
                c.a[0]=vals[i%13]; i/=13; c.b[0]=vals[i%13]; i/=13;
                c.a[16]=vals[i%13]; i/=13; c.b[16]=vals[i%13]; return c;
            });
            cases("all_operand_pairs",256ull*256*4,[&](uint64_t i) {
                Case c; const int positions[] = {0,15,16,31}; const int k = positions[i%4]; i/=4;
                c.a[k] = uint8_t(i/256); c.b[k] = uint8_t(i%256); c.c = accum[i%17]; return c;
            });
            for (int role = 0; role < 2; ++role) {
                cases("all_encodings_role_"+std::to_string(role),256ull*8*32,[&](uint64_t i) {
                    Case c; const int k = int(i%32); i/=32; const int partner = int(i%8); i/=8;
                    const uint8_t partners[] = {0,1,8,0x38,0xb8,0x78,0x7e,0x7f};
                    c.a[k] = role == 0 ? uint8_t(i) : partners[partner];
                    c.b[k] = role == 1 ? uint8_t(i) : partners[partner];
                    c.c = accum[(i+uint64_t(partner))%17]; return c;
                });
            }
            const int exponents[] = {-150,-149,-140,-139,-138,-127,-126,-125,-26,-25,-24,-23,
                -19,-18,-17,-15,-14,-13,-12,-7,-6,-1,0,1,12,13,14,16,17,18,23,24,25,26,126,127};
            constexpr int exponent_count = sizeof(exponents)/sizeof(exponents[0]);
            cases("alignment_boundaries",32ull*2*exponent_count*3,[&](uint64_t i) {
                Case c; const int delta = int(i%3)-1; i/=3;
                const int e = exponents[i%exponent_count]; i/=exponent_count;
                const bool negative = i%2; i/=2; const int k = int(i%32);
                c.a[k] = fp8(negative,-3); c.b[k] = fp8(false,-3);
                c.a[(k+16)%32] = c.a[k]^128; c.b[(k+16)%32] = c.b[k];
                const double base = std::ldexp(1.,e);
                c.c = uint32_t(int64_t(bits(float(base)))+delta); return c;
            });
            const char* names[] = {"bounded","bits","cancellation","exponents"};
            for (int family = 0; family < 4; ++family) {
                RNG seed{o.seed + uint64_t(family)*0x9e3779b97f4a7c15ull}; const auto initial = seed.state;
                suite(names[family],o.trials,[&](uint64_t) { return random_tile(seed,family); },initial);
            }
        }
        {
            for (int steps : {3,17}) {
                o.replay_iterations = steps;
                RNG r{o.seed+uint64_t(steps)};
                suite("dependent_"+std::to_string(steps),33,[&](uint64_t) { return random_tile(r,0); });
            }
            o.replay_iterations = 1;
        }
    }
    void report(bool passed, const std::string& error) {
        if (o.report.empty()) return;
        std::ofstream out(o.report);
        if (!out) throw std::runtime_error("cannot write report: " + o.report);
        out << "{\n  \"model\": " << json(name(o.profile))
            << ",\n  \"source_sha256\": " << json(MMA_SOURCE_SHA256)
            << ",\n  \"compiler\": " << json(__VERSION__)
            << ",\n  \"device\": " << json(device) << ",\n  \"architecture\": " << json(architecture)
            << ",\n  \"cuda_build_target\": " << (MMA_CUDA ? json(MMA_CUDA_TARGET) : "null")
            << ",\n  \"native_binary_version\": " << native_binary_version
            << ",\n  \"native_ptx_version\": " << native_ptx_version
            << ",\n  \"passed\": " << (passed ? "true" : "false")
            << ",\n  \"strict_nan\": " << (o.relaxed ? "false" : "true")
            << ",\n  \"hardware_verified\": " << (passed && hardware_outputs ? "true" : "false")
            << ",\n  \"cpu_outputs\": " << cpu_outputs << ",\n  \"reference_outputs\": " << reference_outputs
            << ",\n  \"gpu_outputs\": " << gpu_outputs << ",\n  \"hardware_outputs\": " << hardware_outputs
            << ",\n  \"error\": " << json(error) << ",\n  \"suites\": [";
        for (size_t i = 0; i < suites.size(); ++i) {
            const auto& s = suites[i];
            out << (i ? "," : "") << "\n    {\"name\": " << json(s.name) << ", \"seed\": " << s.seed
                << ", \"tiles\": " << s.tiles << ", \"outputs\": " << s.outputs
                << ", \"input_hash_fnv1a64\": " << json(std::to_string(s.input_hash))
                << ", \"output_hash_fnv1a64\": " << json(std::to_string(s.output_hash)) << '}';
        }
        out << "\n  ]\n}\n";
        if (!out) throw std::runtime_error("failed writing report");
    }
};
} // namespace app
int main(int argc, char** argv) {
    try {
        if (std::fesetround(FE_TONEAREST)) throw std::runtime_error("cannot set host rounding mode");
        app::Runner runner(app::options(argc,argv));
        try {
            runner.initialize(); runner.run(); runner.report(true,"");
        } catch (const std::exception& e) {
            runner.report(false,e.what()); throw;
        }
        std::cout << "Passed " << app::name(runner.o.profile) << " on " << runner.device
                  << "; hardware outputs checked: " << runner.hardware_outputs << '\n';
        return 0;
    } catch (const app::ValidationFailure& e) { std::cerr << e.what() << '\n'; return 1;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 2; }
}
