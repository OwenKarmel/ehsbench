// Opt-in, process-local adapter for the pinned Isaac Sim GPU plugin.
// No hooks are active until the Python entry point checks the SDK and enables them.
#include <cuda.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <string>
#include <cstddef>
#include <unordered_map>

namespace {
using Launch = decltype(&cuLaunchKernel);
std::atomic<bool> enabled{false}, clearTopology{true};
std::atomic<uint64_t> midphaseCalls{0}, meshCalls{0}, fusedCalls{0}, stockCalls{0}, lastReason{0};
std::string directory;

template <class T> T arg(void** args, int i) {
    T value;
    std::memcpy(&value, args[i], sizeof(value));
    return value;
}

#define CHECK(call)                                                                                          \
    do {                                                                                                     \
        CUresult status = (call);                                                                            \
        if (status != CUDA_SUCCESS) {                                                                        \
            const char* name = nullptr;                                                                      \
            cuGetErrorName(status, &name);                                                                   \
            std::fprintf(stderr, "EHSBench CUDA failure in %s (%s)\n", #call, name ? name : "unknown");      \
            return status;                                                                                   \
        }                                                                                                    \
    } while (0)

struct Inputs {
    CUdeviceptr articulation, core, shared;
    float gravity[3];
    int loops;
    float bias, invDt;
};
static_assert(sizeof(Inputs) == 48);

constexpr const char* phases[] = {"applyTGSSubstepGravity",
                                  "artiApplyTgsSubstepForces",
                                  "artiPropagateImpulses2TGS",
                                  "artiPropagateVelocityTGS",
                                  "markActiveSlabTGS",
                                  "solveBlockUnified",
                                  "computeAverageSolverBodyVelocityTGS",
                                  "artiPropagateRigidImpulsesAndSolveSelfConstraintsTGS1T",
                                  "artiSolveInternalTendonAndMimicJointConstraints1T",
                                  "artiSolveInternalConstraintsTGS1T",
                                  "solveStaticBlockTGS",
                                  "propagateStaticSolverBodyVelocitiesTGS",
                                  "propagateAverageSolverBodyVelocityTGS",
                                  "stepArticulation1TTGS"};
constexpr const char* asleep[] = {"applyTGSSubstepGravity",
                                  "markActiveSlabTGS",
                                  "solveWholeIslandTGS",
                                  "computeAverageSolverBodyVelocityTGS",
                                  "solveStaticBlockTGS",
                                  "propagateStaticSolverBodyVelocitiesTGS",
                                  "propagateAverageSolverBodyVelocityTGS"};
constexpr unsigned cycle = sizeof(phases) / sizeof(*phases);
constexpr const char* meshKernels[] = {"computeCandidates", "indexCandidates", "filterCandidates",
                                       "assignContacts",    "firstReduce",     "reducePatches",
                                       "emitContacts"};

// PhysX submits the solver from one thread to one CUDA stream. Cache modules
// by CUDA context, since the Kit renderer may also have an active context.
struct Kernels {
    CUcontext context = nullptr;
    CUmodule mesh = nullptr, solver = nullptr, midphase = nullptr;
    CUfunction listTriangles = nullptr, testTriangles = nullptr, countTriangles = nullptr,
               emitTriangles = nullptr, orderTriangles = nullptr, correlatePairs = nullptr;
    CUfunction tree = nullptr, walls = nullptr, review = nullptr;
    CUfunction projCount = nullptr, projOrder = nullptr;
    CUfunction stages[7]{}, inspect = nullptr, solve = nullptr;
    CUdeviceptr treeStorage = 0;
    CUdeviceptr workspace = 0, plan = 0, topology = 0;
    CUdeviceptr convexWork = 0, overlap = 0, transforms = 0;
    CUfunction capture = nullptr;
    float bias = 0;
    bool prepared = false;
    CUstream aux = nullptr;
    CUevent ready = nullptr, finished = nullptr;
    CUresult init() {
        CUcontext current;
        CHECK(cuCtxGetCurrent(&current));
        if (current == context && solve) return CUDA_SUCCESS;
        if (context && current != context) return CUDA_ERROR_INVALID_CONTEXT;
        context = current;
        CHECK(cuModuleLoad(&mesh, (directory + "/mesh.cubin").c_str()));
        CHECK(cuModuleLoad(&midphase, (directory + "/midphase.cubin").c_str()));
        CHECK(cuModuleGetFunction(&listTriangles, midphase, "listTriangles"));
        CHECK(cuModuleGetFunction(&testTriangles, midphase, "testTriangles"));
        CHECK(cuModuleGetFunction(&countTriangles, midphase, "countTriangles"));
        CHECK(cuModuleGetFunction(&emitTriangles, midphase, "emitTriangles"));
        CHECK(cuModuleGetFunction(&orderTriangles, midphase, "orderTriangles"));
        CHECK(cuModuleGetFunction(&correlatePairs, midphase, "correlatePairs"));
        CHECK(cuModuleLoad(&solver, (directory + "/solver.cubin").c_str()));
        for (int j = 0; j < 7; j++) CHECK(cuModuleGetFunction(&stages[j], mesh, meshKernels[j]));
        CHECK(cuModuleGetFunction(&capture, mesh, "capturePair"));
        CHECK(cuModuleGetFunction(&inspect, solver, "inspect"));
        CHECK(cuModuleGetFunction(&solve, solver, "solve"));
        CHECK(cuModuleGetFunction(&review, solver, "inspectTree"));
        CHECK(cuModuleGetFunction(&tree, solver, "solveTree"));
        CHECK(cuModuleGetFunction(&projCount, solver, "countProjections"));
        CHECK(cuModuleGetFunction(&projOrder, solver, "orderProjections"));
        CHECK(cuModuleGetFunction(&walls, solver, "solveWalls"));
        CHECK(cuFuncSetAttribute(tree, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 100352));
        CHECK(cuFuncSetAttribute(walls, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 100352));
        CHECK(cuFuncSetAttribute(solve, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 100352));
        CHECK(cuStreamCreate(&aux, CU_STREAM_NON_BLOCKING));
        CHECK(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING));
        CHECK(cuEventCreate(&finished, CU_EVENT_DISABLE_TIMING));
        CHECK(cuMemAlloc(&overlap, 1));
        CHECK(cuMemsetD8(overlap, 1, 1));
        CHECK(cuMemAlloc(&convexWork, 16 << 20));
        CHECK(cuMemAlloc(&workspace, 16 << 20));
        CHECK(cuMemAlloc(&plan, 4096));
        CHECK(cuMemAlloc(&treeStorage, 1024 << 10));
        CHECK(cuMemAlloc(&topology, 4 << 20));
        return CUDA_SUCCESS;
    }
    CUresult triangles(Launch launch, CUstream st, void** args) {
        CHECK(init());
        unsigned n = arg<unsigned>(args, 0);
        void* p[17];
        std::memcpy(p, args, 15 * sizeof(void*));
        p[15] = &convexWork;
        p[16] = &topology;
        if (clearTopology.exchange(false)) CHECK(cuMemsetD8Async(topology, 0, 4 << 20, st));
        midphaseCalls++;
        CHECK(launch(listTriangles, (n + 1) / 2, 1, 1, 32, 2, 1, 0, st, p, nullptr));
        CHECK(launch(testTriangles, 128, n, 1, 256, 1, 1, 0, st, p, nullptr));
        CHECK(launch(countTriangles, n, 1, 1, 512, 1, 1, 0, st, p, nullptr));
        CHECK(launch(emitTriangles, 128, n, 1, 256, 1, 1, 0, st, p, nullptr));
        return CUDA_SUCCESS;
    }
    CUresult candidates(Launch launch, CUstream st, void** p) {
        constexpr unsigned grid[] = {256, 2, 128, 1, 1536, 128};
        constexpr unsigned block[] = {256, 256, 256, 1024, 256, 32};
        for (int j = 0; j < 6; j++)
            CHECK(launch(stages[j], grid[j], j == 0 ? 2 : 1, 1, block[j], 1, 1, 0, st, p, nullptr));
        return CUDA_SUCCESS;
    }

    // Overlap SDF candidate generation with fetch and the next broad
    // phase. All reads are from a private snapshot and immutable meshes.
    CUresult afterUpdate(Launch launch, CUstream st) {
        void* get[] = {&transforms, &workspace};
        CHECK(launch(capture, 1, 1, 1, 32, 1, 1, 0, st, get, nullptr));
        CHECK(cuEventRecord(ready, st));
        CHECK(cuStreamWaitEvent(aux, ready, 0));
        CUdeviceptr zero = 0;
        unsigned n = 1;
        void* p[21];
        for (auto& v : p) v = &zero;
        p[0] = &n;
        p[6] = &overlap;
        p[19] = &bias;
        p[20] = &workspace;
        CHECK(candidates(launch, aux, p));
        CHECK(cuEventRecord(finished, aux));
        prepared = true;
        transforms = 0;
        return CUDA_SUCCESS;
    }

    CUresult collide(Launch launch, CUstream stream, void** args) {
        CHECK(init());
        void* params[21];
        std::memcpy(params, args, 20 * sizeof(void*));
        params[20] = &workspace;
        if (prepared) {
            CHECK(cuStreamWaitEvent(stream, finished, 0));
            prepared = false;
        } else {
            CHECK(candidates(launch, stream, params));
        }
        CHECK(launch(stages[6], 1, 1, 1, 1024, 1, 1, 0, stream, params, nullptr));
        transforms = arg<CUdeviceptr>(args, 2);
        bias = arg<float>(args, 19);
        meshCalls++;
        return CUDA_SUCCESS;
    }
    void stop() {
        if (prepared) cuStreamSynchronize(aux);
        prepared = false;
        transforms = 0;
    }
};

Kernels kernels;
#include "partitions.hpp"

struct Sequence {
    CUstream stream = nullptr;
    CUfunction order[cycle]{};
    Inputs in{};
    unsigned phase = 0, remaining = 0, length = cycle;
    bool prepared = false;

    // Learn and check the exact iteration sequence on the first iteration
    // every step. PhysX still performs that iteration and the last one, all
    // writeback, the velocity solve, and every collision/preparation stage.
    bool observe(const char* name, CUfunction f, CUstream st, void** args) {
        if (!std::strcmp(name, "initializeSolverVelocitiesTGS")) {
            prepared = true;
            length = cycle;
            stream = st;
            phase = 0;
            return false;
        }
        if (!prepared || st != stream) return false;
        if (!phase && std::strcmp(name, phases[0])) {
            if (!std::strcmp(name, "concludeBlocksTGS")) prepared = false;
            return false;
        }
        if (phase == length) {
            prepared = false;
            if (f != order[0]) return false;
            return true;
        }
        if (phase == 1 && !std::strcmp(name, asleep[1])) {
            in.articulation = 0;
            length = sizeof(asleep) / sizeof(*asleep);
        }
        if (std::strcmp(name, (length == cycle ? phases : asleep)[phase])) {
            prepared = false;
            if (length == cycle && phase >= 2) graphs.begin(st, !std::strcmp(name, phases[cycle - 1]));
            else {
                stockCalls++;
                lastReason = 64;
            }
            return false;
        }
        bool ok = true;
        if (phase && length != cycle) {
            if (phase == 4) ok = arg<unsigned>(args, 4) == 16;
        } else
            switch (phase) {
            case 0:
                in.core = arg<CUdeviceptr>(args, 0);
                in.shared = arg<CUdeviceptr>(args, 1);
                std::memcpy(in.gravity, args[2], sizeof(in.gravity));
                in.loops = 0;
                break;
            case 1:
                in.articulation = arg<CUdeviceptr>(args, 0);
                break;
            case 9:
                in.invDt = arg<float>(args, 2);
                in.bias = arg<float>(args, 5);
                ok = arg<CUdeviceptr>(args, 0) == in.articulation && !arg<bool>(args, 3) &&
                     arg<float>(args, 4) == 0.f && arg<CUdeviceptr>(args, 9) == in.shared &&
                     arg<bool>(args, 10) && arg<bool>(args, 11) && arg<bool>(args, 12) &&
                     arg<unsigned>(args, 13) == 1 && arg<bool>(args, 14);
                break;
            case 10:
                ok = arg<unsigned>(args, 4) == 16;
                break;
            }
        if (!ok) {
            prepared = false;
            if (length == cycle) graphs.begin(st);
            else {
                stockCalls++;
                lastReason = 128;
            }
            return false;
        }
        order[phase++] = f;
        return false;
    }
};

thread_local Sequence seq;

CUresult dispatch(Launch launch, CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                  unsigned by, unsigned bz, unsigned sm, CUstream st, void** args, void** extra) {
    if (graphs.active) {
        bool consumed = false;
        CHECK(graphs.observe(launch, f, gx, gy, gz, bx, by, bz, sm, st, args, extra, consumed));
        if (consumed) return CUDA_SUCCESS;
    }
    if (args && !extra && enabled.load(std::memory_order_relaxed)) {
        if (seq.remaining && st == seq.stream) {
            if (f != seq.order[seq.phase]) {
                std::fprintf(stderr, "EHSBench unexpected PhysX solver launch while processing %s\n",
                             (seq.length == cycle ? phases : asleep)[seq.phase]);
                return CUDA_ERROR_INVALID_VALUE;
            }
            if (++seq.phase == seq.length) seq.phase = 0;
            --seq.remaining;
            return CUDA_SUCCESS;
        }
        const char* name = nullptr;
        if (cuFuncGetName(&name, f) == CUDA_SUCCESS && name) {
            if (gx == 32 && gy == 3 && gz == 1 && bx == 1024 && by == 1 && bz == 1 && !sm) {
                const bool count = !std::strcmp(name, "radixSortMultiBlockLaunchWithCount");
                if (count || !std::strcmp(name, "radixSortMultiCalculateRanksLaunchWithCount")) {
                    unsigned n = arg<unsigned>(args, 1), bit = arg<unsigned>(args, 2);
                    if (n && n <= 4096 && !(n % 4) && bit <= 28 && !(bit % 4)) {
                        CHECK(kernels.init());
                        return launch(count ? kernels.projCount : kernels.projOrder, 3, 1, 1, n <= 512 ? 512 : 1024,
                                      1, 1, 0, st, args, nullptr);
                    }
                }
            }
            if (gy == 1 && gz == 1 && bx == 32 && by == 2 && bz == 1) {
                if (!std::strcmp(name, "midphaseGeneratePairs") && arg<unsigned>(args, 0) > 0 &&
                    arg<unsigned>(args, 0) <= 16 && gx == (arg<unsigned>(args, 0) + 1) / 2)
                    return kernels.triangles(launch, st, args);
                if (!std::strcmp(name, "convexTrimeshCorrelate") && !sm) {
                    unsigned n = arg<unsigned>(args, 7);
                    if (n && n <= 16 && gx == (n + 1) / 2) {
                        CHECK(kernels.init());
                        return launch(kernels.correlatePairs, n, 1, 1, 32, 16, 1, 0, st, args, nullptr);
                    }
                }
                if (!std::strcmp(name, "sortTriangleIndices") && arg<unsigned>(args, 2) > 0 &&
                    gx == (arg<unsigned>(args, 2) + 1) / 2) {
                    CHECK(kernels.init());
                    return launch(kernels.orderTriangles, arg<unsigned>(args, 2), 1, 1, 512, 1, 1, 0, st,
                                  args, nullptr);
                }
            }
            if (gx == 1 && gy == 1 && gz == 1 && bx == 1024 && by == 1 && bz == 1 &&
                !std::strcmp(name, "triangleTriangleCollision") && arg<unsigned>(args, 0) == 1)
                return kernels.collide(launch, st, args);
            if (!std::strcmp(name, "updateTransformCacheAndBoundArrayLaunch") && kernels.transforms) {
                CHECK(launch(f, gx, gy, gz, bx, by, bz, sm, st, args, extra));
                return kernels.afterUpdate(launch, st);
            }
            if (seq.observe(name, f, st, args)) {
                CHECK(kernels.init());
                void* params[] = {&seq.in, &kernels.plan};
                CHECK(launch(kernels.inspect, 1, 1, 1, 256, 1, 1, 0, st, params, nullptr));
                struct { unsigned reason, loops; } check{};
                CHECK(cuMemcpyDtoHAsync(&check, kernels.plan, sizeof(check), st));
                CHECK(cuStreamSynchronize(st));
                if (!check.reason) {
                    seq.in.loops = check.loops;
                    CHECK(launch(kernels.solve, 3, 1, 1, 256, 1, 1, 100352, st, params, nullptr));
                    seq.remaining = seq.length * seq.in.loops - 1;
                    seq.phase = 1;
                    fusedCalls++;
                    return CUDA_SUCCESS;
                }
                if (seq.length == cycle) {
                    // The first iteration has already finished. Let the
                    // current iteration run normally before batching.
                    graphs.begin(st);
                }
                else {
                    stockCalls++;
                    lastReason = check.reason;
                }
            }
        }
    }
    return launch(f, gx, gy, gz, bx, by, bz, sm, st, args, extra);
}
} // namespace

extern "C" void ehsEnable(const char* path) {
    if (path && !enabled.load()) directory = path;
    if (!path) {
        kernels.stop();
        graphs.clear();
    }
    clearTopology.store(true);
    enabled.store(path != nullptr);
}
extern "C" uint64_t ehsMidphaseCount() { return midphaseCalls.load(); }
extern "C" void ehsStats(uint64_t* out) {
    out[0] = meshCalls.load();
    out[1] = fusedCalls.load();
    out[2] = stockCalls.load();
    out[3] = lastReason.load();
}
extern "C" CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                                           unsigned by, unsigned bz, unsigned sm, CUstream st, void** args,
                                           void** extra) {
    static auto orig = reinterpret_cast<Launch>(dlsym(RTLD_NEXT, "cuLaunchKernel"));
    if (!orig) return CUDA_ERROR_NOT_INITIALIZED;
    return dispatch(orig, f, gx, gy, gz, bx, by, bz, sm, st, args, extra);
}


extern "C" void ehsGraphStats(uint64_t* out) {
    out[0] = graphSteps.load();
    out[1] = graphIterations.load();
    out[2] = multiIterations.load();
}
