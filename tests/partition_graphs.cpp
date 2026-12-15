// Exercise the production dispatch hook against small, order-sensitive CUDA
// kernels. Run with tools/realtime/run.sh after building the accelerator.
#include <cuda.h>
#include <cassert>
#include <cstdint>
#include <dlfcn.h>
#include <string>

int main() {
    auto enable = reinterpret_cast<void (*)(const char*)>(dlsym(RTLD_DEFAULT, "ehsEnable"));
    auto stats = reinterpret_cast<void (*)(uint64_t*)>(dlsym(RTLD_DEFAULT, "ehsGraphStats"));
    assert(enable && stats);
    assert(cuInit(0) == CUDA_SUCCESS);
    CUcontext context;
    assert(cuDevicePrimaryCtxRetain(&context, 0) == CUDA_SUCCESS);
    assert(cuCtxSetCurrent(context) == CUDA_SUCCESS);
    CUstream stream;
    assert(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS);
    CUdeviceptr data;
    assert(cuMemAlloc(&data, 8) == CUDA_SUCCESS);
    assert(cuMemsetD32(data, 0, 2) == CUDA_SUCCESS);

    const char* names[] = {"initializeSolverVelocitiesTGS", "applyTGSSubstepGravity",
                           "artiApplyTgsSubstepForces", "solveBlockUnified",
                           "stepArticulation1TTGS", "concludeBlocksTGS", "unexpected",
                           "computeAverageSolverBodyVelocityTGS",
                           "artiPropagateRigidImpulsesAndSolveSelfConstraintsTGS1T",
                           "artiSolveInternalTendonAndMimicJointConstraints1T",
                           "artiSolveInternalConstraintsTGS1T", "solveStaticBlockTGS",
                           "propagateStaticSolverBodyVelocitiesTGS",
                           "propagateAverageSolverBodyVelocityTGS"};
    std::string src = ".version 8.0\n.target sm_80\n.address_size 64\n";
    for (auto name : names) {
        src += std::string(".visible .entry ") + name + R"(
        (.param .u64 addr, .param .u32 value, .param .align 4 .b8 unused[12]) {
            .reg .u64 ptr;
            .reg .u32 a,b;
            ld.param.u64 ptr, [addr];
            ld.param.u32 a, [value];
            ld.global.u32 b, [ptr];
            mad.lo.u32 b, b, 31, a;
            st.global.u32 [ptr], b;
            ret;
        }
        )";
    }
    CUmodule mod;
    assert(cuModuleLoadData(&mod, src.c_str()) == CUDA_SUCCESS);
    enable(".");
    unsigned expected[2]{};
    auto call = [&](unsigned index, uint64_t value, unsigned body = 0) {
        CUfunction f;
        assert(cuModuleGetFunction(&f, mod, names[index]) == CUDA_SUCCESS);
        unsigned unused[3]{};
        CUdeviceptr target = data + 4 * body;
        void* args[] = {&target, &value, unused};
        assert(cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS);
        expected[body] = expected[body] * 31 + value;
    };
    for (unsigned n : {8, 8, 2, 2, 3}) {
        call(0, 0);
        for (unsigned i = 0; i < 4; ++i) {
            call(1, 1);
            call(2, 2);
            for (unsigned j = 0; j < n; ++j) call(3, j + i);
            if (n == 3 && i == 2) call(6, 42);
            // Independent rigid and articulation updates after the solve.
            call(7, 7, 1);
            call(8, 8);
            call(9, 9);
            call(10, 10);
            if (n == 8) {
                call(11, 11, 1);
                call(12, 12, 1);
            }
            call(13, 13, 1);
            call(4, 4);
        }
        call(5, 5);
        unsigned actual[2];
        assert(cuStreamSynchronize(stream) == CUDA_SUCCESS);
        assert(cuMemcpyDtoH(actual, data, sizeof(actual)) == CUDA_SUCCESS);
        assert(actual[0] == expected[0] && actual[1] == expected[1]);
    }
    uint64_t counts[3];
    stats(counts);
    assert(counts[0] == 2 && counts[1] == 6 && counts[2] == 6);
    enable(nullptr);
    cuModuleUnload(mod);
    cuMemFree(data);
    cuStreamDestroy(stream);
    cuDevicePrimaryCtxRelease(0);
}
