"""Build the EHSBench single-scene kernels and launcher in the Arena environment."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PHYSX = "4f2103c3a9052906296defb12166753450ef787c"
CUDA_ARCHIVES = {
    "cuda_nvcc": ("12.8.93", "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"),
    "cuda_cudart": ("12.8.90", "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"),
    "cuda_cccl": ("12.8.90", "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"),
}


def run(*args):
    subprocess.run(args, check=True)


def get_cuda(cache: Path) -> Path:
    cuda = cache / "cuda-12.8.1"
    if not (cuda / "ready").exists():
        cuda.mkdir(exist_ok=True)
        for package, (version, sha) in CUDA_ARCHIVES.items():
            name = f"{package}-linux-x86_64-{version}-archive.tar.xz"
            url = f"https://developer.download.nvidia.com/compute/cuda/redist/{package}/linux-x86_64/{name}"
            path = cache / name
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                run("curl", "-fSL", "--retry", "3", url, "-o", path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise RuntimeError(f"SHA-256 mismatch for {path}")
            run("tar", "-xJf", path, "--strip-components=1", "-C", cuda)
        (cuda / "ready").touch()
    return cuda


def get_physx(cache: Path) -> Path:
    repo = cache / f"PhysX-{PHYSX[:8]}"
    if not (repo / "physx/source/gpusolver").is_dir():
        run("git", "init", "--quiet", repo)
        run("git", "-C", repo, "sparse-checkout", "set", "physx/include", "physx/source")
        run("git", "-C", repo, "config", "remote.origin.url", "https://github.com/NVIDIA-Omniverse/PhysX.git")
        run("git", "-C", repo, "fetch", "--depth=1", "--filter=blob:none", "origin", PHYSX)
        run("git", "-C", repo, "checkout", "--detach", PHYSX)
    return repo


def fragment(path: Path, first: str, after: str) -> str:
    """Keep the SDK routines in sync with the pinned source, including their floating-point expressions."""
    src = path.read_text()
    start = src.index(first)
    return src[start:src.index(after, start)].rstrip() + "\n"


def headers(src: Path, build: Path):
    mesh = src / "gpunarrowphase/src/CUDA/convexMeshMidphase.cu"
    reduction = src / "gpucommon/src/CUDA/contactReduction.cuh"
    # In the shipped GPU kernel grid coordinates are rounded before the
    # +/- 1 texel gradient offsets and the subtraction of the subgrid origin.
    # Fusing the multiply can change the sampled texel and the contact patch.
    sdf = mesh.with_name("sdfCollision.cuh")
    coords = "PxVec3 f = (clampedGridPt - texture.sdfBoxLower) * texture.invSdfDx;"
    rounded = """const PxVec3 deltaCoord = clampedGridPt - texture.sdfBoxLower;
    PxVec3 f(__fmul_rn(deltaCoord.x, texture.invSdfDx),
             __fmul_rn(deltaCoord.y, texture.invSdfDx),
             __fmul_rn(deltaCoord.z, texture.invSdfDx));"""
    source = sdf.read_text()
    if source.count(coords) != 3:
        raise ValueError("Unexpected PhysX SDF implementation")
    (build / sdf.name).write_text(source.replace(coords, rounded))
    shutil.copyfile(mesh, build / mesh.name)
    args = fragment(mesh, "void triangleTriangleCollision(", "const PxReal clusterBias")
    args = " ".join(args.split("(", 1)[1].split()) + " const PxReal clusterBias, Workspace* __restrict__ ws"
    (build / "mesh.inl").write_text('#include "convexMeshMidphase.cu"\n#define MESH_ARGS ' + args + "\n")
    pair = fragment(mesh, "const PxU32 pairIdx = blockIdx.x;", "if (doFirst)")
    (build / "read_pair.inl").write_text(pair.replace("pairIdx = blockIdx.x", "pairIdx = 0"))
    # Keep cache invalidation, the broad query bounds and the exact
    # triangle-box test from the SDK. Split traversal and leaf testing.
    mid = fragment(mesh, "PxU32 numContactManagers,", "const PxU32 stackSizeBytes")
    mid = " ".join(mid.split()) + " const PxU32 stackSizeBytes, MidPair* work"
    query = fragment(mesh, "const unsigned int idxInWarp = threadIdx.x;", "MidphaseTreeTraverser t(")
    query = query.replace("numNPWorkItems", "numContactManagers").replace("PxU32 nbPairsPerCM = 0;", "")
    test = fragment(mesh, "bool primitiveIntersects = false;", "PxU32 resultWarp =")
    (build / "bounds.inl").write_text(query)
    (build / "triangle.inl").write_text(test)
    (build / "midphase.inl").write_text('#include "convexMeshMidphase.cu"\n#define MID_ARGS ' + mid + "\n")

    # Keep the SDK's correlation routines intact except for mapping a pair
    # to an entire block. Only warp zero runs the original reduction.
    correlation = mesh.with_name("convexMeshCorrelate.cu").read_text()
    original = "threadIdx.y + CORRELATE_WARPS_PER_BLOCK * blockIdx.x"
    if correlation.count(original) != 1:
        raise ValueError("Unexpected PhysX correlate pair indexing")
    code, kernel = correlation.rsplit('extern "C" __global__', 1)
    signature = " ".join(kernel.split("(", 1)[1].split(")", 1)[0].split())
    (build / "correlate.inl").write_text(code.replace(original, "blockIdx.x") +
                                          "#define CORRELATE_ARGS " + signature + "\n")

    # Use the same PhysX clustering logic with fast min/max and bounded unrolling.
    reduce = reduction.read_text()
    reduce = reduce[reduce.index("template<"):reduce.rindex("}")].replace("contactReduce", "rapidReduce")
    reduce = reduce.replace("for (PxReal t =", "#pragma unroll 5\nfor (PxReal t =")
    reduce = reduce.replace("for (int i = 0; i < nbClusters;", "#pragma unroll 5\nfor (int i = 0; i < nbClusters;")
    warp = fragment(mesh, "__device__ void reduceContactsSingleWarp(", "struct PxgPatchWriter")
    reduce += warp.replace("reduceContactsSingleWarp", "reduceSelected").replace("contactReduce2", "rapidReduce2")
    (build / "reduce.inl").write_text(reduce.replace("maxIndex(", "quickMax(").replace("minIndex(", "quickMin("))

    arm = src / "gpuarticulation/src/CUDA"
    core = src / "gpusolver/src/CUDA/solverMultiBlockTGS.cu"
    includes = fragment(core, '#include "PxgCommonDefines.h"', 'extern "C" __host__')
    includes += fragment(arm / "internalConstraints2.cu", '#include "foundation/PxMath.h"', "static const size_t")
    includes += '#include "foundation/PxMathUtils.h"\n'
    includes += fragment(arm / "internalConstraints2.cu",
                         "static __device__ PX_FORCE_INLINE void solveStaticConstraints(PxgArticulationCoreDesc* PX_RESTRICT scDesc, const",
                         "void __device__ accumulateLinkImpulsesAndLinkVelocities")
    (build / "sdk.inl").write_text(includes)


def compile_all(repo: Path, cuda: Path, build: Path, arch: str, tests: bool = False):
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if revision != PHYSX:
        raise ValueError(f"Expected PhysX {PHYSX}, got {revision}")
    nvcc = cuda / "bin/nvcc"
    if "V12.8.93" not in subprocess.check_output([nvcc, "--version"], text=True):
        raise ValueError("Use the matching CUDA 12.8.93 compiler for numerical parity")
    src = repo / "physx/source"
    headers(src, build)
    inc = {src / part / "src/CUDA" for part in ("gpunarrowphase", "gpusolver", "gpuarticulation")}
    for name in ("PhysXArticulationGpu", "PhysXNarrowphaseGpu", "PhysXSolverGpu"):
        cmake = (src / f"compiler/cmakegpu/{name}.cmake").read_text()
        inc.update(src / p for p in re.findall(r"PRIVATE \$\{PHYSX_SOURCE_DIR\}/(\S+)", cmake))
    options = [nvcc, "-std=c++17", f"-arch={arch}", "--use_fast_math", "-lineinfo", "-DNDEBUG", "-D_CONSOLE",
               "-DPX_PHYSX_STATIC_LIB", "-DPX_PHYSX_GPU_STATIC", f"-I{build}", f"-I{src.parent / 'include'}",
               *(f"-I{p}" for p in sorted(inc))]
    for name in ("mesh", "solver", "midphase"):
        print(f"Compiling {name} for {arch}", flush=True)
        run(*options, "-cubin", ROOT / f"{name}.cu", "-o", build / f"{name}.cubin")
    # The toolkit stub provides the driver ABI at link time. At runtime
    # the system loads the host's libcuda.so.1. This also permits CPU-only builds.
    driver = ["-ldl", f"-L{cuda / 'lib/stubs'}", "-lcuda"]
    if tests:
        test_dir = ROOT.parents[1] / "tests"
        run(*options, f"-L{cuda / 'lib'}", test_dir / "correlation.cu", "-o", build / "test-correlation")
        run(*options, f"-L{cuda / 'lib'}", test_dir / "projections.cu", "-o", build / "test-projections")
        run(*options, f"-L{cuda / 'lib'}", test_dir / "tree.cu", "-o", build / "test-tree")
        run("g++", "-std=c++17", f"-I{cuda / 'include'}", test_dir / "partition_graphs.cpp",
            *driver, "-o", build / "test-partitions")
    run("g++", "-std=c++17", "-O3", "-fPIC", "-shared", f"-I{cuda / 'include'}", ROOT / "launch.cpp",
        *driver, "-o", build / "libehsbench.so")
    run("g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off",
        ROOT / "ik.cpp", "-o", build / "libehsik.so")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/ehsbench/build")
    parser.add_argument("--physx", type=Path, help="local checkout of the pinned PhysX revision")
    parser.add_argument("--cuda", type=Path, help="local CUDA 12.8.1 toolkit")
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / ".cache/realtime")
    parser.add_argument("--arch", choices=("sm_120", "sm_89"), default="sm_120",
                        help="sm_120 for the RTX 5060 or sm_89 for Ada. Can cross-compile without the target GPU.")
    parser.add_argument("--with-tests", action="store_true", help="Build the GPU differential tests too")
    args = parser.parse_args()
    cache = args.cache.resolve()
    cache.mkdir(exist_ok=True, parents=True)
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        compile_all(args.physx or get_physx(cache), args.cuda or get_cuda(cache), build, args.arch, args.with_tests)
        (build / "architecture").write_text(args.arch + "\n")
        outputs = ["mesh.cubin", "solver.cubin", "midphase.cubin", "libehsbench.so", "libehsik.so", "architecture"]
        if args.with_tests:
            outputs.extend(["test-correlation", "test-projections", "test-tree", "test-partitions"])
        for name in outputs:
            os.replace(build / name, out / name)
        shutil.copy2(ROOT / "LICENSE-PhysX.txt", out)
    print(f"Built in {out}")


if __name__ == "__main__":
    main()
