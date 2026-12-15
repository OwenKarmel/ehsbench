// Included inside launch.cpp's anonymous namespace. The pinned TGS solver
// submits position iterations as contiguous launches on one stream. Batch
// those launches without changing the partition barriers or solver math.
std::atomic<uint64_t> graphSteps{0}, graphIterations{0}, multiIterations{0};

struct PartitionGraphs {
    struct Layout {
        unsigned count = 0, bytes = 0, phase = 0;
        unsigned sizes[24]{};
    };
    struct Call {
        CUfunction f;
        unsigned gx, gy, gz, bx, by, bz, sm;
        const Layout* layout;
        alignas(16) char data[256];

        void unpack(void** args) {
            char* ptr = data;
            for (unsigned i = 0; i < layout->count; ++i) {
                args[i] = ptr;
                ptr += layout->sizes[i];
            }
        }
    };
    struct Entry {
        CUgraphExec exec = nullptr;
        uint64_t last = 0;
    };
    // Contact layouts recur during grasping. Keep several complete sets
    // of iterations, keyed by all launch dimensions and parameter bytes.
    std::unordered_map<std::string, Entry> cache;
    uint64_t clock = 0;
    std::unordered_map<CUfunction, Layout> layouts;
    Call batch[64];
    unsigned count = 0, partitions = 0;
    bool active = false, used = false, ready = false;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    std::string key;

    void clear() {
        for (auto& item : cache)
            if (item.second.exec) cuGraphExecDestroy(item.second.exec);
        cache.clear();
        layouts.clear();
        active = false;
        count = partitions = 0;
        key.clear();
        context = nullptr;
    }

    void begin(CUstream st, bool atBoundary = false) {
        CUcontext current;
        CUstreamCaptureStatus capture;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
            cuStreamIsCapturing(st, &capture) != CUDA_SUCCESS || capture != CU_STREAM_CAPTURE_STATUS_NONE) {
            stockCalls++;
            lastReason = 64;
            return;
        }
        if (current != context) clear();
        context = current;
        ready = atBoundary;
        active = true;
        stream = st;
        used = false;
    }

    bool append(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                unsigned by, unsigned bz, unsigned sm, void** args, unsigned phase) {
        if (count == 64) return false;
        auto [it, fresh] = layouts.try_emplace(f);
        auto& layout = it->second;
        if (fresh) {
            layout.phase = phase;
            for (unsigned j = 0; j <= 24; ++j) {
                size_t offset, bytes;
                auto result = cuFuncGetParamInfo(f, j, &offset, &bytes);
                if (result == CUDA_ERROR_INVALID_VALUE) break;
                if (result != CUDA_SUCCESS || j == 24 || bytes > 256 - layout.bytes) {
                    layout.count = 0;
                    break;
                }
                layout.sizes[j] = bytes;
                layout.bytes += bytes;
                ++layout.count;
            }
        }
        if (!layout.count) return false;
        auto& c = batch[count++];
        c.f = f;
        c.layout = &layout;
        c.gx = gx; c.gy = gy; c.gz = gz;
        c.bx = bx; c.by = by; c.bz = bz; c.sm = sm;
        char* ptr = c.data;
        for (unsigned i = 0; i < layout.count; ++i) {
            std::memcpy(ptr, args[i], layout.sizes[i]);
            ptr += layout.sizes[i];
        }
        key.append(reinterpret_cast<const char*>(&c), offsetof(Call, sm) + sizeof(sm));
        key.append(c.data, layout.bytes);
        return true;
    }

    // After the last partition, PhysX updates two disjoint sets of bodies.
    // Rigid averaging and static contacts use rigid slab indices. Articulation
    // reference counts start after those indices, and self/static constraints
    // have their own batch ranges. Only split the two known suffixes. Both
    // leaves finish before the next iteration on the submitting stream.
    unsigned splitPoint() const {
        constexpr unsigned withStatic[] = {6, 7, 8, 9, 10, 11, 12, 13};
        constexpr unsigned withoutStatic[] = {6, 7, 8, 9, 12, 13};
        auto matches = [&](const unsigned* pattern, unsigned size) {
            if (count <= size) return false;
            for (unsigned j = 0; j < size; ++j)
                if (batch[count - size + j].layout->phase != pattern[j]) return false;
            return true;
        };
        if (matches(withStatic, 8)) return count - 8;
        if (matches(withoutStatic, 6)) return count - 6;
        return count;
    }

    CUgraphExec build() {
        CUgraph graph{};
        if (cuGraphCreate(&graph, 0) != CUDA_SUCCESS) return nullptr;
        CUgraphNode last{}, rigid{}, articulation{};
        unsigned split = splitPoint();
        CUgraphExec exec{};
        for (unsigned j = 0; j < count; ++j) {
            auto& c = batch[j];
            void* args[24];
            c.unpack(args);
            CUDA_KERNEL_NODE_PARAMS p{};
            p.func = c.f;
            p.gridDimX = c.gx; p.gridDimY = c.gy; p.gridDimZ = c.gz;
            p.blockDimX = c.bx; p.blockDimY = c.by; p.blockDimZ = c.bz;
            p.sharedMemBytes = c.sm;
            p.kernelParams = args;
            CUgraphNode node;
            if (j == split) rigid = articulation = last;
            unsigned phase = c.layout->phase;
            bool rigidBody = phase == 6 || (phase >= 10 && phase <= 12);
            auto& previous = j < split ? last : (rigidBody ? rigid : articulation);
            if (cuGraphAddKernelNode(&node, graph, j ? &previous : nullptr, j ? 1 : 0, &p) != CUDA_SUCCESS) {
                cuGraphDestroy(graph);
                return nullptr;
            }
            previous = node;
        }
        auto status = cuGraphInstantiate(&exec, graph, 0);
        cuGraphDestroy(graph);
        return status == CUDA_SUCCESS ? exec : nullptr;
    }

    // Defer only complete, contiguous position iterations. An unexpected
    // launch flushes the prefix before it can observe any of its outputs.
    CUresult observe(Launch launch, CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                     unsigned bx, unsigned by, unsigned bz, unsigned sm, CUstream st,
                     void** args, void** extra, bool& consumed) {
        const char* name = nullptr;
        if (st == stream && args && !extra && cuFuncGetName(&name, f) == CUDA_SUCCESS && name) {
            bool start = !std::strcmp(name, phases[0]);
            bool end = !std::strcmp(name, phases[cycle - 1]);
            if (!ready && !start && std::strcmp(name, "initializeSolverVelocitiesTGS") &&
                std::strcmp(name, "concludeBlocksTGS")) {
                ready = end;
                return CUDA_SUCCESS;
            }
            if (ready && start == (count == 0)) {
                for (unsigned phase = 0; phase < cycle; ++phase) {
                    if (std::strcmp(name, phases[phase])) continue;
                    if (!append(f, gx, gy, gz, bx, by, bz, sm, args, phase)) break;
                    consumed = true;
                    if (!std::strcmp(name, "solveBlockUnified")) ++partitions;
                    return end ? submit(launch, true) : CUDA_SUCCESS;
                }
            }
        }
        active = false;
        if (!used) {
            stockCalls++;
            // A cold cache runs the original kernels on first observation.
            lastReason = ready && !count ? 512 : 64;
        }
        return count ? submit(launch, false) : CUDA_SUCCESS;
    }

    CUresult submit(Launch launch, bool complete) {
        CUgraphExec exec = nullptr;
        if (complete) {
            auto [it, fresh] = cache.try_emplace(key);
            auto& e = it->second;
            e.last = ++clock;
            if (!fresh && !e.exec) e.exec = build();
            exec = e.exec;
            if (cache.size() > 512) {
                auto oldest = cache.begin();
                for (auto i = cache.begin(); i != cache.end(); ++i)
                    if (i->second.last < oldest->second.last) oldest = i;
                if (oldest->second.exec) cuGraphExecDestroy(oldest->second.exec);
                cache.erase(oldest);
            }
        }
        unsigned n = count;
        count = 0;
        key.clear();
        bool multi = partitions > 1;
        partitions = 0;
        if (exec) {
            CHECK(cuGraphLaunch(exec, stream));
            ++graphIterations;
            if (multi) ++multiIterations;
            if (!used) {
                used = true;
                ++graphSteps;
            }
        } else {
            for (unsigned i = 0; i < n; ++i) {
                auto& c = batch[i];
                void* args[24];
                c.unpack(args);
                CHECK(launch(c.f, c.gx, c.gy, c.gz, c.bx, c.by, c.bz, c.sm, stream, args, nullptr));
            }
        }
        return CUDA_SUCCESS;
    }
};
thread_local PartitionGraphs graphs;
