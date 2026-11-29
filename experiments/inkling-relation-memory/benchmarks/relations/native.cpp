// A standalone experiment against the pinned, CUDA-enabled XR llama.cpp.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using MemoryReader = int (*)(const float *, int, int, float *);

namespace {
using Clock = std::chrono::steady_clock;

struct Runtime {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    MemoryReader reader = nullptr;
    int tokens = 0;
    int width = 0;
    int layer_visits = 0;
    bool saw_boundary = false;
    std::string error;
    std::vector<float> buffer;
    std::vector<float> delta;
    double addon_ms = 0;

    ~Runtime() {
        if (context != nullptr) {
            llama_free(context);
        }
        if (model != nullptr) {
            llama_model_free(model);
        }
    }
};

bool read_coda_boundary(ggml_tensor * tensor, bool ask, void * opaque) {
    auto & run = *static_cast<Runtime *>(opaque);
    const bool boundary = std::strcmp(tensor->name, "inkling_xr_pass_3_of_3_6_18_24") == 0;
    if (ask) {
        return boundary && run.reader != nullptr;
    }
    if (!boundary || run.reader == nullptr) {
        return true;
    }
    const auto begin = Clock::now();
    if (run.saw_boundary || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
            tensor->ne[0] != run.width || tensor->ne[1] != run.tokens || tensor->ne[2] != 1) {
        run.error = "unexpected pre-coda activation shape, type, or duplicate callback";
        return false;
    }
    run.saw_boundary = true;
    run.buffer.resize(size_t(run.tokens) * run.width);
    run.delta.resize(run.width);
    ggml_backend_tensor_get(tensor, run.buffer.data(), 0, run.buffer.size() * sizeof(float));
    const int decision = run.reader(run.buffer.data(), run.tokens, run.width, run.delta.data());
    if (decision < 0) {
        run.error = "learned memory callback failed";
        return false;
    }
    if (decision > 0) {
        const size_t offset = size_t(run.tokens - 1) * run.width;
        for (int i = 0; i < run.width; ++i) {
            if (!std::isfinite(run.delta[i])) {
                run.error = "learned memory returned a nonfinite residual";
                return false;
            }
            run.buffer[offset + i] += run.delta[i];
        }
        ggml_backend_tensor_set(tensor, run.buffer.data() + offset, offset * sizeof(float),
                                run.width * sizeof(float));
    }
    run.addon_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    return true;
}

void report_error(const std::string & error, char * out, int capacity) {
    if (out && capacity > 0) {
        std::snprintf(out, capacity, "%s", error.c_str());
    }
}
}

extern "C" void * inkling_relation_load(const char * model_path, const char * cpu, const char * cuda,
                                        int ctx, char * error, int capacity) {
    try {
        if (std::getenv("INKLING_XR_TRACE") == nullptr) {
            setenv("INKLING_XR_TRACE", "1", 1);
        }
        if (ggml_backend_load(cpu) == nullptr || ggml_backend_load(cuda) == nullptr ||
                !llama_supports_gpu_offload()) {
            throw std::runtime_error("could not load the requested XR CPU and CUDA backends");
        }
        llama_backend_init();
        auto run = std::make_unique<Runtime>();
        auto params = llama_model_default_params();
        params.n_gpu_layers = -1;
        params.split_mode = LLAMA_SPLIT_MODE_NONE;
        params.main_gpu = 0;
        run->model = llama_model_load_from_file(model_path, params);
        if (!run->model) {
            throw std::runtime_error("failed to load the Inkling GGUF");
        }
        run->width = llama_model_n_embd(run->model);
        run->layer_visits = llama_model_n_layer(run->model);
        llama_context_params cfg = llama_context_default_params();
        cfg.n_ctx = ctx;
        cfg.n_batch = 512;
        cfg.n_ubatch = 512;
        cfg.n_seq_max = 1;
        cfg.n_threads = 4;
        cfg.n_threads_batch = 4;
        cfg.cb_eval = read_coda_boundary;
        cfg.cb_eval_user_data = run.get();
        run->context = llama_init_from_model(run->model, cfg);
        if (!run->context || run->width != 2304) {
            throw std::runtime_error("failed to create the expected Inkling context");
        }
        return run.release();
    } catch (const std::exception & failure) {
        report_error(failure.what(), error, capacity);
        return nullptr;
    }
}

extern "C" int inkling_relation_run(void * runtime, const int32_t * ids, int count,
                                      const int32_t * labels, int label_count, MemoryReader reader,
                                      float * output, double * timing, char * error, int capacity) {
    auto & run = *static_cast<Runtime *>(runtime);
    try {
        if (count < 1 || count > 512 || label_count < 1) {
            throw std::runtime_error("prompt requires one unpadded microbatch and valid label IDs");
        }
        run.error.clear();
        run.tokens = count;
        run.reader = reader;
        run.saw_boundary = false;
        run.addon_ms = 0;
        const auto begin = Clock::now();
        llama_memory_clear(llama_get_memory(run.context), true);
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(run.context), llama_batch_ext_free);
        if (!batch) {
            throw std::runtime_error("could not allocate the prompt batch");
        }
        for (int position = 0; position < count; ++position) {
            const int index = llama_batch_ext_add_token(batch.get(), 0, ids[position]);
            if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &position) ||
                    !llama_batch_ext_set_output_logits(batch.get(), index, position == count - 1)) {
                throw std::runtime_error("failed to prepare the prompt batch");
            }
        }
        const auto code = llama_process(run.context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (!run.error.empty()) {
            throw std::runtime_error(run.error);
        }
        if (code != 0 || (reader != nullptr && !run.saw_boundary)) {
            throw std::runtime_error("native decode failed or did not reach the required boundary");
        }
        const auto logits = llama_get_logits_ith(run.context, -1);
        if (logits == nullptr) {
            throw std::runtime_error("native final layer did not return logits");
        }
        const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(run.model));
        for (int i = 0; i < label_count; ++i) {
            if (labels[i] < 0 || labels[i] >= vocab_size) {
                throw std::runtime_error("label token is outside the model vocabulary");
            }
            output[i] = logits[labels[i]];
        }
        timing[0] = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        timing[1] = run.addon_ms;
        return 0;
    } catch (const std::exception & failure) {
        report_error(failure.what(), error, capacity);
        return -1;
    }
}

extern "C" void inkling_relation_free(void * runtime) {
    delete static_cast<Runtime *>(runtime);
}
