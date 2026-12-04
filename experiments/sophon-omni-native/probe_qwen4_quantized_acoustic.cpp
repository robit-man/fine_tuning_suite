// Standalone acoustic-only forward/cached-decode diagnostic for pinned b12973.
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr int width = 2048;
constexpr int context_size = 512;
constexpr int max_audio_rows = 256;
constexpr llama_token audio_pad = 248076;
constexpr std::string_view ggml_revision = "59b716523";
constexpr char ple_key[] = "qwen4exp.ple.image_token_id";
static_assert(GGML_MROPE_SECTIONS == 4);
using Clock = std::chrono::steady_clock;

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

struct Inputs {
    std::vector<llama_token> text;
    std::vector<llama_token> acoustic;
    std::vector<float> a;
    std::vector<float> b;
};

std::vector<llama_token> read_tokens(const std::string & path) {
    require(std::filesystem::file_size(path) <= 16 * 1024, "token input file exceeds its byte limit");
    std::ifstream stream(path);
    require(stream.good(), "cannot open token input");
    std::vector<llama_token> tokens;
    std::string field;
    while (stream >> field) {
        llama_token id = -1;
        auto result = std::from_chars(field.data(), field.data() + field.size(), id);
        require(result.ec == std::errc{} && result.ptr == field.data() + field.size() && id >= 0,
                "token input must contain whitespace-delimited nonnegative token IDs");
        tokens.push_back(id);
    }
    require(stream.eof() && !tokens.empty() && tokens.size() < context_size, "invalid token input length");
    return tokens;
}

std::vector<float> read_embeddings(const std::string & path) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr size_t row_bytes = width * sizeof(float);
    const auto size = std::filesystem::file_size(path);
    require(size > 0 && size <= max_audio_rows * row_bytes && size % row_bytes == 0,
            "expected 1-256 complete little-endian float32 embedding rows of width 2048");
    std::ifstream stream(path, std::ios::binary);
    require(stream.good(), "cannot open embedding input");
    std::vector<float> values(size / sizeof(float));
    for (float & value : values) {
        std::array<unsigned char, 4> bytes{};
        require(bool(stream.read(reinterpret_cast<char *>(bytes.data()), bytes.size())), "truncated embedding input");
        const uint32_t word = uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 |
                              uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
        value = std::bit_cast<float>(word);
        require(std::isfinite(value), "embedding input contains a nonfinite value");
    }
    require(stream.peek() == std::char_traits<char>::eof(), "embedding file grew during read");
    return values;
}

Inputs read_inputs(const std::map<std::string, std::string> & args, int max_new) {
    Inputs inputs;
    inputs.text = read_tokens(args.at("--text-tokens"));
    inputs.acoustic = read_tokens(args.at("--audio-tokens"));
    inputs.a = read_embeddings(args.at("--embeddings-a"));
    inputs.b = read_embeddings(args.at("--embeddings-b"));
    require(std::count(inputs.text.begin(), inputs.text.end(), audio_pad) == 0, "text control contains an audio marker");
    require(std::count(inputs.acoustic.begin(), inputs.acoustic.end(), audio_pad) == 1 &&
                inputs.acoustic.front() != audio_pad && inputs.acoustic.back() != audio_pad,
            "acoustic input requires one audio marker between native text prefix and suffix");
    require(inputs.a.size() == inputs.b.size() && inputs.a != inputs.b,
            "paired embeddings must differ and have equal shapes");
    const size_t prompt_size = inputs.acoustic.size() - 1 + inputs.a.size() / width;
    require(std::max(inputs.text.size(), prompt_size) + size_t(max_new) <= context_size,
            "prompt and cached-decode budget exceed the bounded context");
    return inputs;
}

std::string json_text(std::string_view text) {
    std::string output = "\"";
    for (unsigned char character : text) {
        if (character < 32) {
            char escape[7];
            std::snprintf(escape, sizeof(escape), "\\u%04x", unsigned(character));
            output += escape;
        } else {
            if (character == '"' || character == '\\') {
                output += '\\';
            }
            output += char(character);
        }
    }
    return output + '"';
}

struct ModelInfo {
    uint32_t file_type;
    uint32_t original_ple_marker;
    int64_t tensors;
    int64_t quantized;
};

ModelInfo check_gguf(const std::string & path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    require(bool(file), "cannot read GGUF headers");
    const auto index = [&](const char * key, gguf_type type) {
        const auto found = gguf_find_key(file.get(), key);
        require(found >= 0 && gguf_get_kv_type(file.get(), found) == type, key);
        return found;
    };
    require(std::string_view(gguf_get_val_str(file.get(), index("general.architecture", GGUF_TYPE_STRING))) == "qwen4exp",
            "expected the Qwen4Exp language GGUF");
    const auto order = gguf_find_key(file.get(), "qwen4exp.rope.section_order");
    require(order < 0 || (gguf_get_kv_type(file.get(), order) == GGUF_TYPE_STRING &&
                         std::string_view(gguf_get_val_str(file.get(), order)) == "tyxz"),
            "acoustic coordinate rule requires TYXZ order");
    const auto sections = index("qwen4exp.rope.dimension_sections", GGUF_TYPE_ARRAY);
    require(gguf_get_arr_type(file.get(), sections) == GGUF_TYPE_INT32 &&
                gguf_get_arr_n(file.get(), sections) == GGML_MROPE_SECTIONS,
            "expected four integer IMRoPE sections");
    const int32_t * counts = static_cast<const int32_t *>(gguf_get_arr_data(file.get(), sections));
    require(std::equal(counts, counts + 4, std::array{11, 11, 10, 0}.begin()),
            "expected pinned Qwen4 IMRoPE sections [11,11,10,0]");
    ModelInfo info{gguf_get_val_u32(file.get(), index("general.file_type", GGUF_TYPE_UINT32)),
                   gguf_get_val_u32(file.get(), index(ple_key, GGUF_TYPE_UINT32)),
                   gguf_get_n_tensors(file.get()), 0};
    for (int64_t i = 0; i < info.tensors; ++i) {
        info.quantized += ggml_is_quantized(gguf_get_tensor_type(file.get(), i));
    }
    require(info.quantized > 0, "diagnostic requires actual quantized weight tensors");
    return info;
}

struct LogBuffer {
    std::mutex mutex;
    std::string lines;

    std::string snapshot() {
        const std::lock_guard lock(mutex);
        return lines;
    }
};

void record_log(ggml_log_level level, const char * line, void * data) {
    if (level != GGML_LOG_LEVEL_DEBUG) {
        auto & log = *static_cast<LogBuffer *>(data);
        const std::lock_guard lock(log.mutex);
        std::fputs(line, stderr);
        if (log.lines.size() < 2 * 1024 * 1024) {
            log.lines += line;
        }
    }
}

struct BackendGuard {
    BackendGuard() { llama_backend_init(); }
    ~BackendGuard() {
        llama_backend_free();
        llama_log_set(nullptr, nullptr);
    }
};

struct Step {
    std::vector<float> logits;
    double elapsed_ms;
    llama_pos cache_end;
};

Step process(llama_context * ctx, llama_batch_ext * batch, int row, llama_pos end, int vocab_size) {
    require(llama_batch_ext_set_output_logits(batch, row, true), "cannot request logits");
    const auto start = Clock::now();
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "llama_process decode failed");
    llama_synchronize(ctx);
    const auto position = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    require(position == end, "cache did not advance to expected sequence position");
    const float * logits = llama_get_logits_ith(ctx, row);
    require(logits && std::all_of(logits, logits + vocab_size, [](float value) { return std::isfinite(value); }),
            "missing or nonfinite native logits");
    return {{logits, logits + vocab_size}, std::chrono::duration<double, std::milli>(Clock::now() - start).count(), position};
}

llama_token argmax(const std::vector<float> & logits) {
    return static_cast<llama_token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

llama_token non_eog_argmax(const std::vector<float> & logits, const llama_vocab * vocab) {
    llama_token best = LLAMA_TOKEN_NULL;
    for (size_t i = 0; i < logits.size(); ++i) {
        const auto token = static_cast<llama_token>(i);
        if (!llama_vocab_is_eog(vocab, token) && token != audio_pad && (best == LLAMA_TOKEN_NULL || logits[i] > logits[best])) {
            best = token;
        }
    }
    require(best != LLAMA_TOKEN_NULL, "no common non-terminal cached-decode token");
    return best;
}

struct Probe {
    Step prefill;
    Step shared;
    llama_token shared_input;
    std::vector<llama_token> continuation;
    llama_pos cache_end;
};

Probe run_prompt(llama_context * ctx, const llama_vocab * vocab, const std::vector<llama_token> & tokens,
                 const std::vector<float> & embeddings, int max_new, llama_token shared_input) {
    llama_memory_clear(llama_get_memory(ctx), true);
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1, "prior sequence cache remains resident");
    const int vocab_size = llama_vocab_n_tokens(vocab);
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    int row = -1;
    llama_pos position = 0;
    for (llama_token token : tokens) {
        require(token < vocab_size, "token input exceeds model vocabulary");
        if (token == audio_pad) {
            for (size_t offset = 0; offset < embeddings.size(); offset += width) {
                row = llama_batch_ext_add_embd(batch.get(), 0, {embeddings.data() + offset, 1, width});
                const std::array<llama_pos, 4> slots{position, position, position, 0};
                require(row >= 0 && llama_batch_ext_set_pos(batch.get(), row, slots.data()), "cannot append native embedding row");
                ++position;
            }
        } else {
            row = llama_batch_ext_add_token(batch.get(), 0, token);
            require(row >= 0 && llama_batch_ext_set_pos(batch.get(), row, &position), "cannot append native text token");
            ++position;
        }
    }
    auto prefill = process(ctx, batch.get(), row, position - 1, vocab_size);
    if (shared_input == LLAMA_TOKEN_NULL) {
        shared_input = non_eog_argmax(prefill.logits, vocab);
    }
    auto decode_token = [&](llama_token token) {
        llama_batch_ext_clear(batch.get());
        const int idx = llama_batch_ext_add_token(batch.get(), 0, token);
        require(idx == 0 && llama_batch_ext_set_pos(batch.get(), idx, &position), "cannot append cached text token");
        return process(ctx, batch.get(), idx, position++, vocab_size);
    };
    auto shared = decode_token(shared_input);
    std::vector<llama_token> continuation;
    llama_token next = argmax(shared.logits);
    for (int step = 1; step < max_new; ++step) {
        continuation.push_back(next);
        if (llama_vocab_is_eog(vocab, next) || step + 1 == max_new) {
            break;
        }
        next = argmax(decode_token(next).logits);
    }
    return {std::move(prefill), std::move(shared), shared_input, std::move(continuation), position - 1};
}

double linf(const Step & a, const Step & b) {
    require(a.logits.size() == b.logits.size() && a.cache_end == b.cache_end, "paired logit inputs differ in shape or position");
    double distance = 0;
    for (size_t i = 0; i < a.logits.size(); ++i) {
        distance = std::max(distance, std::abs(double(a.logits[i]) - b.logits[i]));
    }
    return distance;
}

void print_probe(std::string_view label, const Probe & value) {
    std::cout << json_text(label) << ":{\"prefill_argmax\":" << argmax(value.prefill.logits)
              << ",\"prefill_cache_end\":" << value.prefill.cache_end << ",\"prefill_ms\":" << value.prefill.elapsed_ms
              << ",\"shared_input\":" << value.shared_input << ",\"cached_argmax\":" << argmax(value.shared.logits)
              << ",\"cached_ms\":" << value.shared.elapsed_ms << ",\"cached_end\":" << value.cache_end
              << ",\"greedy_after_shared_token\":[";
    for (size_t i = 0; i < value.continuation.size(); ++i) {
        std::cout << (i ? "," : "") << value.continuation[i];
    }
    std::cout << "]}";
}

int run(const std::map<std::string, std::string> & args, const Inputs & inputs, int max_new) {
    for (const char * key : {"--gpu-uuid", "--model", "--cpu-backend", "--cuda-backend", "--pci-bus"}) {
        require(args.contains(key), std::string("missing required option ") + key);
    }
    const auto & gpu_uuid = args.at("--gpu-uuid");
    const std::regex uuid("GPU-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}");
    const char * visible = std::getenv("CUDA_VISIBLE_DEVICES");
    require(std::regex_match(gpu_uuid, uuid) && visible && gpu_uuid == visible,
            "CUDA_VISIBLE_DEVICES must match the one scoped --gpu-uuid");
    const auto info = check_gguf(args.at("--model"));
    LogBuffer log;
    llama_log_set(record_log, &log);
    BackendGuard backend;
    require(ggml_backend_load(args.at("--cpu-backend").c_str()) != nullptr, "required pinned host support backend did not load");
    auto cuda = ggml_backend_load(args.at("--cuda-backend").c_str());
    require(cuda && std::string_view(ggml_backend_reg_name(cuda)) == "CUDA" && ggml_backend_reg_dev_count(cuda) == 1,
            "required exactly one device in the pinned GGML CUDA backend");
    auto device = ggml_backend_reg_dev_get(cuda, 0);
    ggml_backend_dev_props properties{};
    ggml_backend_dev_get_props(device, &properties);
    require(properties.type == GGML_BACKEND_DEVICE_TYPE_GPU && properties.device_id &&
                args.at("--pci-bus") == properties.device_id && llama_supports_gpu_offload(),
            "GGML CUDA device does not match the scoped PCI identity");
    ggml_backend_dev_t devices[]{device, nullptr};
    llama_model_kv_override overrides[2]{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, ple_key);
    overrides[0].val_i64 = audio_pad;
    auto model_params = llama_model_default_params();
    model_params.devices = devices;
    model_params.n_gpu_layers = -1;
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    model_params.kv_overrides = overrides;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(args.at("--model").c_str(), model_params), llama_model_free);
    require(bool(model), "failed to load quantized Qwen4 on scoped CUDA");
    const auto * vocab = llama_model_get_vocab(model.get());
    require(llama_model_n_embd_inp(model.get()) == width && llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_IMROPE
                && audio_pad < llama_vocab_n_tokens(vocab)
                && std::string_view(llama_vocab_get_text(vocab, audio_pad)) == "<|audio_pad|>",
            "model does not match the pinned Qwen4 acoustic input ABI");
    const auto model_logs = log.snapshot();
    const std::regex applied_override("Using metadata override \\([ ]*int\\) 'qwen4exp\\.ple\\.image_token_id' = 248076");
    require(std::regex_search(model_logs, applied_override), "loader did not acknowledge the acoustic PLE override");
    const std::regex layers("offloaded ([0-9]+)/([0-9]+) layers to GPU");
    std::smatch placement;
    require(std::regex_search(model_logs, placement, layers) && placement[1] == placement[2] && placement[1] != "0",
            "model did not report full repeating/output layer offload");
    const int layers_offloaded = std::stoi(placement[1]);
    const std::string device_name = properties.name;
    const std::regex model_buffer(device_name + " +model buffer size = +([0-9]+\\.[0-9]+) MiB");
    require(std::regex_search(model_logs, placement, model_buffer) && std::stod(placement[1]) > 0,
            "no model buffer was allocated on the selected CUDA device");
    const double cuda_weights_mib = std::stod(placement[1]);

    auto context_params = llama_context_default_params();
    context_params.n_ctx = context_size;
    context_params.n_batch = context_size;
    context_params.n_ubatch = context_size;
    context_params.n_seq_max = 1;
    context_params.offload_kqv = true;
    context_params.op_offload = true;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), context_params), llama_free);
    require(bool(ctx) && llama_n_batch(ctx.get()) >= context_size && llama_n_ubatch(ctx.get()) >= context_size,
            "native context could not keep the bounded prompt in one mixed microbatch");
    const auto context_logs = log.snapshot();
    const std::regex compute_buffer(device_name + " +compute buffer size = +([0-9]+\\.[0-9]+) MiB");
    require(std::regex_search(context_logs, placement, compute_buffer) && std::stod(placement[1]) > 0,
            "no compute buffer was allocated on the selected CUDA device");
    const double cuda_compute_mib = std::stod(placement[1]);
    const std::regex kv_buffer(device_name + " +KV buffer size = +([0-9]+\\.[0-9]+) MiB");
    require(std::regex_search(context_logs, placement, kv_buffer) && std::stod(placement[1]) > 0,
            "no KV buffer was allocated on the selected CUDA device");
    const double cuda_kv_mib = std::stod(placement[1]);
    if (auto ready = args.find("--ready"); ready != args.end()) {
        std::ofstream signal(ready->second);
        signal << "ready\n";
        require(bool(signal), "cannot write scoped readiness receipt");
    }

    const auto text = run_prompt(ctx.get(), vocab, inputs.text, {}, max_new, LLAMA_TOKEN_NULL);
    const auto a = run_prompt(ctx.get(), vocab, inputs.acoustic, inputs.a, max_new, LLAMA_TOKEN_NULL);
    const auto b = run_prompt(ctx.get(), vocab, inputs.acoustic, inputs.b, max_new, a.shared_input);
    const auto repeated_a = run_prompt(ctx.get(), vocab, inputs.acoustic, inputs.a, 1, a.shared_input);
    const double change_prefill = linf(a.prefill, b.prefill);
    const double change_cached = linf(a.shared, b.shared);
    const double repeat_prefill = linf(a.prefill, repeated_a.prefill);
    const double repeat_cached = linf(a.shared, repeated_a.shared);
    const bool passed = change_prefill > std::max(1e-5, 4 * repeat_prefill) && change_cached > std::max(1e-5, 4 * repeat_cached);
    std::cout << std::setprecision(9) << "{\"schema\":\"robit.qwen4-quantized-acoustic-probe.v1\",\"passed\":" << std::boolalpha
              << passed << ",\"qualification\":\"acoustic-only diagnostic\",\"api\":\"b12973 extended batch\",\"backend\":\"CUDA\""
              << ",\"gpu_uuid\":" << json_text(visible) << ",\"pci_bus\":" << json_text(properties.device_id)
              << ",\"ggml_commit\":" << json_text(ggml_commit())
              << ",\"gpu_layers\":" << layers_offloaded << ",\"cuda_weights_mib\":" << cuda_weights_mib
              << ",\"cuda_compute_mib\":" << cuda_compute_mib << ",\"cuda_kv_mib\":" << cuda_kv_mib
              << ",\"gguf_file_type\":" << info.file_type
              << ",\"quantized_tensors\":" << info.quantized << ",\"tensors\":" << info.tensors
              << ",\"original_ple_image_token\":" << info.original_ple_marker << ",\"effective_acoustic_ple_token\":" << audio_pad
              << ",\"rope\":{\"type\":\"IMROPE\",\"positions_per_embedding\":4,\"active_sections\":[11,11,10,0],"
              << "\"embedding_positions\":\"[p,p,p,0]\"},\"input_embedding_shape\":[" << inputs.a.size() / width << ',' << width
              << "],\"pair_prefill_linf\":" << change_prefill << ",\"pair_cached_linf\":" << change_cached
              << ",\"repeat_prefill_linf\":" << repeat_prefill << ",\"repeat_cached_linf\":" << repeat_cached << ',';
    print_probe("text", text);
    std::cout << ',';
    print_probe("audio_a", a);
    std::cout << ',';
    print_probe("audio_b", b);
    std::cout << "}\n";
    return passed ? 0 : 2;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        const std::string usage = "--text-tokens PATH --audio-tokens PATH --embeddings-a PATH --embeddings-b PATH "
                                  "[--max-new N] [--validate-inputs | --model GGUF --cpu-backend SO --cuda-backend SO "
                                  "--gpu-uuid UUID --pci-bus ID [--ready PATH]]";
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        std::map<std::string, std::string> args;
        bool validate_inputs = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view flag = argv[i];
            if (flag == "--validate-inputs") {
                require(!validate_inputs, "duplicate validate-inputs flag");
                validate_inputs = true;
                continue;
            }
            const std::array allowed{"--text-tokens", "--audio-tokens", "--embeddings-a", "--embeddings-b", "--max-new",
                                     "--model", "--cpu-backend", "--cuda-backend", "--gpu-uuid", "--pci-bus", "--ready"};
            require(std::find(allowed.begin(), allowed.end(), flag) != allowed.end() && i + 1 < argc, usage);
            require(args.emplace(flag, argv[++i]).second, "duplicate probe option");
        }
        const auto field = args.find("--max-new");
        const std::string count = field != args.end() ? field->second : "8";
        int max_new = 0;
        auto number = std::from_chars(count.data(), count.data() + count.size(), max_new);
        require(number.ec == std::errc{} && number.ptr == count.data() + count.size() && max_new >= 1 && max_new <= 32,
                "max-new must be within 1-32 cached rows, including the shared input");
        require(std::string_view(ggml_commit()).starts_with(ggml_revision), "linked GGML does not report pinned b12973 revision");
        for (const char * key : {"--text-tokens", "--audio-tokens", "--embeddings-a", "--embeddings-b"}) {
            require(args.contains(key), std::string("missing required option ") + key);
        }
        const auto inputs = read_inputs(args, max_new);
        if (validate_inputs) {
            std::cout << "{\"input_validation\":true,\"ggml_commit\":" << json_text(ggml_commit())
                      << ",\"text_tokens\":" << inputs.text.size()
                      << ",\"acoustic_tokens_with_marker\":" << inputs.acoustic.size()
                      << ",\"embedding_rows\":" << inputs.a.size()/width << ",\"embedding_width\":" << width << "}\n";
            return 0;
        }
        return run(args, inputs, max_new);
    } catch (const std::exception & error) {
        std::cerr << "qwen4 quantized acoustic probe: " << error.what() << '\n';
        return 1;
    }
}
