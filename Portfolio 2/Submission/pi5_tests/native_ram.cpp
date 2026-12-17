// Measure Linux process RSS before loading the ONNX model, after loading,
// and after 1,000 batch-one forwards. Use the ONNX Runtime 1.23.2 C++ SDK.
// Build on the Pi with ORT pointing to the unpacked SDK:
//   g++ -O2 -std=c++17 native_ram.cpp -I"$ORT/include" -L"$ORT/lib" -Wl,-rpath,"$ORT/lib" -lonnxruntime -o native_ram
// From the directory containing input_f32.bin, run:
//   ./native_ram shufflenet_v2_x0_5_distilled.onnx

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

long rss_kib(const char* field) {
    std::ifstream status("/proc/self/status");
    std::string name;
    while (status >> name) {
        if (name == field) {
            long value = 0;
            if (status >> value) return value;
            break;
        }
        status.ignore(4096, '\n');
    }
    throw std::runtime_error(std::string("Cannot read ") + field);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s model.onnx\n", argv[0]);
        return 2;
    }
    try {
        constexpr std::array<int64_t, 4> shape = {1, 3, 224, 224};
        std::vector<float> input(3 * 224 * 224);
        std::ifstream data("input_f32.bin", std::ios::binary);
        if (!data.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof(float))) {
            throw std::runtime_error("Cannot read the prepared FP32 input");
        }
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "pi5-memory");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(4);
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ORT_SEQUENTIAL);
        options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape.data(), shape.size());
        const char* input_names[] = {"pixels"};
        const char* output_names[] = {"logits"};
        const auto baseline = rss_kib("VmRSS:");
        std::ofstream reset("/proc/self/clear_refs");
        reset << "5\n";
        reset.close();
        if (!reset) throw std::runtime_error("Cannot reset the process RSS high-water mark");

        Ort::Session session(env, argv[1], options);
        const auto load_peak = rss_kib("VmHWM:");
        float checksum = 0.0f;
        for (int i = 0; i < 1000; ++i) {
            auto result = session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
            if (result[0].GetTensorTypeAndShapeInfo().GetElementCount() != 10) {
                throw std::runtime_error("Expected ten EuroSAT outputs");
            }
            checksum += result[0].GetTensorData<float>()[0];
        }
        const auto peak = rss_kib("VmHWM:");
        std::printf(
            "%s\nONNX Runtime %s | batch 1 | 4 CPU threads | 1000 forwards\n"
            "Native runtime baseline: %.2f MiB\nPeak RSS after model load: %.2f MiB\n"
            "Native process peak after baseline: %.2f MiB\n"
            "Extra peak RSS above baseline: %.2f MiB\nChecksum: %.6f\n",
            argv[1], OrtGetApiBase()->GetVersionString(), baseline / 1024.0, load_peak / 1024.0,
            peak / 1024.0, (peak - baseline) / 1024.0, checksum);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}