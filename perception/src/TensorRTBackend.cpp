#include "TensorRTBackend.hpp"

#include "GpuPostprocess.hpp"
#include "GpuPreprocess.hpp"
#include "LetterboxTables.hpp"

#include "YoloCommon.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// ------------------------------------------------------------
// 작은 도우미들
// ------------------------------------------------------------

// CUDA 호출 결과를 검사하고 실패면 예외로 바꿈
void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA 실패 (") + what + "): " + cudaGetErrorString(status));
    }
}

// TensorRT 로그를 표준 에러로 흘림. INFO 이하는 너무 많아서 버림
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity > Severity::kWARNING) return;
        const char* tag = severity == Severity::kWARNING ? "WARN" : "ERROR";
        std::cerr << "[TensorRT " << tag << "] " << message << '\n';
    }
};

// Dims 의 원소 개수
std::size_t volume(const nvinfer1::Dims& dims) {
    std::size_t total = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] < 0) throw std::runtime_error("동적 차원은 지원하지 않음 (static shape ONNX 필요)");
        total *= static_cast<std::size_t>(dims.d[i]);
    }
    return total;
}

std::string dimsToString(const nvinfer1::Dims& dims) {
    std::string out = "[";
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i) out += ", ";
        out += std::to_string(dims.d[i]);
    }
    return out + "]";
}

// <모델>.onnx → <모델>.<정밀도>.engine
// int8 실험 variant 가 있으면 <모델>.int8-<variant>.engine (정식 엔진과 파일이 갈림)
std::string engineFileFor(const std::string& modelPath, const std::string& precision, const std::string& variant) {
    std::filesystem::path p(modelPath);
    const std::string tag = (precision == "int8" && !variant.empty()) ? "-" + variant : "";
    p.replace_extension("." + precision + tag + ".engine");
    return p.string();
}

// <모델>.onnx → <모델>.int8.calib (calibration 캐시). variant 가 있으면 <모델>.int8-<variant>.calib
std::string calibrationCacheFileFor(const std::string& modelPath, const std::string& variant) {
    std::filesystem::path p(modelPath);
    const std::string tag = variant.empty() ? "" : "-" + variant;
    p.replace_extension(".int8" + tag + ".calib");
    return p.string();
}

// calibration 목록 파일을 읽음. 한 줄에 이미지 경로 하나, 빈 줄과 # 줄은 무시함
std::vector<std::string> readCalibrationList(const std::string& listPath) {
    std::vector<std::string> paths;
    if (listPath.empty()) return paths;
    std::ifstream in(listPath);
    if (!in) throw std::runtime_error("calibration 목록 파일을 못 읽음: " + listPath);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        paths.push_back(line);
    }
    return paths;
}

std::vector<char> readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// 엔진이 없거나 ONNX 가 엔진보다 새로우면 다시 빌드해야 함
bool engineIsStale(const std::string& modelPath, const std::string& enginePath) {
    namespace fs = std::filesystem;
    if (!fs::exists(enginePath)) return true;
    if (!fs::exists(modelPath)) return false;
    return fs::last_write_time(modelPath) > fs::last_write_time(enginePath);
}

// ------------------------------------------------------------
// INT8 calibrator
// ------------------------------------------------------------
// TensorRT 가 엔진을 만들면서 이미지를 한 장씩 달라고 하면(getBatch) 넘겨줌.
// 전처리는 실행 때와 똑같이 letterbox + /255 + RGB 로 해야 스케일이 맞음.
// 결과(층별 스케일)는 캐시 파일에 저장해 두고, 있으면 이미지를 안 읽고 그걸 씀.
//
// IInt8EntropyCalibrator2 와 kINT8 플래그는 TensorRT 10.1 부터 deprecated (Q/DQ explicit quantization 권고)
// 지만 아직 동작함. 같은 FP32 ONNX 로 FP32/FP16/INT8 을 비교하는 게 목적이라 이 방식이 맞음.
//
// Base 는 nvinfer1::IInt8EntropyCalibrator2 (기본) 또는 nvinfer1::IInt8MinMaxCalibrator.
// Entropy 는 정보 손실이 적은 범위를 골라 극단값을 잘라낼 수 있고, MinMax 는 관측된 전체 범위를 씀.
// 어느 쪽이 맞는지는 모델마다 달라 실험으로 정함 (Int8Tuning::calibrator)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
template <class Base>
class Int8Calibrator : public Base {
public:
    Int8Calibrator(std::vector<std::string> imagePaths, std::string cachePath, const cv::Size& inputSize, std::size_t inputBytes)
        : imagePaths_(std::move(imagePaths)), cachePath_(std::move(cachePath)), inputSize_(inputSize), inputBytes_(inputBytes) {
        checkCuda(cudaMalloc(&deviceInput_, inputBytes_), "cudaMalloc(calibration input)");
    }

    ~Int8Calibrator() override {
        if (deviceInput_) cudaFree(deviceInput_);
    }

    Int8Calibrator(const Int8Calibrator&) = delete;
    Int8Calibrator& operator=(const Int8Calibrator&) = delete;

    // ONNX 배치 차원이 1 로 고정돼 있어 한 장씩 넘김
    int32_t getBatchSize() const noexcept override { return 1; }

    // 다음 이미지를 전처리해서 GPU 입력 버퍼에 올림. 더 없으면 false → calibration 끝
    bool getBatch(void* bindings[], const char* names[], int32_t nbBindings) noexcept override {
        (void)names;
        if (nbBindings < 1) return false;
        while (nextIndex_ < imagePaths_.size()) {
            const std::string& path = imagePaths_[nextIndex_++];
            cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
            if (image.empty()) {
                std::cerr << "[TensorRT WARN] calibration 이미지를 못 읽음, 건너뜀: " << path << '\n';
                continue;
            }
            // 실행 때(TensorRTBackend::infer)와 같은 전처리
            const LetterboxResult prepared = letterbox(image, inputSize_);
            cv::Mat blob = cv::dnn::blobFromImage(prepared.image, 1.0 / 255.0, inputSize_, cv::Scalar(), true, false);
            if (!blob.isContinuous() || blob.total() * sizeof(float) != inputBytes_) {
                std::cerr << "[TensorRT WARN] calibration blob 크기가 입력과 다름, 건너뜀: " << path << '\n';
                continue;
            }
            if (cudaMemcpy(deviceInput_, blob.ptr<float>(), inputBytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                std::cerr << "[TensorRT ERROR] calibration H2D 복사 실패\n";
                return false;
            }
            bindings[0] = deviceInput_;
            ++usedCount_;
            if (usedCount_ % 50 == 0) std::cerr << "[TensorRT] calibration " << usedCount_ << " / " << imagePaths_.size() << '\n';
            return true;
        }
        return false;
    }

    // 캐시가 있으면 그걸 돌려줌 → TensorRT 가 getBatch 를 안 부름
    const void* readCalibrationCache(std::size_t& length) noexcept override {
        cache_ = readFile(cachePath_);
        length = cache_.size();
        if (!cache_.empty()) std::cerr << "[TensorRT] calibration 캐시 사용: " << cachePath_ << '\n';
        return cache_.empty() ? nullptr : cache_.data();
    }

    // 새로 계산한 스케일을 캐시 파일로 저장
    void writeCalibrationCache(const void* ptr, std::size_t length) noexcept override {
        std::ofstream out(cachePath_, std::ios::binary);
        if (!out) {
            std::cerr << "[TensorRT WARN] calibration 캐시 저장 실패: " << cachePath_ << '\n';
            return;
        }
        out.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(length));
        std::cerr << "[TensorRT] calibration 캐시 저장 (" << usedCount_ << " 장): " << cachePath_ << '\n';
    }

    std::size_t usedCount() const { return usedCount_; }

private:
    std::vector<std::string> imagePaths_;
    std::string cachePath_;
    cv::Size inputSize_;
    std::size_t inputBytes_;
    std::size_t nextIndex_ = 0;
    std::size_t usedCount_ = 0;
    void* deviceInput_ = nullptr;
    std::vector<char> cache_;
};
#pragma GCC diagnostic pop

// ------------------------------------------------------------
// ONNX → 직렬화된 엔진
// ------------------------------------------------------------

std::vector<char> buildEngine(const std::string& modelPath, const std::string& precision, const std::string& calibrationList,
                              const Int8Tuning& tuning, nvinfer1::ILogger& logger) {
    using namespace nvinfer1;

    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    if (!builder) throw std::runtime_error("TensorRT builder 생성 실패");

    // TensorRT 10 은 항상 explicit batch 라 플래그 0 이면 됨
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) throw std::runtime_error("TensorRT network 생성 실패");

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser) throw std::runtime_error("ONNX parser 생성 실패");

    if (!parser->parseFromFile(modelPath.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::string reason;
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            reason += std::string("\n  ") + parser->getError(i)->desc();
        }
        throw std::runtime_error("ONNX 파싱 실패: " + modelPath + reason);
    }

    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) throw std::runtime_error("TensorRT builder config 생성 실패");

    // 빌드 중 커널 탐색용 작업 메모리. yolov8n 은 256MB 면 충분함
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 256ULL << 20);
    // 엔진 파일에 층 상세 정보를 남김. 빌드 뒤 층 정밀도를 엔진에서 바로 읽을 수 있음 (새로 빌드하는 엔진에만 적용됨)
    config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);

    // calibrator 는 buildSerializedNetwork 가 끝날 때까지 살아 있어야 해서 이 함수 범위에 둠
    // Entropy / MinMax 두 종류라 공통 부모(IInt8Calibrator)로 들고, 쓴 장수는 각각의 usedCount() 로 읽음
    std::unique_ptr<Int8Calibrator<IInt8EntropyCalibrator2>> entropyCalibrator;
    std::unique_ptr<Int8Calibrator<IInt8MinMaxCalibrator>> minMaxCalibrator;

    if (precision == "fp16") {
        // kFP16 은 TensorRT 10.12 부터 deprecated (강타입 네트워크로 대체 권고) 지만 아직 동작함.
        // 같은 FP32 ONNX 로 FP32/FP16/INT8 을 비교하는 게 목적이라 약타입 방식이 맞음.
        // 강타입으로 가려면 FP16 으로 export 한 ONNX 가 따로 필요해서 비교 조건이 달라짐.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        config->setFlag(BuilderFlag::kFP16);
#pragma GCC diagnostic pop
    } else if (precision == "int8") {
        // 네트워크 입력 크기 [1, 3, H, W] 로 calibration 전처리 크기를 정함 (실행 때와 같은 letterbox)
        if (network->getNbInputs() < 1) throw std::runtime_error("네트워크 입력이 없음");
        const Dims in = network->getInput(0)->getDimensions();
        if (in.nbDims != 4 || in.d[0] != 1 || in.d[1] != 3 || in.d[2] < 1 || in.d[3] < 1) {
            throw std::runtime_error("int8 calibration 은 [1, 3, H, W] 고정 입력만 지원함: " + dimsToString(in));
        }
        const cv::Size inputSize(static_cast<int>(in.d[3]), static_cast<int>(in.d[2]));
        const std::size_t inputBytes = volume(in) * sizeof(float);

        const std::string cachePath = calibrationCacheFileFor(modelPath, tuning.variant);
        std::vector<std::string> images = readCalibrationList(calibrationList);
        // 실험용: 이미지 순서 섞기. 목록은 영상별로 묶여 있어 배치 1 calibration 에서 순서 영향이 있을 수 있음
        if (tuning.shuffleSeed >= 0) {
            std::mt19937 rng(static_cast<unsigned>(tuning.shuffleSeed));
            std::shuffle(images.begin(), images.end(), rng);
        }
        if (images.empty() && !std::filesystem::exists(cachePath)) {
            throw std::runtime_error(
                "int8 엔진을 만들려면 calibration 이미지 목록(--calib-list / --crop-calib-list)이나 캐시 파일이 필요함: " + cachePath);
        }
        std::cerr << "[TensorRT] int8 calibration: 이미지 " << images.size() << " 장, 캐시 " << cachePath
                  << (std::filesystem::exists(cachePath) ? " (있음, 이미지 대신 캐시 사용)" : " (없음, 새로 계산)")
                  << ", calibrator " << tuning.calibrator
                  << (tuning.shuffleSeed >= 0 ? ", 순서 섞음 seed " + std::to_string(tuning.shuffleSeed) : "")
                  << (tuning.fp32Head ? ", 헤드 FP32 강제" : "") << '\n';

        // kINT8 / setInt8Calibrator 도 10.1 부터 deprecated 지만 동작함 (위 kFP16 과 같은 이유로 이 방식을 씀)
        // INT8 로 못 만드는 층은 FP16 으로 떨어지게 kFP16 도 같이 켬
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        config->setFlag(BuilderFlag::kINT8);
        config->setFlag(BuilderFlag::kFP16);
        if (tuning.calibrator == "minmax") {
            minMaxCalibrator = std::make_unique<Int8Calibrator<IInt8MinMaxCalibrator>>(images, cachePath, inputSize, inputBytes);
            config->setInt8Calibrator(minMaxCalibrator.get());
        } else if (tuning.calibrator == "entropy") {
            entropyCalibrator = std::make_unique<Int8Calibrator<IInt8EntropyCalibrator2>>(images, cachePath, inputSize, inputBytes);
            config->setInt8Calibrator(entropyCalibrator.get());
        } else {
            throw std::runtime_error("모르는 int8 calibrator: " + tuning.calibrator + " (entropy | minmax)");
        }
#pragma GCC diagnostic pop

        // 실험용: 검출 헤드(/model.22/) 층을 FP32 로 강제함
        // 신뢰도 점수(Sigmoid)와 박스(DFL) 가 나오는 곳이라, 여기가 INT8 잡음에 민감한지 보는 용도
        // kOBEY_PRECISION_CONSTRAINTS 가 없으면 TensorRT 가 setPrecision 을 무시할 수 있음
        if (tuning.fp32Head) {
            // setPrecision / setOutputType / kOBEY_PRECISION_CONSTRAINTS 는 10.x 에서 deprecated (강타입 네트워크 권고) 지만 동작함
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            int forced = 0;
            int skipped = 0;
            for (int i = 0; i < network->getNbLayers(); ++i) {
                ILayer* layer = network->getLayer(i);
                const std::string name = layer->getName() ? layer->getName() : "";
                if (name.find("/model.22/") == std::string::npos) continue;
                // 출력이 실수(float/half)가 아닌 층은 건너뜀. Reshape 목표 모양 같은 Int64 상수에 FP32 를 지정하면
                // 빌드가 "cannot use precision Float with weights of type Int64" 로 거부됨 (9/27 밤 실패 원인)
                bool floatOnly = layer->getNbOutputs() > 0;
                for (int j = 0; j < layer->getNbOutputs(); ++j) {
                    const DataType t = layer->getOutput(j)->getType();
                    if (t != DataType::kFLOAT && t != DataType::kHALF) { floatOnly = false; break; }
                }
                if (!floatOnly) { ++skipped; continue; }
                layer->setPrecision(DataType::kFLOAT);
                for (int j = 0; j < layer->getNbOutputs(); ++j) layer->setOutputType(j, DataType::kFLOAT);
                ++forced;
            }
            config->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
#pragma GCC diagnostic pop
            std::cerr << "[TensorRT] 헤드 FP32 강제: " << forced << " 층 (정수 출력이라 건너뜀: " << skipped << " 층)\n";
            if (forced == 0) throw std::runtime_error("/model.22/ 이름을 가진 층이 없음 — ONNX 층 이름을 확인할 것");
        }

        // 실험용: 이름이 지정한 접두어로 시작하는 층을 FP16 으로 고정함
        // 백본 앞쪽 활성화가 INT8 눈금에 가장 민감했음 (11/10 분석: /model.0 출력 하나가 Full 오차 제곱의 절반 이상)
        if (!tuning.fp16Layers.empty()) {
            // 쉼표로 나눠 접두어 목록을 만듦
            std::vector<std::string> prefixes;
            for (std::size_t begin = 0; begin <= tuning.fp16Layers.size();) {
                const std::size_t end = std::min(tuning.fp16Layers.find(',', begin), tuning.fp16Layers.size());
                if (end > begin) prefixes.push_back(tuning.fp16Layers.substr(begin, end - begin));
                begin = end + 1;
            }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            int forced = 0;
            for (int i = 0; i < network->getNbLayers(); ++i) {
                ILayer* layer = network->getLayer(i);
                const std::string name = layer->getName() ? layer->getName() : "";
                const bool hit = std::any_of(prefixes.begin(), prefixes.end(),
                                             [&](const std::string& prefix) { return name.rfind(prefix, 0) == 0; });
                if (!hit) continue;
                // 실수 출력이 아닌 층(Int64 상수 등)은 건너뜀 (헤드 FP32 강제와 같은 처리)
                bool floatOnly = layer->getNbOutputs() > 0;
                for (int j = 0; j < layer->getNbOutputs(); ++j) {
                    const DataType t = layer->getOutput(j)->getType();
                    if (t != DataType::kFLOAT && t != DataType::kHALF) { floatOnly = false; break; }
                }
                if (!floatOnly) continue;
                layer->setPrecision(DataType::kHALF);
                for (int j = 0; j < layer->getNbOutputs(); ++j) layer->setOutputType(j, DataType::kHALF);
                ++forced;
            }
            config->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
#pragma GCC diagnostic pop
            std::cerr << "[TensorRT] FP16 고정: " << forced << " 층 (" << tuning.fp16Layers << ")\n";
            if (forced == 0) throw std::runtime_error("FP16 고정 접두어에 맞는 층이 없음: " + tuning.fp16Layers);
        }
    } else if (precision != "fp32") {
        throw std::runtime_error("모르는 정밀도: " + precision + " (fp32 | fp16 | int8)");
    }

    std::unique_ptr<IHostMemory> serialized(builder->buildSerializedNetwork(*network, *config));
    if (!serialized) throw std::runtime_error("TensorRT 엔진 빌드 실패");

    const std::size_t usedImages = entropyCalibrator ? entropyCalibrator->usedCount() : minMaxCalibrator ? minMaxCalibrator->usedCount() : 0;
    if (usedImages > 0) {
        std::cerr << "[TensorRT] int8 calibration 에 쓴 이미지: " << usedImages << " 장\n";
    }

    const char* begin = static_cast<const char*>(serialized->data());
    return std::vector<char>(begin, begin + serialized->size());
}

// ------------------------------------------------------------
// 카메라 MMAP 버퍼의 CUDA 등록 (GPU 전처리 v2, --camera-zero-copy)
// ------------------------------------------------------------
// Full·Crop 두 백엔드가 같은 카메라 버퍼를 읽음. 같은 메모리를 두 번 등록하면 CUDA 가 거부하므로
// 프로세스에서 버퍼마다 한 번만 등록하고, 쓰는 백엔드 수를 세어 마지막 백엔드가 지워질 때 등록을 품
// 등록은 카메라 버퍼 munmap 전에 풀려야 함 → main 에서 카메라 입력을 detector 보다 먼저 선언함 (detector 가 먼저 지워짐)
struct CameraBufferRegistration {
    const unsigned char* host = nullptr;
    std::size_t bytes = 0;
    unsigned char* device = nullptr;
    int users = 0;
};

std::mutex cameraRegistryMutex;
std::vector<CameraBufferRegistration> cameraRegistry;

// 버퍼의 GPU 주소. 처음이면 cudaHostRegister(Mapped) 로 등록함 (페이지 고정 + GPU 주소 받기. 복사 없음)
unsigned char* acquireCameraBuffer(const unsigned char* host, std::size_t bytes) {
    std::lock_guard<std::mutex> lock(cameraRegistryMutex);
    for (CameraBufferRegistration& entry : cameraRegistry) {
        if (entry.host != host) continue;
        if (entry.bytes != bytes) throw std::runtime_error("같은 카메라 버퍼가 다른 길이로 들어옴");
        ++entry.users;
        return entry.device;
    }
    void* hostPointer = const_cast<unsigned char*>(host);
    checkCuda(cudaHostRegister(hostPointer, bytes, cudaHostRegisterMapped), "cudaHostRegister(카메라 버퍼)");
    void* devicePointer = nullptr;
    const cudaError_t status = cudaHostGetDevicePointer(&devicePointer, hostPointer, 0);
    if (status != cudaSuccess) {
        cudaHostUnregister(hostPointer);
        checkCuda(status, "cudaHostGetDevicePointer(카메라 버퍼)");
    }
    cameraRegistry.push_back({host, bytes, static_cast<unsigned char*>(devicePointer), 1});
    return static_cast<unsigned char*>(devicePointer);
}

// 이 백엔드가 그 버퍼를 다 씀. 마지막 사용자면 등록을 품
void releaseCameraBuffer(const unsigned char* host) {
    std::lock_guard<std::mutex> lock(cameraRegistryMutex);
    for (auto it = cameraRegistry.begin(); it != cameraRegistry.end(); ++it) {
        if (it->host != host) continue;
        if (--it->users == 0) {
            cudaHostUnregister(const_cast<unsigned char*>(host));
            cameraRegistry.erase(it);
        }
        return;
    }
}

} // namespace

// ------------------------------------------------------------
// Impl: TensorRT / CUDA 자원을 전부 여기 둠
// ------------------------------------------------------------
// 멤버 선언 순서가 곧 파괴 역순임.
// context → engine → runtime 순으로 지워져야 하므로 runtime 을 먼저 선언함.

struct TensorRTBackend::Impl {
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    cudaStream_t stream = nullptr;

    std::string inputName;
    std::string outputName;
    nvinfer1::Dims inputDims{};
    nvinfer1::Dims outputDims{};
    std::size_t inputBytes = 0;
    std::size_t outputBytes = 0;
    cv::Size inputSize;  // 모델 입력 크기(가로 x 세로). 640x640 또는 288x640 등

    // 호스트는 pinned, 디바이스는 cudaMalloc
    float* hostInput = nullptr;
    float* hostOutput = nullptr;
    void* deviceInput = nullptr;
    void* deviceOutput = nullptr;

    // GPU 전처리 (--gpu-preprocess). 프레임 버퍼·계수표는 크기가 바뀔 때만 다시 잡음
    bool gpuPreprocess = false;
    bool gpuPreprocessCheck = false;
    unsigned char* deviceFrame = nullptr;   // 업로드한 BGR 프레임 (cudaMallocPitch)
    std::size_t deviceFramePitch = 0;
    cv::Size deviceFrameSize;
    ResizeTables tables;                    // 지금 장치에 올린 계수표 (원본·resize 크기가 같으면 재사용)
    int* deviceColumns = nullptr;
    int* deviceRows = nullptr;
    std::size_t deviceColumnCapacity = 0;   // 잡아 둔 int 칸 수
    std::size_t deviceRowCapacity = 0;

    // --gpu-preprocess-check: 비교 한 종류의 집계 (다른 값이 있던 프레임 수, 다른 값 수, 최대 차 × 255)
    struct CheckStats {
        long long frames = 0;
        long long values = 0;
        double maxDifference = 0.0;
    };
    long long checkedFrames = 0;
    CheckStats gpuVsCpu;          // GPU 입력 텐서 vs CPU 경로 (letterbox + blobFromImage)
    CheckStats gpuVsReference;    // GPU vs CPU 기준 함수 (같은 식을 CPU 로) → 다르면 커널 문제
    CheckStats referenceVsCpu;    // 기준 함수 vs CPU 경로 → 다르면 이 장비 OpenCV 가 일반 식과 다름 (HAL 등)
    std::vector<float> checkGpu;
    std::vector<float> checkReference;
    float checkThreshold = 0.0F;   // --gpu-postprocess-check 의 CPU 경로 비교에 쓰는 신뢰도 문턱 (생성자가 채움)

    // 프레임을 장치로 올리고 커널로 deviceInput 을 채움. stream 에 넣기만 함 (호출자가 sync)
    void runGpuLetterbox(const cv::Mat& image, const LetterboxGeometry& geometry);
    // v2: 카메라 YUYV 버퍼의 roi 를 GPU 가 직접 읽어 deviceInput 을 채움 (업로드 없음). stream 에 넣기만 함
    void runGpuLetterboxYuyv(const YuyvBuffer& yuyv, const cv::Rect& roi, const LetterboxGeometry& geometry);
    // 계수표: 원본·resize 크기가 바뀔 때만 다시 만들어 올림 (v2 용. runGpuLetterbox 안 2) 단계와 같은 일)
    void prepareTables(const cv::Size& source, const cv::Size& resized);
    // GPU 입력 텐서를 CPU 경로·기준 함수와 비교함 (sync 뒤에 부름). yuyv 가 있으면 기준 함수를 YUYV 판으로 씀
    void compareWithCpu(const cv::Mat& image, const YuyvBuffer* yuyv, const cv::Rect& roi);

    // v2: 이 백엔드가 쓴 카메라 버퍼 (호스트 주소, GPU 주소). 지워질 때 등록을 품
    std::vector<std::pair<const unsigned char*, unsigned char*>> cameraBuffers;

    // GPU 후처리 (--gpu-postprocess). 커널 결과 버퍼 = records(후보 N 개 × YoloCandidate) 뒤에 flags(N 바이트). 장치·호스트(pinned) 한 쌍
    bool gpuPostprocess = false;
    bool gpuPostprocessCheck = false;
    YoloOutputLayout outputLayout;          // 출력 텐서 (1, C, N) 읽는 자리
    unsigned char* deviceScan = nullptr;
    unsigned char* hostScan = nullptr;
    std::size_t scanBytes = 0;
    cudaEvent_t eventInferenceDone = nullptr;    // enqueue 뒤 (후처리 커널 앞)
    cudaEvent_t eventPostprocessDone = nullptr;  // 커널 + D2H 뒤. 둘 사이가 gpuPostprocess 시간
    YoloCandidate* deviceRecords() const { return reinterpret_cast<YoloCandidate*>(deviceScan); }
    unsigned char* deviceFlags() const { return deviceScan + static_cast<std::size_t>(outputLayout.columns) * sizeof(YoloCandidate); }
    const YoloCandidate* hostRecords() const { return reinterpret_cast<const YoloCandidate*>(hostScan); }
    const unsigned char* hostFlags() const { return hostScan + static_cast<std::size_t>(outputLayout.columns) * sizeof(YoloCandidate); }

    // --gpu-postprocess-check: 후보 목록 비교 한 종류의 집계 (다른 프레임 수, 다른 후보 수)
    struct PostCheckStats {
        long long frames = 0;
        long long candidates = 0;
    };
    long long postCheckedFrames = 0;
    PostCheckStats postGpuVsCpu;          // GPU 후보 목록 vs CPU 경로 (cv::minMaxLoc)
    PostCheckStats postGpuVsReference;    // GPU vs CPU 기준 함수 (같은 scanYoloCandidate 를 CPU 로) → 다르면 커널·D2H 문제
    PostCheckStats postReferenceVsCpu;    // 기준 함수 vs CPU 경로 → 다르면 이 장비 cv::minMaxLoc 이 "같은 값이면 앞 인덱스" 규칙과 다름
    // GPU 후보 목록을 CPU 경로·기준 함수와 비교함 (sync 뒤에 부름. 출력 텐서 전체를 D2H 하므로 느림)
    void comparePostprocessWithCpu(const std::vector<YoloCandidate>& gpu);

    ~Impl() {
        // 실행 중인 작업이 있으면 끝난 뒤에 지움
        if (stream) cudaStreamSynchronize(stream);
        if (checkedFrames > 0) printCheckSummary();
        if (postCheckedFrames > 0) printPostCheckSummary();
        for (const auto& buffer : cameraBuffers) releaseCameraBuffer(buffer.first);
        if (deviceInput) cudaFree(deviceInput);
        if (deviceOutput) cudaFree(deviceOutput);
        if (hostInput) cudaFreeHost(hostInput);
        if (hostOutput) cudaFreeHost(hostOutput);
        if (deviceFrame) cudaFree(deviceFrame);
        if (deviceColumns) cudaFree(deviceColumns);
        if (deviceRows) cudaFree(deviceRows);
        if (deviceScan) cudaFree(deviceScan);
        if (hostScan) cudaFreeHost(hostScan);
        if (eventInferenceDone) cudaEventDestroy(eventInferenceDone);
        if (eventPostprocessDone) cudaEventDestroy(eventPostprocessDone);
        if (stream) cudaStreamDestroy(stream);
        // context / engine / runtime 는 unique_ptr 가 선언 역순으로 지움
    }

private:
    void printCheckSummary() const;
    void printPostCheckSummary() const;
};

// GPU 전처리: 업로드 1번 + 커널 1번. ROI 뷰(Crop)도 행 간격(image.step)을 그대로 받음
void TensorRTBackend::Impl::runGpuLetterbox(const cv::Mat& image, const LetterboxGeometry& geometry) {
    if (image.type() != CV_8UC3) throw std::runtime_error("GPU 전처리는 8비트 BGR 3채널만 받음");

    // 1) 프레임 버퍼: 크기가 바뀔 때만 다시 잡음
    if (image.size() != deviceFrameSize) {
        if (deviceFrame) cudaFree(deviceFrame);
        deviceFrame = nullptr;
        checkCuda(cudaMallocPitch(reinterpret_cast<void**>(&deviceFrame), &deviceFramePitch,
                                  static_cast<std::size_t>(image.cols) * 3, static_cast<std::size_t>(image.rows)),
                  "cudaMallocPitch(frame)");
        deviceFrameSize = image.size();
    }

    // 2) 계수표: 원본·resize 크기가 바뀔 때만 다시 만들어 올림 (선형 방식만 표가 있음)
    if (tables.source != image.size() || tables.resized != geometry.resized) {
        tables = buildResizeTables(image.size(), geometry.resized);
        if (tables.columns.size() > deviceColumnCapacity) {
            if (deviceColumns) cudaFree(deviceColumns);
            deviceColumns = nullptr;
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceColumns), tables.columns.size() * sizeof(int)), "cudaMalloc(columns)");
            deviceColumnCapacity = tables.columns.size();
        }
        if (tables.rows.size() > deviceRowCapacity) {
            if (deviceRows) cudaFree(deviceRows);
            deviceRows = nullptr;
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceRows), tables.rows.size() * sizeof(int)), "cudaMalloc(rows)");
            deviceRowCapacity = tables.rows.size();
        }
        // 크기가 바뀔 때만이라 동기 복사로 둠
        if (!tables.columns.empty()) {
            checkCuda(cudaMemcpy(deviceColumns, tables.columns.data(), tables.columns.size() * sizeof(int), cudaMemcpyHostToDevice), "columns 업로드");
        }
        if (!tables.rows.empty()) {
            checkCuda(cudaMemcpy(deviceRows, tables.rows.data(), tables.rows.size() * sizeof(int), cudaMemcpyHostToDevice), "rows 업로드");
        }
    }

    // 3) 프레임 업로드. pageable 메모리라 함수가 돌아올 때 원본은 다 읽힌 상태 → 그 뒤 결과 영상 그리기와 안 겹침
    checkCuda(cudaMemcpy2DAsync(deviceFrame, deviceFramePitch, image.data, image.step,
                                static_cast<std::size_t>(image.cols) * 3, static_cast<std::size_t>(image.rows),
                                cudaMemcpyHostToDevice, stream),
              "프레임 업로드");

    // 4) 커널: letterbox·RGB·/255 → TensorRT 입력 버퍼
    const LetterboxKernelArgs args = makeLetterboxArgs(tables, geometry, inputSize, deviceFrame, deviceFramePitch, deviceColumns, deviceRows);
    checkCuda(launchLetterboxKernel(args, static_cast<float*>(deviceInput), stream), "letterbox 커널");
}

// v2 계수표: runGpuLetterbox 의 2) 단계와 같은 일 (v1 코드는 그대로 둠)
void TensorRTBackend::Impl::prepareTables(const cv::Size& source, const cv::Size& resized) {
    if (tables.source == source && tables.resized == resized) return;
    tables = buildResizeTables(source, resized);
    if (tables.columns.size() > deviceColumnCapacity) {
        if (deviceColumns) cudaFree(deviceColumns);
        deviceColumns = nullptr;
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceColumns), tables.columns.size() * sizeof(int)), "cudaMalloc(columns)");
        deviceColumnCapacity = tables.columns.size();
    }
    if (tables.rows.size() > deviceRowCapacity) {
        if (deviceRows) cudaFree(deviceRows);
        deviceRows = nullptr;
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceRows), tables.rows.size() * sizeof(int)), "cudaMalloc(rows)");
        deviceRowCapacity = tables.rows.size();
    }
    if (!tables.columns.empty()) {
        checkCuda(cudaMemcpy(deviceColumns, tables.columns.data(), tables.columns.size() * sizeof(int), cudaMemcpyHostToDevice), "columns 업로드");
    }
    if (!tables.rows.empty()) {
        checkCuda(cudaMemcpy(deviceRows, tables.rows.data(), tables.rows.size() * sizeof(int), cudaMemcpyHostToDevice), "rows 업로드");
    }
}

// GPU 전처리 v2: 업로드 없이 커널 1번. 카메라 MMAP 버퍼를 GPU 가 직접 읽음
void TensorRTBackend::Impl::runGpuLetterboxYuyv(const YuyvBuffer& yuyv, const cv::Rect& roi, const LetterboxGeometry& geometry) {
    // 1) 이 버퍼의 GPU 주소. 각 버퍼를 처음 쓸 때 한 번 등록함 (버퍼 수는 드라이버가 정함. 등록 시간은 그 프레임의 gpu_pre 에 들어감)
    unsigned char* device = nullptr;
    for (const auto& buffer : cameraBuffers) {
        if (buffer.first == yuyv.data) {
            device = buffer.second;
            break;
        }
    }
    if (device == nullptr) {
        device = acquireCameraBuffer(yuyv.data, yuyv.bufferBytes);
        cameraBuffers.emplace_back(yuyv.data, device);
    }

    // 2) 계수표 (원본 = roi 크기)
    prepareTables(roi.size(), geometry.resized);

    // 3) 커널: 원본 픽셀을 읽을 때 YUYV → BGR 을 바로 계산하고 letterbox·RGB·/255 → TensorRT 입력 버퍼
    LetterboxKernelArgs args = makeLetterboxArgs(tables, geometry, inputSize, device + static_cast<std::size_t>(roi.y) * yuyv.pitch, yuyv.pitch,
                                                 deviceColumns, deviceRows);
    args.sourceOffsetX = roi.x;
    checkCuda(launchLetterboxYuyvKernel(args, static_cast<float*>(deviceInput), stream), "letterbox YUYV 커널");
}

// GPU 입력 텐서 vs CPU 경로 vs CPU 기준 함수. float 를 비트 단위로 비교함
// v2 면 CPU 경로 = cvtColor 로 만든 BGR(image) 의 letterbox + blob, 기준 함수 = 같은 YUYV 버퍼를 CPU 에서 같은 식으로
void TensorRTBackend::Impl::compareWithCpu(const cv::Mat& image, const YuyvBuffer* yuyv, const cv::Rect& roi) {
    const std::size_t count = inputBytes / sizeof(float);
    checkGpu.resize(count);
    checkReference.resize(count);
    checkCuda(cudaMemcpy(checkGpu.data(), deviceInput, inputBytes, cudaMemcpyDeviceToHost), "확인용 D2H");

    // CPU 경로 = 지금 golden 경로와 같은 계산
    const LetterboxResult prepared = letterbox(image, inputSize);
    const cv::Mat blob = cv::dnn::blobFromImage(prepared.image, 1.0 / 255.0, inputSize, cv::Scalar(), true, false);
    if (!blob.isContinuous() || blob.total() != count) throw std::runtime_error("확인용 blob 크기가 입력과 다름");
    const float* cpu = blob.ptr<float>();

    if (yuyv != nullptr) letterboxBlobReferenceYuyv(yuyv->data, yuyv->pitch, roi, inputSize, checkReference.data());
    else letterboxBlobReference(image, inputSize, checkReference.data());

    auto compare = [count](const float* a, const float* b, CheckStats& stats) {
        long long different = 0;
        double maxDifference = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                ++different;
                maxDifference = std::max(maxDifference, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])) * 255.0);
            }
        }
        if (different > 0) ++stats.frames;
        stats.values += different;
        stats.maxDifference = std::max(stats.maxDifference, maxDifference);
        return different;
    };
    const long long gpuCpu = compare(checkGpu.data(), cpu, gpuVsCpu);
    const long long gpuReference = compare(checkGpu.data(), checkReference.data(), gpuVsReference);
    const long long referenceCpu = compare(checkReference.data(), cpu, referenceVsCpu);
    ++checkedFrames;

    // 다른 프레임은 앞쪽 몇 개만 바로 찍음
    if ((gpuCpu > 0 || gpuReference > 0 || referenceCpu > 0) && gpuVsCpu.frames + gpuVsReference.frames + referenceVsCpu.frames <= 5) {
        std::cerr << "[GPU 전처리 확인] 입력 " << inputSize.width << "x" << inputSize.height << " 호출 " << checkedFrames
                  << " (원본 " << image.cols << "x" << image.rows << "): GPU≠CPU " << gpuCpu << "개, GPU≠기준 " << gpuReference
                  << "개, 기준≠CPU " << referenceCpu << "개\n";
    }
}

void TensorRTBackend::Impl::printCheckSummary() const {
    auto line = [this](const char* name, const CheckStats& stats) {
        std::cerr << "  " << name << ": 같음 " << (checkedFrames - stats.frames) << " / 다름 " << stats.frames
                  << " (다른 값 " << stats.values << "개, 최대 차 " << stats.maxDifference << "/255)\n";
    };
    std::cerr << "[GPU 전처리 확인] 입력 " << inputSize.width << "x" << inputSize.height << ", 비교한 호출 " << checkedFrames << "\n";
    line("GPU = CPU 경로      ", gpuVsCpu);
    line("GPU = 기준 함수     ", gpuVsReference);
    line("기준 함수 = CPU 경로", referenceVsCpu);
    if (referenceVsCpu.values > 0) {
        std::cerr << "  → 이 장비 OpenCV 의 resize(v2 는 cvtColor 도)가 일반 식과 다름 (HAL 등). 비트 일치 전제가 깨짐 → 21절 비교 기준(픽셀 차·박스)으로 봄\n";
    } else if (gpuVsReference.values > 0) {
        std::cerr << "  → 기준 함수와 GPU 가 다름 = 커널·업로드 문제\n";
    } else if (gpuVsCpu.values == 0) {
        std::cerr << "  → 입력 텐서가 CPU 경로와 비트 단위로 같음\n";
    }
}

// GPU 후보 목록 vs CPU 경로(cv::minMaxLoc) vs CPU 기준 함수(scanYoloCandidate). 후보의 7값(번호·클래스·점수·박스)을 비트 단위로 비교함
void TensorRTBackend::Impl::comparePostprocessWithCpu(const std::vector<YoloCandidate>& gpu) {
    // CPU 경로·기준 함수는 출력 텐서 전체가 필요함 (측정 경로에서는 이 D2H 가 없음)
    checkCuda(cudaMemcpy(hostOutput, deviceOutput, outputBytes, cudaMemcpyDeviceToHost), "확인용 출력 D2H");
    const int rows = static_cast<int>(outputDims.d[1]);
    const int cols = static_cast<int>(outputDims.d[2]);
    const std::vector<YoloCandidate> cpu = scanYoloOutput(hostOutput, rows, cols, checkThreshold);
    const std::vector<YoloCandidate> reference = scanYoloOutputReference(hostOutput, rows, cols, checkThreshold);

    // 다른 후보 수 = 같은 자리끼리 다른 것 + 한쪽에만 있는 것
    auto compare = [](const std::vector<YoloCandidate>& a, const std::vector<YoloCandidate>& b, PostCheckStats& stats) {
        const std::size_t common = std::min(a.size(), b.size());
        long long different = static_cast<long long>(std::max(a.size(), b.size()) - common);
        for (std::size_t i = 0; i < common; ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(YoloCandidate)) != 0) ++different;
        }
        if (different > 0) ++stats.frames;
        stats.candidates += different;
        return different;
    };
    const long long gpuCpu = compare(gpu, cpu, postGpuVsCpu);
    const long long gpuReference = compare(gpu, reference, postGpuVsReference);
    const long long referenceCpu = compare(reference, cpu, postReferenceVsCpu);
    ++postCheckedFrames;

    // 다른 프레임은 앞쪽 몇 개만 바로 찍음
    if ((gpuCpu > 0 || gpuReference > 0 || referenceCpu > 0) && postGpuVsCpu.frames + postGpuVsReference.frames + postReferenceVsCpu.frames <= 5) {
        std::cerr << "[GPU 후처리 확인] 입력 " << inputSize.width << "x" << inputSize.height << " 호출 " << postCheckedFrames
                  << ": 후보 GPU " << gpu.size() << " / CPU " << cpu.size() << " / 기준 " << reference.size()
                  << "개, GPU≠CPU " << gpuCpu << "개, GPU≠기준 " << gpuReference << "개, 기준≠CPU " << referenceCpu << "개\n";
    }
}

void TensorRTBackend::Impl::printPostCheckSummary() const {
    auto line = [this](const char* name, const PostCheckStats& stats) {
        std::cerr << "  " << name << ": 같음 " << (postCheckedFrames - stats.frames) << " / 다름 " << stats.frames
                  << " (다른 후보 " << stats.candidates << "개)\n";
    };
    std::cerr << "[GPU 후처리 확인] 입력 " << inputSize.width << "x" << inputSize.height << ", 비교한 호출 " << postCheckedFrames << "\n";
    line("GPU = CPU 경로      ", postGpuVsCpu);
    line("GPU = 기준 함수     ", postGpuVsReference);
    line("기준 함수 = CPU 경로", postReferenceVsCpu);
    if (postReferenceVsCpu.candidates > 0) {
        std::cerr << "  → 이 장비 cv::minMaxLoc 이 \"같은 값이면 앞 인덱스\" 규칙과 다르거나 출력에 NaN 이 있음. 비트 일치 전제가 깨짐\n";
    } else if (postGpuVsReference.candidates > 0) {
        std::cerr << "  → 기준 함수와 GPU 가 다름 = 커널·D2H 문제\n";
    } else if (postGpuVsCpu.candidates == 0) {
        std::cerr << "  → 후보 목록이 CPU 경로와 비트 단위로 같음\n";
    }
}

// ------------------------------------------------------------
// 생성자: 엔진 준비 → I/O 텐서 조사 → 버퍼 할당 → 주소 바인딩
// ------------------------------------------------------------

TensorRTBackend::TensorRTBackend(const std::string& modelPath, const std::string& precision, float confidenceThreshold, float nmsThreshold,
                                 const cv::Size& expectedInputSize, const std::string& calibrationList, const Int8Tuning& int8Tuning,
                                 const PreprocessOptions& preprocess, const PostprocessOptions& postprocess)
    : impl_(std::make_unique<Impl>()), confidenceThreshold_(confidenceThreshold), nmsThreshold_(nmsThreshold) {
    using namespace nvinfer1;

    enginePath_ = engineFileFor(modelPath, precision, int8Tuning.variant);

    // 1) 엔진 읽기. 오래됐거나 없거나 못 읽으면 빌드
    std::vector<char> blob;
    if (!engineIsStale(modelPath, enginePath_)) {
        blob = readFile(enginePath_);
    }

    impl_->runtime.reset(createInferRuntime(impl_->logger));
    if (!impl_->runtime) throw std::runtime_error("TensorRT runtime 생성 실패");

    if (!blob.empty()) {
        impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
        if (!impl_->engine) {
            std::cerr << "[TensorRT WARN] 엔진 파일을 못 읽음 (다른 GPU/버전에서 만든 것일 수 있음) — 다시 빌드함: " << enginePath_ << '\n';
        }
    }

    if (!impl_->engine) {
        std::cerr << "[TensorRT] 엔진 빌드 시작 (" << precision << "): " << modelPath << " — Jetson 에서 수 분 걸림\n";
        const auto buildStart = std::chrono::steady_clock::now();
        blob = buildEngine(modelPath, precision, calibrationList, int8Tuning, impl_->logger);
        const double buildSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - buildStart).count();

        std::ofstream out(enginePath_, std::ios::binary);
        if (!out) throw std::runtime_error("엔진 파일 저장 실패: " + enginePath_);
        out.write(blob.data(), static_cast<std::streamsize>(blob.size()));
        out.close();
        engineWasBuilt_ = true;
        std::cerr << "[TensorRT] 엔진 빌드 완료 " << buildSeconds << "s → " << enginePath_ << '\n';

        impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
        if (!impl_->engine) throw std::runtime_error("방금 빌드한 엔진을 못 읽음: " + enginePath_);
    }

    impl_->context.reset(impl_->engine->createExecutionContext());
    if (!impl_->context) throw std::runtime_error("TensorRT execution context 생성 실패");

    // 2) I/O 텐서 조사. yolov8n 은 입력 1개(images), 출력 1개(output0)
    const int tensorCount = impl_->engine->getNbIOTensors();
    for (int i = 0; i < tensorCount; ++i) {
        const char* name = impl_->engine->getIOTensorName(i);
        const TensorIOMode mode = impl_->engine->getTensorIOMode(name);
        const Dims dims = impl_->engine->getTensorShape(name);
        const DataType type = impl_->engine->getTensorDataType(name);

        if (type != DataType::kFLOAT) {
            throw std::runtime_error(std::string("I/O 텐서가 float32 가 아님: ") + name);
        }

        if (mode == TensorIOMode::kINPUT) {
            if (!impl_->inputName.empty()) throw std::runtime_error("입력 텐서가 두 개 이상임");
            impl_->inputName = name;
            impl_->inputDims = dims;
        } else if (mode == TensorIOMode::kOUTPUT) {
            if (!impl_->outputName.empty()) throw std::runtime_error("출력 텐서가 두 개 이상임");
            impl_->outputName = name;
            impl_->outputDims = dims;
        }
    }
    if (impl_->inputName.empty() || impl_->outputName.empty()) {
        throw std::runtime_error("입력 또는 출력 텐서를 못 찾음");
    }

    // 입력은 [1, 3, H, W]. 정사각형이 아니어도 됨 (Crop 용 288x640)
    const Dims& in = impl_->inputDims;
    if (in.nbDims != 4 || in.d[0] != 1 || in.d[1] != 3) {
        throw std::runtime_error("지원하지 않는 입력 형태 " + dimsToString(in) + " (기대: [1, 3, H, W])");
    }
    impl_->inputSize = cv::Size(static_cast<int>(in.d[3]), static_cast<int>(in.d[2]));

    // 호출자가 기대한 크기와 엔진 크기가 다르면 멈춤
    // (예: 288x640 ONNX 를 줬는데 640x640 엔진 캐시를 읽어 버린 경우)
    if (impl_->inputSize != expectedInputSize) {
        throw std::runtime_error("엔진 입력 크기 " + std::to_string(impl_->inputSize.height) + "x" + std::to_string(impl_->inputSize.width)
            + " 가 기대한 크기 " + std::to_string(expectedInputSize.height) + "x" + std::to_string(expectedInputSize.width) + " 와 다름 (HxW): " + enginePath_);
    }

    // 출력은 [1, 84, 8400] 처럼 3차원
    if (impl_->outputDims.nbDims != 3 || impl_->outputDims.d[0] != 1) {
        throw std::runtime_error("지원하지 않는 출력 형태 " + dimsToString(impl_->outputDims) + " (기대: [1, C, N])");
    }

    impl_->inputBytes = volume(impl_->inputDims) * sizeof(float);
    impl_->outputBytes = volume(impl_->outputDims) * sizeof(float);

    // 3) 버퍼 할당. 호스트는 pinned 로 잡아야 비동기 복사가 실제로 비동기가 됨
    checkCuda(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
    checkCuda(cudaMalloc(&impl_->deviceInput, impl_->inputBytes), "cudaMalloc(input)");
    checkCuda(cudaMalloc(&impl_->deviceOutput, impl_->outputBytes), "cudaMalloc(output)");
    checkCuda(cudaMallocHost(reinterpret_cast<void**>(&impl_->hostInput), impl_->inputBytes), "cudaMallocHost(input)");
    checkCuda(cudaMallocHost(reinterpret_cast<void**>(&impl_->hostOutput), impl_->outputBytes), "cudaMallocHost(output)");

    // 4) 주소 바인딩은 버퍼가 고정이라 한 번만 하면 됨
    if (!impl_->context->setTensorAddress(impl_->inputName.c_str(), impl_->deviceInput)) {
        throw std::runtime_error("입력 텐서 주소 바인딩 실패: " + impl_->inputName);
    }
    if (!impl_->context->setTensorAddress(impl_->outputName.c_str(), impl_->deviceOutput)) {
        throw std::runtime_error("출력 텐서 주소 바인딩 실패: " + impl_->outputName);
    }

    // 5) GPU 전처리: /255 값표를 상수 메모리에 올림. 프레임 버퍼·계수표는 첫 프레임 크기를 보고 잡음
    if (preprocess.gpu) {
        const std::array<float, 256> lut = buildBlobLut();
        checkCuda(uploadBlobLut(lut.data()), "blob 값표 업로드");
        impl_->gpuPreprocess = true;
        impl_->gpuPreprocessCheck = preprocess.check;
    }

    // 6) GPU 후처리: 출력 (1, C, N) 의 후보 N 개 자리 (records + flags) 를 장치·호스트(pinned)에 잡고, 시간 재기용 이벤트를 만듦
    if (postprocess.gpu) {
        impl_->outputLayout = yoloOutputLayout(static_cast<int>(impl_->outputDims.d[1]), static_cast<int>(impl_->outputDims.d[2]));
        if (impl_->outputLayout.channels <= 4) {
            throw std::runtime_error("GPU 후처리: 출력 채널이 4 이하라 클래스 점수가 없음 " + dimsToString(impl_->outputDims));
        }
        impl_->scanBytes = static_cast<std::size_t>(impl_->outputLayout.columns) * (sizeof(YoloCandidate) + 1);
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&impl_->deviceScan), impl_->scanBytes), "cudaMalloc(scan)");
        checkCuda(cudaMallocHost(reinterpret_cast<void**>(&impl_->hostScan), impl_->scanBytes), "cudaMallocHost(scan)");
        checkCuda(cudaEventCreate(&impl_->eventInferenceDone), "cudaEventCreate(inference)");
        checkCuda(cudaEventCreate(&impl_->eventPostprocessDone), "cudaEventCreate(postprocess)");
        impl_->gpuPostprocess = true;
        impl_->gpuPostprocessCheck = postprocess.check;
        impl_->checkThreshold = confidenceThreshold;
    }

    std::cerr << "[TensorRT] 준비 완료 " << precision
              << " 입력 " << impl_->inputName << dimsToString(impl_->inputDims)
              << " 출력 " << impl_->outputName << dimsToString(impl_->outputDims)
              << " 전처리 " << (preprocess.gpu ? (preprocess.check ? "GPU (CPU 경로와 비교)" : "GPU") : "CPU")
              << " 후처리 " << (postprocess.gpu ? (postprocess.check ? "GPU (CPU 경로와 비교)" : "GPU") : "CPU") << '\n';
}

bool TensorRTBackend::usesGpuPreprocess() const { return impl_->gpuPreprocess; }

TensorRTBackend::~TensorRTBackend() = default;

// ------------------------------------------------------------
// 추론
// ------------------------------------------------------------
// 단계 구분은 OpenCVDNNBackend 와 맞춤
//   preprocess  : letterbox + blob (CPU). GPU 전처리면 업로드 + 커널 + sync
//   inference   : H2D 복사 + enqueue + D2H 복사 + 동기화. GPU 전처리면 H2D 없음
//                 GPU 후처리면 출력 텐서 전체 D2H 대신 후보 훑기 커널 + flags·records D2H (gpuPostprocess 가 그 GPU 시간)
//   postprocess : 디코드 + NMS (CPU). GPU 후처리면 후보 모으기 + 좌표 복원 + NMS
// 경로마다 "추론" 칸에 든 것이 달라서(H2D·D2H·커널) 칸끼리 바로 비교하지 않음. Full + Crop YOLO 합·프레임 p50 으로 비교함

std::vector<Detection> TensorRTBackend::infer(const cv::Mat& image, InferenceTiming* timing) {
    return runInference(image, nullptr, cv::Rect(), timing);
}

// v2 (--camera-zero-copy): image 는 같은 영역의 BGR (좌표 복원 크기·check 비교용). 입력 텐서는 YUYV 버퍼에서 만듦
std::vector<Detection> TensorRTBackend::inferYuyv(const cv::Mat& image, const YuyvBuffer& yuyv, const cv::Rect& roi, InferenceTiming* timing) {
    if (!impl_->gpuPreprocess) throw std::logic_error("YUYV 직접 입력은 --gpu-preprocess 백엔드만 받음");
    // 버퍼 정보 검사. 틀린 값으로 커널을 돌리면 GPU 가 등록한 범위 밖을 읽음 (잘못 읽거나 CUDA 오류)
    if (yuyv.data == nullptr || yuyv.width <= 0 || yuyv.height <= 0 || yuyv.width % 2 != 0) {
        throw std::invalid_argument("YUYV 버퍼가 없거나 크기가 잘못됨 (폭은 양의 짝수여야 함)");
    }
    if (yuyv.pitch < static_cast<std::size_t>(yuyv.width) * 2) {
        throw std::invalid_argument("YUYV 줄 간격이 폭 × 2 보다 작음");
    }
    // 커널이 읽는 끝 = 마지막 줄 시작 + 폭 × 2. 버퍼 길이(= 등록 길이)가 이보다 짧으면 마지막 줄에서 범위 밖으로 나감
    const std::size_t requiredBytes = static_cast<std::size_t>(yuyv.height - 1) * yuyv.pitch + static_cast<std::size_t>(yuyv.width) * 2;
    if (yuyv.bufferBytes < requiredBytes) {
        throw std::invalid_argument("YUYV 버퍼 길이가 영상 크기보다 짧음");
    }
    if (roi.x < 0 || roi.y < 0 || roi.width <= 0 || roi.height <= 0 || roi.x + roi.width > yuyv.width || roi.y + roi.height > yuyv.height) {
        throw std::invalid_argument("YUYV roi 가 버퍼 밖임");
    }
    if (roi.size() != image.size()) throw std::invalid_argument("YUYV roi 크기가 BGR image 와 다름");
    return runInference(image, &yuyv, roi, timing);
}

std::vector<Detection> TensorRTBackend::runInference(const cv::Mat& image, const YuyvBuffer* yuyv, const cv::Rect& roi, InferenceTiming* timing) {
    Impl& t = *impl_;

    // 전처리
    const auto preprocessStart = std::chrono::steady_clock::now();
    LetterboxResult prepared{};
    LetterboxTiming letterboxTiming;
    std::chrono::steady_clock::time_point blobStart;
    std::chrono::steady_clock::time_point blobEnd;
    if (t.gpuPreprocess) {
        // GPU 경로: decode 에 쓸 축소 비율·여백은 CPU letterbox 와 같은 함수로 계산함 (그림은 안 만듦)
        const LetterboxGeometry geometry = computeLetterboxGeometry(image.size(), t.inputSize);
        prepared.scale = geometry.scale;
        prepared.padX = geometry.padLeft;
        prepared.padY = geometry.padTop;
        if (yuyv != nullptr) t.runGpuLetterboxYuyv(*yuyv, roi, geometry);
        else t.runGpuLetterbox(image, geometry);
        // 전처리 시간을 따로 재려고 여기서 기다림 (sync 1번 추가)
        checkCuda(cudaStreamSynchronize(t.stream), "GPU 전처리 sync");
    } else {
        prepared = letterbox(image, t.inputSize, &letterboxTiming);
        blobStart = std::chrono::steady_clock::now();
        cv::Mat blob = cv::dnn::blobFromImage(prepared.image, 1.0 / 255.0, t.inputSize, cv::Scalar(), true, false);
        blobEnd = std::chrono::steady_clock::now();

        if (!blob.isContinuous() || blob.total() * sizeof(float) != t.inputBytes) {
            throw std::runtime_error("blob 크기가 엔진 입력과 다름");
        }
        // 한 번 더 복사하는 이유: blob 은 일반 메모리라 pinned 버퍼로 옮겨야 비동기 H2D 가 됨
        // (GPU 전처리 경로는 이 복사와 H2D 가 없음)
        std::memcpy(t.hostInput, blob.ptr<float>(), t.inputBytes);
    }
    const auto preprocessEnd = std::chrono::steady_clock::now();

    // --gpu-preprocess-check: 입력 텐서를 CPU 경로와 비교함 (측정 구간 밖)
    std::chrono::steady_clock::time_point inferenceStart = preprocessEnd;
    if (t.gpuPreprocess && t.gpuPreprocessCheck) {
        t.compareWithCpu(image, yuyv, roi);
        inferenceStart = std::chrono::steady_clock::now();
    }

    // 추론
    if (!t.gpuPreprocess) {
        checkCuda(cudaMemcpyAsync(t.deviceInput, t.hostInput, t.inputBytes, cudaMemcpyHostToDevice, t.stream), "H2D");
    }
    if (!t.context->enqueueV3(t.stream)) {
        throw std::runtime_error("TensorRT enqueueV3 실패");
    }
    std::vector<Detection> detections;
    std::chrono::steady_clock::time_point inferenceEnd;
    std::chrono::steady_clock::time_point postprocessEnd;
    double checkMilliseconds = 0.0;   // --gpu-postprocess-check 비교 시간 (후처리 시간에서 뺌)
    std::optional<double> gpuPostprocessMilliseconds;
    if (t.gpuPostprocess) {
        // GPU 후처리: 출력 텐서를 호스트로 안 가져옴. 같은 stream 에서 커널이 후보를 훑고 flags·records 만 D2H 함
        checkCuda(cudaEventRecord(t.eventInferenceDone, t.stream), "추론 끝 이벤트");
        checkCuda(launchScanCandidatesKernel(static_cast<const float*>(t.deviceOutput), t.outputLayout, confidenceThreshold_,
                                             t.deviceFlags(), t.deviceRecords(), t.stream),
                  "후보 훑기 커널");
        checkCuda(cudaMemcpyAsync(t.hostScan, t.deviceScan, t.scanBytes, cudaMemcpyDeviceToHost, t.stream), "후보 D2H");
        checkCuda(cudaEventRecord(t.eventPostprocessDone, t.stream), "후처리 끝 이벤트");
        checkCuda(cudaStreamSynchronize(t.stream), "cudaStreamSynchronize");
        inferenceEnd = std::chrono::steady_clock::now();

        // 후처리 (CPU): 후보 모으기 → 좌표 복원·필터·NMS (decodeYoloOutput 의 2단계와 같은 코드)
        const std::vector<YoloCandidate> candidates = gatherYoloCandidates(t.hostFlags(), t.hostRecords(), t.outputLayout.columns);
        if (t.gpuPostprocessCheck) {
            // 측정 구간 밖: 출력 텐서 전체를 가져와 CPU 경로와 비교함
            const auto checkStart = std::chrono::steady_clock::now();
            t.comparePostprocessWithCpu(candidates);
            checkMilliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - checkStart).count();
        }
        detections = restoreYoloCandidates(candidates, prepared, image.size(), confidenceThreshold_, nmsThreshold_);
        postprocessEnd = std::chrono::steady_clock::now();

        float elapsed = 0.0F;
        checkCuda(cudaEventElapsedTime(&elapsed, t.eventInferenceDone, t.eventPostprocessDone), "후처리 이벤트 시간");
        gpuPostprocessMilliseconds = static_cast<double>(elapsed);
    } else {
        checkCuda(cudaMemcpyAsync(t.hostOutput, t.deviceOutput, t.outputBytes, cudaMemcpyDeviceToHost, t.stream), "D2H");
        checkCuda(cudaStreamSynchronize(t.stream), "cudaStreamSynchronize");
        inferenceEnd = std::chrono::steady_clock::now();

        // 후처리. 계산은 OpenCVDNNBackend 와 같은 YoloCommon 코드를 씀
        detections = decodeYoloOutput(
            t.hostOutput,
            static_cast<int>(t.outputDims.d[1]),
            static_cast<int>(t.outputDims.d[2]),
            prepared, image.size(), confidenceThreshold_, nmsThreshold_);
        postprocessEnd = std::chrono::steady_clock::now();
    }

    if (timing != nullptr) {
        timing->preprocessMilliseconds = std::chrono::duration<double, std::milli>(preprocessEnd - preprocessStart).count();
        timing->inferenceMilliseconds = std::chrono::duration<double, std::milli>(inferenceEnd - inferenceStart).count();
        timing->postprocessMilliseconds = std::chrono::duration<double, std::milli>(postprocessEnd - inferenceEnd).count() - checkMilliseconds;
        timing->gpuPostprocessMilliseconds = gpuPostprocessMilliseconds;
        if (t.gpuPreprocess) {
            timing->gpuPreprocessMilliseconds = timing->preprocessMilliseconds;
        } else {
            timing->resizeMilliseconds = letterboxTiming.resizeMilliseconds;
            timing->padMilliseconds = letterboxTiming.padMilliseconds;
            timing->blobMilliseconds = std::chrono::duration<double, std::milli>(blobEnd - blobStart).count();
            timing->pinnedCopyMilliseconds = std::chrono::duration<double, std::milli>(preprocessEnd - blobEnd).count();
        }
    }

    return detections;
}