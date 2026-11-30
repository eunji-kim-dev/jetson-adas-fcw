/*
 * Blackbox ADAS Project - Step 7 Final
 *
 * 주요 기능:
 * 1. YOLOv8n ONNX 객체 검출
 * 2. 차량 그룹 단위 NMS
 * 3. Kalman Filter 기반 다중 객체 추적
 * 4. 내 차선 선행 차량 선택
 * 5. 바운딩박스 높이 변화 기반 TTC Proxy 계산
 * 6. 햇빛/자동 노출 변화와 실제 장면 전환 분리
 * 7. 원거리 도로 crop 보조 추론
 * 8. 포함형/비정상 종횡비 중복 박스 제거
 * 9. 한국어 상태 정보와 경고 문구 출력
 *
 * 주의:
 * TTC-P는 실제 거리 센서로 계산한 TTC가 아니라
 * 영상 속 객체 크기 변화로 추정한 상대적인 TTC Proxy
 */
#include "perception/Classes.hpp"
#include "perception/Detection.hpp"
#include "perception/Frame.hpp"
#include "perception/FrameSource.hpp"
#include "perception/InferenceBackend.hpp"
#include "perception/MultiObjectTracker.hpp"
#include "perception/ThreadedFrameSource.hpp"
#include "perception/V4l2CameraSource.hpp"
#include "perception/VideoFileSource.hpp"
#include "perception/YoloDetector.hpp"
#include "adas/LeadSelector.hpp"
#include "adas/WarningPolicy.hpp"
#include "adas/RiskAnalyzer.hpp"
#include "adas/RoadHomography.hpp"
#include "logging/RunLogger.hpp"
#include "RunOptions.hpp"
#include "JetsonEnv.hpp"
#include <opencv2/core.hpp>
#ifdef ADAS_HAS_FREETYPE
#include <opencv2/freetype.hpp>
#endif
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

/*
 * 편집된 테스트 영상의 장면 전환을 감지
 *
 * 이 프로젝트의 입력 영상은 하나의 연속 주행 영상이 아니라
 * 서로 다른 도로 장면이 이어 붙여진 영상
 *
 * 장면이 갑자기 바뀌었는데도 이전 장면의 Tracking ID,
 * TTC-P 이력, 경고 유지 카운터를 그대로 사용하면
 * 새 장면에 아무 차량이 없어도 이전 경고가 잠깐 남을 수 있음
 *
 * 감지 방법:
 * 1. 프레임을 320×180 회색 영상으로 축소
 * 2. 이전 프레임과 평균 절대 차이(MAD) 계산
 * 3. 밝기 히스토그램 상관계수 계산
 * 4. 전역 평균 밝기 이동량(mean shift) 계산
 * 5. 전체 변화량 중 전역 밝기 이동이 차지하는 비율(shiftRatio) 계산
 * 6. 전역 밝기 이동을 제거한 compensatedDiff 계산
 * 7. 구조 변화가 남아 있을 때만 실제 장면 전환으로 판단
 *
 * 동영상 13초 장면 전환 오검출 오류 수정
 * 태양이 구조물 뒤로 가려졌다 다시 나타날 때 자동 노출이 크게 변하면서
 * rawDiff와 히스토그램 변화가 실제 컷처럼 커지는 문제가 있었음
 * 노출 변화는 diff 대부분이 화면 전체의 동일한 밝기 이동에서 발생하므로
 * |meanShift| / rawDiff 비율을 추가해 실제 컷과 구분함
 *   shiftRatio >= 0.50 : 전역 밝기 변화가 지배적 → 노출 변화로 판단
 *   shiftRatio <  0.50 : 구조 변화 비중이 큼 → 장면 전환 후보 유지
 */
class SceneChangeDetector {
public:
    bool update(const cv::Mat& frame, float* meanAbsoluteDifference = nullptr, float* histogramCorrelation = nullptr, float* brightnessShiftRatio = nullptr, float* brightnessCompensatedDifference = nullptr) {
        cv::Mat resized;
        cv::resize(frame, resized, cv::Size(320, 180));

        cv::Mat gray;
        cv::cvtColor(resized, gray, cv::COLOR_BGR2GRAY);

        cv::Mat histogram;
        const int channels[] = {0};
        const int histogramSize[] = {64};
        const float range[] = {0.0F, 256.0F};
        const float* ranges[] = {range};

        cv::calcHist(&gray, 1, channels, cv::Mat(), histogram, 1, histogramSize, ranges, true, false);
        cv::normalize(histogram, histogram, 1.0, 0.0, cv::NORM_L1);

        // 첫 프레임에는 비교 대상이 없으므로 현재 프레임만 저장하고 장면 전환은 아니라고 반환
        if (previousGray_.empty() || previousHistogram_.empty()) {
            previousGray_ = gray.clone();
            previousHistogram_ = histogram.clone();

            if (meanAbsoluteDifference != nullptr) *meanAbsoluteDifference = 0.0F;
            if (histogramCorrelation != nullptr) *histogramCorrelation = 1.0F;
            if (brightnessShiftRatio != nullptr) *brightnessShiftRatio = 0.0F;
            if (brightnessCompensatedDifference != nullptr) *brightnessCompensatedDifference = 0.0F;

            return false;
        }

        cv::Mat difference;
        cv::absdiff(gray, previousGray_, difference);

        const float frameDifference = static_cast<float>(cv::mean(difference)[0]);
        const float correlation = static_cast<float>(cv::compareHist(previousHistogram_, histogram, cv::HISTCMP_CORREL));

        // 동영상 13초 햇빛/자동 노출 오검출 수정
        // 현재 프레임과 이전 프레임의 평균 밝기 차이를 계산
        const float currentMean = static_cast<float>(cv::mean(gray)[0]);
        const float previousMean = static_cast<float>(cv::mean(previousGray_)[0]);
        const float meanShift = currentMean - previousMean;

        // 전체 프레임 변화량 중
        // 화면 전체가 균일하게 밝아지거나 어두워진 성분의 비율
        const float shiftRatio = std::abs(meanShift) / std::max(frameDifference, 1e-3F);

        // 전역 밝기 이동(meanShift)을 제거한 뒤에도
        // 실제 구조 변화가 얼마나 남아 있는지 계산
        cv::Mat currentFloat, previousFloat;
        gray.convertTo(currentFloat, CV_32F);
        previousGray_.convertTo(previousFloat, CV_32F);

        cv::Mat compensatedDifferenceImage = currentFloat - previousFloat;
        compensatedDifferenceImage -= meanShift;

        cv::Mat compensatedAbsolute;
        cv::absdiff(compensatedDifferenceImage, cv::Scalar::all(0), compensatedAbsolute);

        const float compensatedDifference = static_cast<float>(cv::mean(compensatedAbsolute)[0]);

        if (meanAbsoluteDifference != nullptr) *meanAbsoluteDifference = frameDifference;
        if (histogramCorrelation != nullptr) *histogramCorrelation = correlation;
        if (brightnessShiftRatio != nullptr) *brightnessShiftRatio = shiftRatio;
        if (brightnessCompensatedDifference != nullptr) *brightnessCompensatedDifference = compensatedDifference;

        /*
         * 동영상 전체 프레임 재측정 결과:
         *   실제 컷의 shiftRatio            : 약 0.11 ~ 0.26
         *   햇빛/자동 노출 변화의 shiftRatio : 약 0.59 ~ 0.93
         *
         * 따라서 0.50을 기준으로 전역 밝기 변화와 실제 장면 전환을 분리
         * compensatedDifference는 평균 밝기 이동을 제거한 뒤에도
         * 실제 구조 변화가 남는지 확인하는 보조 조건
         */
        constexpr float diffThreshold = 20.0F;
        constexpr float histogramThreshold = 0.78F;
        constexpr float maximumExposureShiftRatio = 0.50F;
        constexpr float compensatedDiffThreshold = diffThreshold * 0.80F;

        const bool sceneChanged = frameDifference >= diffThreshold &&
                                  correlation <= histogramThreshold &&
                                  shiftRatio < maximumExposureShiftRatio &&
                                  compensatedDifference >= compensatedDiffThreshold;

        previousGray_ = gray.clone();
        previousHistogram_ = histogram.clone();

        return sceneChanged;
    }

private:
    cv::Mat previousGray_;
    cv::Mat previousHistogram_;
};

/*
 * OpenCV 기본 Hershey 글꼴은 한글을 지원하지 않음
 * 따라서 opencv_contrib의 FreeType 모듈과 시스템에 설치된
 * 나눔고딕 또는 Noto Sans CJK 글꼴을 사용
 */
class KoreanTextRenderer {
public:
    bool initialize() {
#ifndef ADAS_HAS_FREETYPE
        // freetype 없는 빌드에서는 OpenCV 기본 Hershey 글꼴로 대체
        fontPath_ = "OpenCV Hershey fallback";
        return true;
#else
        std::vector<std::string> fontCandidates;
        if (const char* customFont = std::getenv("ADAS_KOREAN_FONT")) {
            if (*customFont != '\0') fontCandidates.emplace_back(customFont);
        }
        fontCandidates.insert(fontCandidates.end(), {
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf",
        });

        for (const std::string& fontPath : fontCandidates) {
            if (!std::filesystem::exists(fontPath)) continue;
            try {
                renderer_ = cv::freetype::createFreeType2();
                renderer_->loadFontData(fontPath, 0);
                fontPath_ = fontPath;
                return true;
            } catch (const cv::Exception&) {
                renderer_.release();
            }
        }
        return false;
#endif
    }

    void putText(cv::Mat& image, const std::string& text, const cv::Point& origin,
                 int fontHeight, const cv::Scalar& color, int thickness = -1) const {
#ifdef ADAS_HAS_FREETYPE
        renderer_->putText(image, text, origin, fontHeight, color,
                           thickness, cv::LINE_AA, false);
#else
        cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, fontHeight / 24.0,
                    color, std::max(thickness, 2), cv::LINE_AA);
#endif
    }

    cv::Size getTextSize(const std::string& text, int fontHeight,
                         int thickness, int* baseline) const {
#ifdef ADAS_HAS_FREETYPE
        return renderer_->getTextSize(text, fontHeight, thickness, baseline);
#else
        return cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fontHeight / 24.0,
                               std::max(thickness, 2), baseline);
#endif
    }

    const std::string& fontPath() const { return fontPath_; }

private:
#ifdef ADAS_HAS_FREETYPE
    cv::Ptr<cv::freetype::FreeType2> renderer_;
#endif
    std::string fontPath_;
};

std::string getRiskNameKorean(RiskLevel level) {
    switch (level) {
        case RiskLevel::Safe: return "안전";
        case RiskLevel::Caution: return "주의";
        case RiskLevel::Danger: return "위험";
    }
    return "알 수 없음";
}

void drawCenteredKoreanText(KoreanTextRenderer& renderer, cv::Mat& frame, const std::string& text, int y, int fontHeight, const cv::Scalar& color) {
    int baseline = 0;
    const cv::Size textSize = renderer.getTextSize(text, fontHeight, -1, &baseline);
    const int x = std::max(0, (frame.cols - textSize.width) / 2);
    renderer.putText(frame, text, cv::Point(x, y), fontHeight, color, -1);
}

int main(int argc, char* argv[]) {
    RunOptions options;
    if (!parseRunOptions(argc, argv, "adas", options)) return 1;
    // --camera 면 장치 경로가 입력 이름이 됨 (결과 파일은 results/video0_frames.csv 처럼 장치 이름으로)
    const bool useCamera = !options.cameraDevice.empty();
    const std::string inputName = useCamera ? options.cameraDevice : options.inputPath;
    const std::string& backendName = options.backendName;
    // --ttc-mode homography|both: TTR-H 분기를 돌림 (5-2). homography 면 화면 배너도 H. proxy 면 기존 그대로 (golden 보존)
    const bool homographyMode = options.ttcMode != "proxy";
    const bool homographyBanner = options.ttcMode == "homography";

    const std::string modelPath = "models/yolov8n.onnx";
    const std::string inputStem = std::filesystem::path(inputName).stem().string();
    const std::string outputPath = "results/" + inputStem + "_output.avi";
    const std::string csvPath = "results/" + inputStem + "_frames.csv";
    // 경고 배너 기록용. 골든 MD5 대상인 _frames.csv 와 분리함
    const std::string bannerCsvPath = "results/" + inputStem + "_banner.csv";
    // LEAD 선정 로그. --lead-select-log 일 때만 씀
    const std::string leadSelectCsvPath = "results/" + inputStem + "_lead_select.csv";
    // TTC-P·배너 판정 사슬 진단 로그. --diag-log 일 때만 씀
    const std::string diagCsvPath = "results/" + inputStem + "_diag.csv";

    std::filesystem::create_directories("results");

    if (!std::filesystem::exists(modelPath)) {
        std::cerr << "[ERROR] YOLO 모델 없음: " << modelPath << '\n';
        return 1;
    }
    if (!options.cropModelPath.empty() && !std::filesystem::exists(options.cropModelPath)) {
        std::cerr << "[ERROR] crop 모델 없음: " << options.cropModelPath << '\n';
        return 1;
    }

    KoreanTextRenderer koreanText;
    if (!koreanText.initialize()) {
        std::cerr << "[ERROR] 한글 글꼴 탐색/로드 실패\n필요한 패키지 설치 명령:\nsudo apt install -y libopencv-contrib-dev fonts-nanum\n";
        return 1;
    }
    std::cout << "[SUCCESS] 한글 글꼴: " << koreanText.fontPath() << '\n';

    constexpr float detectorThreshold = 0.10F;
    constexpr float nmsThreshold = 0.45F;

    // 추론 엔진은 --backend로 선택하고, YoloDetector는 backend 종류를 알지 못함
    // --crop-model 이 있으면 원거리 crop 추론용 백엔드를 하나 더 만듦 (같은 backend 종류, 다른 모델·입력 크기)
    // int8 실험 설정 (정식 엔진이면 전부 기본값). Full·Crop 두 엔진에 같은 설정을 씀
    Int8Tuning int8Tuning;
    int8Tuning.variant = options.int8Variant;
    int8Tuning.calibrator = options.int8Calibrator;
    int8Tuning.shuffleSeed = options.int8ShuffleSeed;
    int8Tuning.fp32Head = options.int8Fp32Head;
    int8Tuning.fp16Layers = options.int8Fp16Layers;
    if (!options.int8Variant.empty()) {
        std::cout << "[INFO] int8 실험: variant=" << options.int8Variant << " calibrator=" << options.int8Calibrator
                  << " shuffle_seed=" << options.int8ShuffleSeed << " fp32_head=" << (options.int8Fp32Head ? 1 : 0)
                  << " fp16_layers=" << (options.int8Fp16Layers.empty() ? "-" : options.int8Fp16Layers) << '\n';
    }
    // --lead-rule cropedge: 검출기 단계 규칙이라 YoloDetector 를 만들 때 넘김 (LeadRuleFlags 에는 안 넣음)
    const bool cropEdgeRule = std::find(options.leadRules.begin(), options.leadRules.end(), "cropedge") != options.leadRules.end();
    // --gpu-preprocess: Full·Crop 두 엔진 모두 GPU 커널로 입력을 만듦 (기본 꺼짐 = CPU 경로)
    PreprocessOptions preprocessOptions;
    preprocessOptions.gpu = options.gpuPreprocess;
    preprocessOptions.check = options.gpuPreprocessCheck;
    // --gpu-postprocess: Full·Crop 두 엔진 모두 후보 훑기를 GPU 커널로 함 (기본 꺼짐 = CPU 경로)
    PostprocessOptions postprocessOptions;
    postprocessOptions.gpu = options.gpuPostprocess;
    postprocessOptions.check = options.gpuPostprocessCheck;
    // 카메라 입력을 detector 보다 먼저 선언함 → 끝날 때 detector(카메라 버퍼 CUDA 등록)가 먼저 지워지고 카메라 버퍼(munmap)는 나중에 풀림 (--camera-zero-copy)
    std::unique_ptr<FrameSource> sourcePtr;
    std::unique_ptr<YoloDetector> detectorPtr;
    try {
        // calibration 목록은 tensorrt_int8 이 엔진을 처음 만들 때만 쓰고, 다른 백엔드는 무시함
        std::unique_ptr<InferenceBackend> backend = createInferenceBackend(backendName, modelPath, detectorThreshold, nmsThreshold, cv::Size(640, 640), options.calibList, int8Tuning, preprocessOptions, postprocessOptions);
        std::unique_ptr<InferenceBackend> cropBackend;
        if (!options.cropModelPath.empty()) {
            const cv::Size cropInputSize(options.cropInputWidth, options.cropInputHeight);
            cropBackend = createInferenceBackend(backendName, options.cropModelPath, detectorThreshold, nmsThreshold, cropInputSize, options.cropCalibList, int8Tuning, preprocessOptions, postprocessOptions);
        }
        detectorPtr = std::make_unique<YoloDetector>(std::move(backend), nmsThreshold, std::move(cropBackend), cropEdgeRule);
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] 추론 backend 생성 실패 (backend=" << backendName << ")\n" << error.what() << '\n';
        return 1;
    }
    YoloDetector& detector = *detectorPtr;
    std::cout << "[INFO] 추론 backend: " << backendName << '\n';
    std::cout << "[INFO] 전처리: " << (options.gpuPreprocessCheck ? "GPU 커널 + CPU 경로 비교 (--gpu-preprocess-check, 측정용 아님)"
                                       : options.gpuPreprocess ? "GPU 커널 (--gpu-preprocess)" : "CPU (letterbox + blob)")
              << (options.cameraZeroCopy ? " / 카메라 YUYV 버퍼를 GPU 가 직접 읽음 (--camera-zero-copy, v2)" : "") << '\n';
    std::cout << "[INFO] 후처리: " << (options.gpuPostprocessCheck ? "GPU 커널 + CPU 경로 비교 (--gpu-postprocess-check, 측정용 아님)"
                                       : options.gpuPostprocess ? "GPU 커널 (--gpu-postprocess, 좌표 복원·NMS 는 CPU)" : "CPU (전치 + minMaxLoc + NMS)") << '\n';
    if (options.cropModelPath.empty()) {
        std::cout << "[INFO] crop 추론: 전체 프레임과 같은 모델 (640x640)\n";
    } else {
        std::cout << "[INFO] crop 추론: " << options.cropModelPath << " (" << options.cropInputHeight << "x" << options.cropInputWidth << ")\n";
    }

    // 영상 입력은 FrameSource 인터페이스 뒤에 둠
    // --camera 면 V4L2 카메라, 아니면 영상 파일. --threaded-capture 면 그 위에 캡처 스레드를 씌움
    // 둘 다 없으면 예전과 같은 VideoFileSource 동기 경로 (golden 보존)
    try {
        if (useCamera) {
            auto camera = std::make_unique<V4l2CameraSource>(options.cameraDevice, 640, 480, 30.0);
            // --camera-zero-copy: 버퍼를 다음 read() 까지 들고 있음 → captured.yuyv 를 GPU 가 직접 읽음 (GPU 전처리 v2)
            camera->setHoldBuffer(options.cameraZeroCopy);
            sourcePtr = std::move(camera);
        } else {
            sourcePtr = std::make_unique<VideoFileSource>(inputName);
        }
        if (options.threadedCapture) sourcePtr = std::make_unique<ThreadedFrameSource>(std::move(sourcePtr));
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
    FrameSource& source = *sourcePtr;
    if (useCamera) {
        std::cout << "[INFO] 입력: 카메라 " << options.cameraDevice << " " << source.width() << "x" << source.height()
                  << " YUYV @ " << source.fps() << "fps (자동 노출 끔)\n";
    } else {
        std::cout << "[INFO] 입력: 영상 파일 " << inputName << '\n';
    }
    std::cout << "[INFO] 캡처: " << (options.threadedCapture ? "스레드 분리 (최신 프레임 우선)" : "동기 (읽기와 처리를 한 스레드에서)") << '\n';

    const int width = source.width();
    const int height = source.height();
    const double sourceFps = source.fps();

    // --no-video 면 writer 를 열지 않음. 안 열린 writer 는 write/release 가 no-op
    cv::VideoWriter writer;
    if (options.writeVideo) {
        writer.open(outputPath, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), sourceFps, cv::Size(width, height));
        if (!writer.isOpened()) {
            std::cerr << "[ERROR] 결과 영상 생성 실패: " << outputPath << '\n';
            return 1;
        }
    }

    std::ofstream csvFile(csvPath);
    if (!csvFile.is_open()) {
        std::cerr << "[ERROR] CSV 생성 실패: " << csvPath << '\n';
        return 1;
    }

    csvFile << "frame,sceneChanged,numDetections,detections,numTracks,tracks,activeLeadId,riskLevel,ttc\n";

    // 프레임별 riskLevel 과 별개로, 실제 운전자에게 뜨는 배너 단계를 기록함
    // 8프레임·3프레임 연속 확인과 유지 시간을 거친 값이라 riskLevel 과 다를 수 있음
    std::ofstream bannerCsv(bannerCsvPath);
    if (!bannerCsv.is_open()) {
        std::cerr << "[ERROR] 배너 CSV 생성 실패: " << bannerCsvPath << '\n';
        return 1;
    }
    // TTR-H 모드면 P·H 를 나란히 붙임. bannerLevel 은 실제 화면 배너 (proxy·both = P, homography = H). proxy 는 기존 열 그대로
    bannerCsv << "frame,bannerLevel,activeLeadId,ttc";
    if (homographyMode) bannerCsv << ",p_banner,h_banner,ttc_p,ttr_h,h_state";
    bannerCsv << '\n';

    // 프레임·차량 트랙별 LEAD 선정 근거. leadScore 가 비어 있으면 eligible=0 — laneCandidate·laneStreak 로 이유를 가름
    std::ofstream leadSelectCsv;
    if (options.leadSelectLog) {
        leadSelectCsv.open(leadSelectCsvPath);
        if (!leadSelectCsv.is_open()) {
            std::cerr << "[ERROR] LEAD 선정 로그 생성 실패: " << leadSelectCsvPath << '\n';
            return 1;
        }
        leadSelectCsv << "frame,trackId,classId,insideEgoLane,laneHeld,laneCandidate,laneStreak,requiredStreak,eligible,laneOverlap,groundX,groundY,passingBy,held,bonnet,rankPenalty,leadScore,isLead\n";
    }

    // 프레임·차량 트랙별 TTC-P 판정 사슬
    // 관측(박스·절단 보정) → 샘플·이력 리셋 → 지표 → 원시 단계 → 안정화 → 게이트 → 보존(held) → 배너 카운터 → 배너
    std::ofstream diagCsv;
    if (options.diagLog) {
        diagCsv.open(diagCsvPath);
        if (!diagCsv.is_open()) {
            std::cerr << "[ERROR] 진단 로그 생성 실패: " << diagCsvPath << '\n';
            return 1;
        }
        diagCsv << "frame,trackId,classId,x,y,w,rawHeight,boxHeight,aspect,truncated,groundY,sampleCount,historyReset,"
                   "heightGrowthRatio,logHeightRate,groundSpeed,ttcP,rawLevel,stableLevel,gated,observationHeld,"
                   "isAnalysisTarget,isLead,isLeadTarget,laneOverlap,passingBy,"
                   "bannerLeadId,dangerCandidateFrames,cautionCandidateFrames,dangerHoldRemaining,banner";
        // TTR-H 모드면 H 판정 사슬(거리 → 회귀 → 상태 → 원시 → 안정화 → 게이트 → H 배너 카운터 → H 배너)을 뒤에 붙임
        if (homographyMode) {
            diagCsv << ",distanceM,hSamples,hSpeedMps,hResidualM,ttrH,hState,hRawLevel,hLevel,hGated,"
                       "hDangerCandidateFrames,hCautionCandidateFrames,hBanner";
        }
        diagCsv << '\n';
    }
    // 한 프레임의 트랙 행을 모았다가, 시간 측정이 다 끝난 뒤 배너 열을 붙여 씀 (진단 로그가 측정 구간에 안 들어가게)
    struct DiagTrackRow {
        int trackId;
        int classId;
        cv::Rect box;
        RiskResult rawRisk;
        bool gated;
        bool analysisTarget;
        bool lead;
        bool leadTarget;
        float laneOverlap;
        bool passingBy;
        bool homographyGated;   // TTR-H 모드: 게이트가 H 단계를 바꿈
    };
    std::vector<DiagTrackRow> diagRows;

    // 넓은 도로 관심 영역
    // 실제 위험 판단은 아래 egoLaneRoi의 선행 차량 한 대에만 적용
    const std::vector<cv::Point> roadRoi = {
        cv::Point(static_cast<int>(width * 0.37F), static_cast<int>(height * 0.64F)),
        cv::Point(static_cast<int>(width * 0.64F), static_cast<int>(height * 0.64F)),
        cv::Point(static_cast<int>(width * 0.96F), static_cast<int>(height * 0.96F)),
        cv::Point(static_cast<int>(width * 0.04F), static_cast<int>(height * 0.96F))
    };

    // 내 차량이 주행하는 차선 ROI (LEAD 후보 판정에 쓰임)
    // --lane-roi 가 있으면 영상별로 찍은 픽셀 좌표(TL,TR,BR,BL)를 쓰고,
    // 없으면 기존 테스트 영상 기준 화면 비율 ROI 를 그대로 씀 (golden 보존)
    std::vector<cv::Point> egoLaneRoi;
    if (options.laneRoiPx.empty()) {
        egoLaneRoi = {
            cv::Point(static_cast<int>(width * 0.40F), static_cast<int>(height * 0.65F)),
            cv::Point(static_cast<int>(width * 0.48F), static_cast<int>(height * 0.65F)),
            cv::Point(static_cast<int>(width * 0.68F), static_cast<int>(height * 0.95F)),
            cv::Point(static_cast<int>(width * 0.10F), static_cast<int>(height * 0.95F))
        };
        std::cout << "[INFO] ego lane ROI: 기본 비율 ROI 사용\n";
    } else {
        for (std::size_t k = 0; k < 8; k += 2) {
            const int x = options.laneRoiPx[k];
            const int y = options.laneRoiPx[k + 1];
            // 영상 크기를 벗어난 점은 라벨과 영상이 안 맞는 신호이므로 바로 종료함
            if (x < 0 || x >= width || y < 0 || y >= height) {
                std::cerr << "[ERROR] --lane-roi 점 (" << x << "," << y << ") 이 영상 크기 "
                          << width << "x" << height << " 를 벗어남\n";
                return 1;
            }
            egoLaneRoi.emplace_back(x, y);
        }
        std::cout << "[INFO] ego lane ROI: --lane-roi 사용 TL(" << egoLaneRoi[0].x << "," << egoLaneRoi[0].y
                  << ") TR(" << egoLaneRoi[1].x << "," << egoLaneRoi[1].y
                  << ") BR(" << egoLaneRoi[2].x << "," << egoLaneRoi[2].y
                  << ") BL(" << egoLaneRoi[3].x << "," << egoLaneRoi[3].y << ")\n";
    }

    // --lead-rule 플래그. 없으면 전부 false = 기존 규칙 (golden 보존)
    // 이름 목록은 RunOptions 에서 이미 검사됐음. 표기용 문자열은 run_summary 의 lead_rule 에도 그대로 씀
    LeadRuleFlags leadRules;
    bool rawConfirmRule = false;   // TTC-P 새 배너를 원시 위험 3회로 확정함. 기본 꺼짐임
    std::string leadRuleText;
    for (const std::string& rule : options.leadRules) {
        if (rule == "overlap") leadRules.overlap = true;
        else if (rule == "history") leadRules.history = true;
        else if (rule == "gap") leadRules.gap = true;
        else if (rule == "passby") leadRules.passby = true;
        else if (rule == "gate") leadRules.gate = true;
        else if (rule == "bonnet") leadRules.bonnet = true;
        else if (rule == "hold") leadRules.hold = true;
        else if (rule == "rank") leadRules.rank = true;
        else if (rule == "edge") leadRules.edge = true;
        else if (rule == "bottom") leadRules.bottom = true;
        else if (rule == "rawconfirm") rawConfirmRule = true;
        else if (rule == "turn") leadRules.turn = true;
        if (!leadRuleText.empty()) leadRuleText += ',';
        leadRuleText += rule;
    }
    if (leadRules.turn && !leadRules.passby) {
        std::cerr << "[ERROR] turn은 passby와 같이 사용해야 함\n";
        return 1;
    }
    BackgroundMotionEstimator backgroundMotionEstimator;
    std::ofstream turnCsv;
    if (leadRules.turn && options.diagLog) {
        turnCsv.open("results/" + inputStem + "_turn.csv");
        if (!turnCsv.is_open()) {
            std::cerr << "[ERROR] turn 진단 로그 생성 실패\n";
            return 1;
        }
        turnCsv << "frame,trackId,motionValid,dxPixels,leftCount,rightCount,leftDxPixels,rightDxPixels,"
                   "windowDx,rawDrift,correctedDrift,correctionUsed,passingByRaw,passingBy,held,isLead,motionMs,motionState\n";
    }
    if (leadRuleText.empty()) leadRuleText = "none";
    std::cout << "[INFO] LEAD 규칙: " << (options.leadRules.empty() ? "기본 (접지점 lane 안 후보, 60% 게이트)" : leadRuleText) << '\n';

    // --ttc-mode homography|both: 노면 4점으로 변환표 H 를 만듦. 영상 크기와 안 맞거나 점이 틀리면 바로 종료함
    RoadHomography roadHomography;
    std::string roadPointsText;
    if (homographyMode) {
        if (options.roadResWidth > 0 && (options.roadResWidth != width || options.roadResHeight != height)) {
            std::cerr << "[ERROR] --road-res " << options.roadResWidth << "x" << options.roadResHeight << " 가 영상 크기 "
                      << width << "x" << height << " 와 다름 (노면 4점을 다른 해상도에서 찍음)\n";
            return 1;
        }
        std::array<cv::Point2d, 4> roadPoints;
        std::ostringstream roadPointsStream;
        for (std::size_t k = 0; k < 8; ++k) {
            if (k > 0) roadPointsStream << ',';
            roadPointsStream << options.roadPointsPx[k];
        }
        for (std::size_t k = 0; k < 4; ++k) roadPoints[k] = cv::Point2d(options.roadPointsPx[2 * k], options.roadPointsPx[2 * k + 1]);
        roadPointsText = roadPointsStream.str();
        std::string roadError;
        if (!RoadHomography::create(roadPoints, options.roadWidthM, options.roadLengthM, width, height, options.bonnetY.value_or(-1), roadHomography, roadError)) {
            std::cerr << "[ERROR] 노면 변환표 생성 실패: " << roadError << '\n';
            return 1;
        }
        std::cout << "[INFO] TTC 모드: " << options.ttcMode << " (노면 4점 " << roadPointsText << ", 기준 줄 y " << roadHomography.referenceRow()
                  << ", Z_c " << cv::format("%.2f", roadHomography.referenceDepthM()) << " m, 배너 " << (homographyBanner ? "H" : "P") << ")\n";
    }

    MultiObjectTracker tracker(0.25F, 0.10F, 3, 20);
    LeadSelector leadSelector(roadRoi, egoLaneRoi, sourceFps, leadRules, width);
    WarningPolicy warningPolicy(sourceFps, height, leadRules);
    // history 규칙이면 연속 프레임 높이 40% 붕괴 시 이력 초기화를 켬. bonnet·hold 는 관측 분류(classifyObservations)를 켬
    // bottom 은 화면 안 아래 변 누락 프레임의 높이 보정을 켬
    RiskAnalyzer riskAnalyzer(sourceFps, height, 15, 60, leadRules.history ? 0.40F : 0.0F, leadRules.bonnet, leadRules.hold, leadRules.bottom);
    // TTR-H: 분기를 켜고, 배너 카운터를 P 와 공유하지 않게 WarningPolicy 를 하나 더 둠 (규칙·게이트 설정은 같음)
    if (homographyMode) riskAnalyzer.setRoadHomography(roadHomography);
    WarningPolicy homographyWarningPolicy(sourceFps, height, leadRules);
    /*
     * 장면 전환 직후에는 이전 장면의 추적과 TTC-P 이력이
     * 새 장면으로 이어지지 않도록 약 0.5초 동안 위험 분석을 쉼
     *
     * 이 시간 동안 RiskAnalyzer에는 모든 객체를
     * isLeadTarget=false로 전달해 기존 ID의 기록도 초기화
     */
    const int sceneWarmupFrames = std::max(1, static_cast<int>(std::round(sourceFps * 0.5)));
    int sceneWarmupRemaining = 0;

    // 실행 로그 (results/runs/<run_id>/raw_frame_log.csv, run_summary.json)
    RunMetadata runMetadata;
    runMetadata.runId = options.runId.empty() ? RunLogger::defaultRunId(inputStem, backendName) : options.runId;
    runMetadata.powerMode = options.powerMode;
    runMetadata.backend = backendName;
    // "tensorrt_fp16" → "fp16" 처럼 백엔드 이름에서 정밀도를 뽑음. opencv_dnn 은 fp32
    runMetadata.precision = backendName.rfind("tensorrt_", 0) == 0 ? backendName.substr(std::string("tensorrt_").size()) : "fp32";
    runMetadata.temperatureStartC = jetson_env::readSocTemperatureC();
    runMetadata.jetsonClocks = jetson_env::readJetsonClocksActive();
    runMetadata.opencvVersion = CV_VERSION;
    runMetadata.inputSource = useCamera ? "camera" : "video_file";
    runMetadata.inputName = inputName;
    // 장치 노드는 해시할 파일이 아니므로 카메라는 비워 둠
    runMetadata.inputHash = useCamera ? "" : RunLogger::hashFile(inputName);
    runMetadata.resolution = std::to_string(width) + "x" + std::to_string(height);
    runMetadata.sourceFps = sourceFps;
    // 프레임마다의 실제 클럭은 raw_frame_log 의 capture_ts_clock 열에 따로 남음
    runMetadata.captureTsClock = toString(useCamera ? CaptureTimestampClock::Monotonic : CaptureTimestampClock::Stream);
    runMetadata.captureTsSource = toString(useCamera ? CaptureTimestampSource::V4l2Monotonic : CaptureTimestampSource::VideoPts);
    runMetadata.captureMode = options.threadedCapture ? "threaded" : "sync";
    runMetadata.model = modelPath;
    runMetadata.modelHash = RunLogger::hashFile(modelPath);
    runMetadata.fullCropStrategy = "full+crop_every_frame";
    // 어느 crop 모델·입력 크기로 돌렸는지 run_summary 에 남김 (9/28 구조 비교용)
    if (options.cropModelPath.empty()) {
        runMetadata.cropModel = "same_as_model";
        runMetadata.cropInput = "640x640";
    } else {
        runMetadata.cropModel = options.cropModelPath;
        runMetadata.cropInput = std::to_string(options.cropInputHeight) + "x" + std::to_string(options.cropInputWidth);
    }
    // 어느 전처리 경로로 나온 결과인지 run_summary 에 남김 (GPU 경로 비교용)
    // --camera-zero-copy 면 gpu_zero_copy (check 와 같이 돌면 gpu_zero_copy_check)
    runMetadata.preprocess = options.cameraZeroCopy ? (options.gpuPreprocessCheck ? "gpu_zero_copy_check" : "gpu_zero_copy")
                           : options.gpuPreprocessCheck ? "gpu_check" : options.gpuPreprocess ? "gpu" : "cpu";
    // 어느 후처리 경로로 나온 결과인지 run_summary 에 남김 (GPU 후처리 비교용)
    runMetadata.postprocess = options.gpuPostprocessCheck ? "gpu_check" : options.gpuPostprocess ? "gpu" : "cpu";
    // 영상별 ROI 가 달라지므로 어느 ROI 로 나온 결과인지 run_summary 에 남김
    if (options.laneRoiPx.empty()) {
        runMetadata.laneRoi = "default";
    } else {
        std::ostringstream roiStream;
        for (std::size_t k = 0; k < options.laneRoiPx.size(); ++k) {
            if (k > 0) roiStream << ',';
            roiStream << options.laneRoiPx[k];
        }
        runMetadata.laneRoi = roiStream.str();
    }    
    // 어느 LEAD 규칙으로 나온 결과인지 run_summary 에 남김 (플래그별 효과 비교용)
    runMetadata.leadRule = leadRuleText;
    // TTR-H 실험 조건. proxy 면 노면 값은 빈 칸·null
    runMetadata.ttcMode = options.ttcMode;
    if (homographyMode) {
        runMetadata.roadPoints = roadPointsText;
        runMetadata.roadWidthM = options.roadWidthM;
        runMetadata.roadLengthM = options.roadLengthM;
        runMetadata.roadFrame = options.roadFrame;
        if (options.roadResWidth > 0) runMetadata.roadResolution = std::to_string(options.roadResWidth) + "x" + std::to_string(options.roadResHeight);
        runMetadata.bonnetY = options.bonnetY;
        runMetadata.roadStatus = options.roadStatus;
        runMetadata.d0M = options.d0M;
        runMetadata.referenceDepthM = roadHomography.referenceDepthM();
    }
    runMetadata.detectionInterval = 1;
    runMetadata.confidenceThreshold = detectorThreshold;
    runMetadata.nmsThreshold = nmsThreshold;
    runMetadata.warmupFrames = options.warmupFrames;
    runMetadata.measuredFrames = options.measuredFrames;
    // 평가 기준은 최적화 실험 전에 고정해야 하므로 인자로 받음
    // 안 주면 예전처럼 영상 fps 기준 (1000/fps) 을 씀
    runMetadata.deadlineMs = options.deadlineMs > 0.0 ? options.deadlineMs : 1000.0 / sourceFps;
 
    std::unique_ptr<RunLogger> runLoggerPtr;
    try {
        runLoggerPtr = std::make_unique<RunLogger>("results/runs", runMetadata);
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] 실행 로그 생성 실패\n" << error.what() << '\n';
        return 1;
    }
    RunLogger& runLogger = *runLoggerPtr;
    std::cout << "[INFO] 실행 로그: " << runLogger.runDirectory() << " (git " << runLogger.gitCommit().substr(0, 12) << (runLogger.gitDirty() ? ", dirty" : "") << ")\n";
    if (runLogger.gitDirty()) std::cout << "[WARN] working tree 가 dirty 상태 — 이 실행의 측정값은 baseline 으로 쓰지 않음\n";

    SceneChangeDetector sceneChangeDetector;
    Frame captured;
    int processedFrames = 0;
    double totalInferenceMilliseconds = 0.0, totalFullYoloMilliseconds = 0.0, totalFarYoloMilliseconds = 0.0, totalPostprocessMilliseconds = 0.0;
    // 카메라 입력 요약용 (준비 구간 포함 전체 합. 준비 구간을 뺀 값은 analyze_runs.py 가 냄)
    double totalFrameAgeMs = 0.0, maxFrameAgeMs = 0.0;
    std::int64_t totalSourceDrops = 0, totalAppDrops = 0;

    const auto totalStart = std::chrono::steady_clock::now();

    auto readStart = std::chrono::steady_clock::now();
    while (source.read(captured)) {
        // 프레임이 앱 손에 들어온 순간 (파일: 디코더 반환, 카메라: DQBUF 반환)
        const auto dequeueTime = std::chrono::steady_clock::now();
        cv::Mat& frame = captured.image;
        ++processedFrames;

        // 반드시 ROI, 박스, 글씨를 그리기 전의 원본 프레임으로 장면 전환을 감지
        float sceneDifference = 0.0F, sceneHistogramCorrelation = 1.0F, sceneShiftRatio = 0.0F, sceneCompensatedDifference = 0.0F;
        const bool sceneChanged = sceneChangeDetector.update(frame, &sceneDifference, &sceneHistogramCorrelation, &sceneShiftRatio, &sceneCompensatedDifference);

        if (sceneChanged) {
            // 이전 장면에서 유지 중이던 경고를 즉시 제거
            warningPolicy.reset();
            sceneWarmupRemaining = sceneWarmupFrames;

            // 새 장면에서는 이전 장면의 LEAD/lane 체류/횡이동 이력을 사용하지 않음
            leadSelector.reset();
            backgroundMotionEstimator.reset();
            // 이전 장면의 Kalman Track과 TTC-P 이력을 새 장면으로 넘기지 않음
            // nextTrackId_는 tracker.reset() 안에서 유지되어 ID는 실행 전체에서 유일함
            tracker.reset(); riskAnalyzer.reset();

            std::cout << "[SCENE CHANGE] frame=" << processedFrames << " diff=" << std::fixed << std::setprecision(2) << sceneDifference << " histogram=" << sceneHistogramCorrelation << " shiftRatio=" << sceneShiftRatio << " compensatedDiff=" << sceneCompensatedDifference << '\n';
        } else if (sceneDifference >= 20.0F && sceneShiftRatio >= 0.50F) {
            // 동영상 13초/17초 햇빛 변화 트러블슈팅 확인용 로그
            // rawDiff는 크지만 shiftRatio가 0.50 이상이면
            // 실제 컷이 아니라 전역 밝기/자동 노출 변화로 걸러진 상태
            std::cout << "[EXPOSURE CHANGE] frame=" << processedFrames << " diff=" << std::fixed << std::setprecision(2) << sceneDifference << " histogram=" << sceneHistogramCorrelation << " shiftRatio=" << sceneShiftRatio << " compensatedDiff=" << sceneCompensatedDifference << '\n';
        }
        const auto sceneEnd = std::chrono::steady_clock::now();

        const bool riskAnalysisEnabled = sceneWarmupRemaining <= 0;
        const auto inferenceStart = std::chrono::steady_clock::now();
        std::vector<Detection> detections;
        DetectionTiming detectionTiming;

        try {
            // --camera-zero-copy: 이 프레임의 카메라 YUYV 버퍼를 같이 넘김 → Full·Crop 입력을 GPU 가 그 버퍼에서 직접 만듦 (v2)
            detections = detector.detect(frame, &detectionTiming, options.cameraZeroCopy ? &captured.yuyv : nullptr);
        } catch (const std::exception& error) {
            std::cerr << "[ERROR] 객체 검출 실패: " << error.what() << '\n';
            return 1;
        }

        const double fullYoloMilliseconds = detectionTiming.fullYoloMilliseconds;
        const double farYoloMilliseconds = detectionTiming.farYoloMilliseconds;
        const double postprocessMilliseconds = detectionTiming.postprocessMilliseconds;

        const auto inferenceEnd = std::chrono::steady_clock::now();
        const double inferenceMilliseconds = std::chrono::duration<double, std::milli>(inferenceEnd - inferenceStart).count();
        totalInferenceMilliseconds += inferenceMilliseconds;
        totalFullYoloMilliseconds += fullYoloMilliseconds;
        totalFarYoloMilliseconds += farYoloMilliseconds;
        totalPostprocessMilliseconds += postprocessMilliseconds;

        const double averageInferenceMilliseconds = totalInferenceMilliseconds / static_cast<double>(processedFrames);
        std::cout << std::fixed << std::setprecision(2) << "[PERF] frame=" << processedFrames << " | Full YOLO=" << fullYoloMilliseconds << " ms" << " | Far YOLO=" << farYoloMilliseconds << " ms" << " | Post=" << postprocessMilliseconds << " ms" << " | Total=" << inferenceMilliseconds << " ms" << " | AVG=" << averageInferenceMilliseconds << " ms\n";

        const auto trackingStart = std::chrono::steady_clock::now();
        const std::vector<TrackedObject> trackedObjects = tracker.update(detections);
        const auto trackingEnd = std::chrono::steady_clock::now();

        // 박스·ROI·글씨를 그리기 전의 원본 프레임으로 배경 이동을 추정함
        BackgroundMotionResult backgroundMotion;
        double backgroundMotionMs = 0.0;
        if (leadRules.turn) {
            const auto motionStart = std::chrono::steady_clock::now();
            backgroundMotion = backgroundMotionEstimator.update(frame, detections, trackedObjects);
            backgroundMotionMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - motionStart).count();
        }
        // hold/bonnet: 관측 분류를 LEAD 선택보다 먼저 함. 두 규칙이 꺼져 있으면 빈 목록이라 기존 동작
        riskAnalyzer.classifyObservations(trackedObjects, processedFrames);
        leadSelector.update(trackedObjects, riskAnalysisEnabled, &riskAnalyzer.observationStates(),
                            leadRules.turn ? &backgroundMotion : nullptr);
        const int activeLeadId = leadSelector.activeLeadId();
        const std::unordered_map<int, ObjectGeometry>& geometryById = leadSelector.geometryById();

        // 도로 ROI(초록)는 화면 비율 고정이라 영상마다 안 맞고 판정에도 안 쓰여서 그리지 않음 (9/30)
        cv::polylines(frame, egoLaneRoi, true, cv::Scalar(255, 255, 255), 3);

        int objectsOnRoad = 0, objectsInEgoLane = 0;
        RiskResult leadRisk;
        bool leadRawDangerObserved = false;   // 이번 프레임의 유효한 원시 DANGER 관측임
        RiskResult leadHomographyRisk;  // TTR-H 모드: LEAD 의 H 단계(게이트 뒤). level·ttcSeconds 가 H 값
        bool leadRiskFound = false;
        diagRows.clear();

        for (const TrackedObject& trackedObject : trackedObjects) {
            const auto geometryIterator = geometryById.find(trackedObject.trackId);
            if (geometryIterator == geometryById.end()) continue;
            const ObjectGeometry& geometry = geometryIterator->second;

            if (geometry.insideRoad) ++objectsOnRoad;
            if (geometry.insideEgoLane) ++objectsInEgoLane;

            // ego lane 차량은 LEAD가 되기 전부터 TTC-P 샘플을 축적한다.
            // 실제 CAUTION/DANGER 단계 판정은 activeLeadId 한 대에만 수행한다.
            //
            // history 규칙이면 lane 여부와 관계없이 차량 클래스 트랙 전부에 샘플을 쌓음
            // 후보가 돼야 이력이 시작되면 후보를 일찍 잡아도 샘플 10개를 또 기다림 (10번: 후보 85 → LEAD 92 → 샘플 부족)
            // 도로 ROI 로도 거르지 않음 — 10번 85 프레임 접지점 y=575 가 도로 ROI(64%) 밖이라
            // bonnet 확정 트랙은 분석 대상에서도 뺌
            const bool isAnalysisTarget = riskAnalysisEnabled && isVehicleClass(trackedObject.classId) && (leadRules.history || geometry.laneHeld) && !geometry.bonnetSuspect;
            const bool isLeadTarget = riskAnalysisEnabled && trackedObject.trackId == activeLeadId && geometry.laneHeld;
            
            const RiskResult rawRisk = riskAnalyzer.update(trackedObject, isAnalysisTarget, isLeadTarget, processedFrames);
            
            const RiskResult risk = warningPolicy.applyGeometryGate(rawRisk, geometry, isLeadTarget);

            // TTR-H: 같은 게이트·passing-by 를 H 단계에 따로 적용함. level·valid·ttcSeconds 칸에 H 값을 넣어 게이트를 통과시킴
            RiskResult homographyRisk;
            if (homographyMode) {
                RiskResult homographyInput = rawRisk;
                homographyInput.level = rawRisk.hLevel;
                homographyInput.valid = rawRisk.hValid;
                homographyInput.ttcSeconds = rawRisk.ttrH;
                homographyRisk = homographyWarningPolicy.applyGeometryGate(homographyInput, geometry, isLeadTarget);
            }

            if (leadSelectCsv.is_open() && isVehicleClass(trackedObject.classId)) {
                leadSelectCsv << processedFrames << ',' << trackedObject.trackId << ',' << trackedObject.classId << ','
                              << (geometry.insideEgoLane ? 1 : 0) << ',' << (geometry.laneHeld ? 1 : 0) << ','
                              << (geometry.laneCandidate ? 1 : 0) << ',' << geometry.laneStreak << ',' << geometry.requiredStreak << ',' << (geometry.eligible ? 1 : 0) << ','
                              << cv::format("%.3f", geometry.laneOverlap) << ','
                              << geometry.groundPoint.x << ',' << geometry.groundPoint.y << ','
                              << (geometry.passingBy ? 1 : 0) << ',' << (geometry.held ? 1 : 0) << ',' << (geometry.bonnetSuspect ? 1 : 0) << ','
                              << cv::format("%.0f", geometry.rankPenalty) << ','
                              << (std::isfinite(geometry.leadScore) ? cv::format("%.1f", geometry.leadScore) : std::string()) << ','
                              << (trackedObject.trackId == activeLeadId ? 1 : 0) << '\n';
            }

            if (diagCsv.is_open() && isVehicleClass(trackedObject.classId)) {
                diagRows.push_back({trackedObject.trackId, trackedObject.classId, trackedObject.box, rawRisk,
                                    risk.level != rawRisk.level, isAnalysisTarget, trackedObject.trackId == activeLeadId,
                                    isLeadTarget, geometry.laneOverlap, geometry.passingBy,
                                    homographyMode && homographyRisk.level != rawRisk.hLevel});
            }
            if (isLeadTarget) {
                leadRisk = risk;
                leadHomographyRisk = homographyRisk;
                leadRiskFound = true;

                // 안정화 단계가 아직 SAFE여도 현재 원시 DANGER는 기하 조건을 별도로 검사함
                // held나 무효 TTC는 새 위험 관측으로 세지 않음
                if (rawConfirmRule && !rawRisk.observationHeld && rawRisk.valid
                    && std::isfinite(rawRisk.ttcSeconds) && rawRisk.rawLevel == RiskLevel::Danger) {
                    RiskResult rawDangerInput = rawRisk;
                    rawDangerInput.level = rawRisk.rawLevel;
                    const RiskResult rawDangerRisk = warningPolicy.applyGeometryGate(rawDangerInput, geometry, isLeadTarget);
                    leadRawDangerObserved = rawDangerRisk.valid && rawDangerRisk.level == RiskLevel::Danger;
                }
            }

            // bonnet 규칙: 보닛 모양 박스(확정 전 보존 프레임 포함)는 결과 영상에 안 그림. LEAD 는 그대로 그림. 판정·CSV·로그에는 영향 없음
            if (leadRules.bonnet && trackedObject.trackId != activeLeadId && riskAnalyzer.isBonnetShape(trackedObject.box)) continue;

            cv::Scalar boxColor;
            if (!geometry.insideEgoLane) boxColor = cv::Scalar(255, 255, 0);
            else if (!isLeadTarget) boxColor = cv::Scalar(255, 180, 0);
            else if (risk.level == RiskLevel::Danger) boxColor = cv::Scalar(0, 0, 255);
            else if (risk.level == RiskLevel::Caution) boxColor = cv::Scalar(0, 255, 255);
            else boxColor = cv::Scalar(0, 255, 0);

            cv::rectangle(frame, trackedObject.box, boxColor, 3);
            cv::circle(frame, geometry.groundPoint, 6, boxColor, -1);

            std::string label = getClassName(trackedObject.classId) + " ID:" + std::to_string(trackedObject.trackId) + " " + cv::format("%.2f", trackedObject.confidence);

            if (isLeadTarget) {
                label = "LEAD " + label + " " + RiskAnalyzer::toString(risk.level);
                if (risk.valid && std::isfinite(risk.ttcSeconds)) label += cv::format(" TTC-P:%.1fs", risk.ttcSeconds);
                else label += " TTC-P:--";
            } else if (geometry.insideEgoLane) {
                label += " EGO-LANE";
            } else if (geometry.bonnetSuspect) {
                label += " BONNET";
            }
            if (geometry.held) label += " HELD";

            int baseline = 0;
            const cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &baseline);
            const int labelX = std::clamp(trackedObject.box.x, 0, std::max(width - labelSize.width - 10, 0));
            const int labelTop = std::max(trackedObject.box.y, labelSize.height + 10);

            cv::rectangle(frame, cv::Point(labelX, labelTop - labelSize.height - 10), cv::Point(labelX + labelSize.width + 10, labelTop), boxColor, cv::FILLED);
            cv::putText(frame, label, cv::Point(labelX + 5, labelTop - 5), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
        }

        /*
         * LEAD 차량 시각화는 항상 마지막에 한 번 더 그려 최상위 레이어로 유지
         *
         * trackedObjects 순서에 따라 LEAD가 먼저 그려지면 뒤에 그려지는 다른
         * 차량의 bbox/라벨이 LEAD 박스를 가릴 수 있음
         * 판정 로직은 그대로 두고, 모든 객체 렌더링이 끝난 뒤
         * 현재 LEAD의 bbox/라벨만 다시 그림
         */
        if (riskAnalysisEnabled && activeLeadId >= 0 && leadRiskFound) {
            const auto leadIterator = std::find_if(trackedObjects.begin(), trackedObjects.end(), [&](const TrackedObject& candidate) { return candidate.trackId == activeLeadId; });
            const auto leadGeometryIterator = leadIterator != trackedObjects.end() ? geometryById.find(activeLeadId) : geometryById.end();

            // overlap 규칙으로 잡힌 LEAD 는 접지점이 lane 밖일 수 있으므로 laneHeld 로도 그림 (기본 규칙은 그대로)
            if (leadIterator != trackedObjects.end() && leadGeometryIterator != geometryById.end()
                && (leadGeometryIterator->second.insideEgoLane || (leadRules.overlap && leadGeometryIterator->second.laneHeld))) {
                const TrackedObject& trackedObject = *leadIterator;
                const ObjectGeometry& geometry = leadGeometryIterator->second;
                cv::Scalar leadBoxColor;

                if (leadRisk.level == RiskLevel::Danger) leadBoxColor = cv::Scalar(0, 0, 255);
                else if (leadRisk.level == RiskLevel::Caution) leadBoxColor = cv::Scalar(0, 255, 255);
                else leadBoxColor = cv::Scalar(0, 255, 0);

                cv::rectangle(frame, trackedObject.box, leadBoxColor, 3);
                cv::circle(frame, geometry.groundPoint, 6, leadBoxColor, -1);

                std::string leadLabel = "LEAD " + getClassName(trackedObject.classId) + " ID:" + std::to_string(trackedObject.trackId) + " " + cv::format("%.2f", trackedObject.confidence) + " " + RiskAnalyzer::toString(leadRisk.level);
                if (leadRisk.valid && std::isfinite(leadRisk.ttcSeconds)) leadLabel += cv::format(" TTC-P:%.1fs", leadRisk.ttcSeconds);
                else leadLabel += " TTC-P:--";

                int baseline = 0;
                const cv::Size labelSize = cv::getTextSize(leadLabel, cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &baseline);
                const int labelX = std::clamp(trackedObject.box.x, 0, std::max(width - labelSize.width - 10, 0));
                const int labelTop = std::max(trackedObject.box.y, labelSize.height + 10);

                cv::rectangle(frame, cv::Point(labelX, labelTop - labelSize.height - 10), cv::Point(labelX + labelSize.width + 10, labelTop), leadBoxColor, cv::FILLED);
                cv::putText(frame, leadLabel, cv::Point(labelX + 5, labelTop - 5), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
            }
        }

        riskAnalyzer.removeStaleTracks(processedFrames);

        warningPolicy.update(riskAnalysisEnabled, sceneChanged, leadRiskFound, activeLeadId, leadRisk.level,
                             leadRisk.observationHeld, rawConfirmRule, leadRawDangerObserved);
        // TTR-H 배너. 카운터를 P 와 공유하지 않음. hold/bonnet 보존 프레임은 P 와 같이 카운터를 동결함
        if (homographyMode) {
            homographyWarningPolicy.update(riskAnalysisEnabled, sceneChanged, leadRiskFound, activeLeadId, leadHomographyRisk.level, leadRisk.observationHeld);
        }
        // 화면 배너: homography 면 H, proxy·both 면 P
        const RiskLevel screenBannerLevel = homographyBanner ? homographyWarningPolicy.bannerLevel() : warningPolicy.bannerLevel();
        // 이 프레임의 판정(경고 배너)이 확정된 순간
        const auto decisionTime = std::chrono::steady_clock::now();

        // Frame Age = 판정이 끝난 시각 - 카메라 노출 시작 시각
        // 둘 다 CLOCK_MONOTONIC 일 때만 의미 있음. 파일 입력은 PTS 라 계산하지 않음 (기존 출력 그대로)
        totalSourceDrops += captured.droppedBySource;
        totalAppDrops += captured.droppedByApp;
        if (captured.captureTimestampClock == CaptureTimestampClock::Monotonic) {
            const std::int64_t decisionNs = std::chrono::duration_cast<std::chrono::nanoseconds>(decisionTime.time_since_epoch()).count();
            const double frameAgeMs = static_cast<double>(decisionNs - captured.captureTimestampNs) / 1.0e6;
            totalFrameAgeMs += frameAgeMs;
            maxFrameAgeMs = std::max(maxFrameAgeMs, frameAgeMs);
            std::cout << std::fixed << std::setprecision(1) << "[CAM] frame=" << processedFrames << " seq=" << captured.frameSeq
                      << " age=" << frameAgeMs << " ms | drop src=" << captured.droppedBySource << " app=" << captured.droppedByApp << '\n';
        }

        // 장면 전환 직후의 위험 분석 대기 시간을 한 프레임 줄임
        if (sceneWarmupRemaining > 0) --sceneWarmupRemaining;

        // 화면 글자. freetype 없는 빌드는 Hershey 글꼴이라 한글이 ? 로 나와서 영어로 씀
        // (Jetson: OpenCV 4.8 에 freetype 모듈이 4.6 만 있어 끄고 빌드함, 9/13)
#ifdef ADAS_HAS_FREETYPE
        const bool hangulText = true;
#else
        const bool hangulText = false;
#endif
        auto pick = [&](const char* korean, const char* english) { return std::string(hangulText ? korean : english); };

        std::string leadStatus = pick("선행 차량: 없음", "Lead: none");
        if (activeLeadId >= 0 && leadRiskFound) {
            leadStatus = pick("선행 차량 ID:", "Lead ID:") + std::to_string(activeLeadId) + pick("  상태: ", "  State: ")
                       + (hangulText ? getRiskNameKorean(leadRisk.level) : RiskAnalyzer::toString(leadRisk.level));
            if (leadRisk.valid && std::isfinite(leadRisk.ttcSeconds)) {
                leadStatus += "  TTC-P:" + (hangulText ? cv::format("%.1f초", leadRisk.ttcSeconds) : cv::format("%.1fs", leadRisk.ttcSeconds));
            } else {
                leadStatus += "  TTC-P:--";
            }
        }

        // 어느 백엔드·crop 구조로 돌린 영상인지 화면에 남김 (결과 영상 설명용)
        std::vector<std::string> statusLines = {
            pick("프레임: ", "Frame: ") + std::to_string(processedFrames),
            pick("추론 시간: ", "Detect: ") + cv::format("%.1f ms", inferenceMilliseconds),
            pick("내 차선: ", "Ego lane: ") + std::to_string(objectsInEgoLane),
            leadStatus,
            "backend: " + backendName + "  crop: " + runMetadata.cropInput,
        };
        // TTR-H 모드: LEAD 의 TTR-H(게이트 뒤)·H 단계·H 상태·접지점 깊이를 한 줄 더 씀
        if (homographyMode) {
            std::string ttrLine = "TTR-H: --";
            if (activeLeadId >= 0 && leadRiskFound) {
                const RiskResult& h = leadHomographyRisk;
                ttrLine = "TTR-H: " + (std::isfinite(h.ttcSeconds) ? (hangulText ? cv::format("%.1f초", h.ttcSeconds) : cv::format("%.1fs", h.ttcSeconds)) : std::string("--"))
                        + "  " + RiskAnalyzer::toString(h.level) + "  (" + (h.hState[0] != '\0' ? h.hState : "-") + ")";
                if (h.hObserved) ttrLine += cv::format("  Z %.1fm", h.distanceM);
            }
            statusLines.push_back(ttrLine);
        }

        // 밝은 하늘 위에서도 읽히게 글자 뒤를 어둡게 함. 판 크기는 가장 긴 줄에 맞춤
        int panelWidth = 0;
        for (const std::string& line : statusLines) {
            int baseline = 0;
            panelWidth = std::max(panelWidth, koreanText.getTextSize(line, 25, -1, &baseline).width);
        }
        // freetype 글자는 기준점 아래로, Hershey 글자는 기준점 위로 그려져서 판 위치를 다르게 둠
        const int panelTop = hangulText ? 30 : 8;
        const cv::Rect panelRect = cv::Rect(18, panelTop, panelWidth + 24, 32 * static_cast<int>(statusLines.size()) + 14) & cv::Rect(0, 0, width, height);
        cv::Mat panel = frame(panelRect);
        panel.convertTo(panel, -1, 0.45);
        for (std::size_t k = 0; k < statusLines.size(); ++k) {
            koreanText.putText(frame, statusLines[k], cv::Point(30, 40 + 32 * static_cast<int>(k)), 25, cv::Scalar(255, 255, 255));
        }

        // homography 면 화면 배너가 TTR-H 분기에서 온 것임을 글자에 붙임 (proxy·both 는 기존 글자 그대로)
        const std::string bannerSuffix = homographyBanner ? " [TTR-H]" : "";
        if (screenBannerLevel == RiskLevel::Danger) drawCenteredKoreanText(koreanText, frame, pick("위험: 충돌 가능성 높음", "DANGER: collision risk") + bannerSuffix, 58, 34, cv::Scalar(0, 0, 255));
        else if (screenBannerLevel == RiskLevel::Caution) drawCenteredKoreanText(koreanText, frame, pick("주의: 선행 차량 접근 중", "CAUTION: lead vehicle approaching") + bannerSuffix, 58, 31, cv::Scalar(0, 255, 255));

        
        auto sortedDetections = detections;
        auto sortedTracks = trackedObjects;

        std::sort(sortedDetections.begin(), sortedDetections.end(),
          [](const Detection& first, const Detection& second) {
              return std::tie(first.classId, first.box.x, first.box.y, first.box.width, first.box.height)
                   < std::tie(second.classId, second.box.x, second.box.y, second.box.width, second.box.height);
          });

        std::sort(sortedTracks.begin(), sortedTracks.end(),
          [](const TrackedObject& first, const TrackedObject& second) {
              return first.trackId < second.trackId;
          });

        std::ostringstream detectionStream;

        detectionStream << std::fixed << std::setprecision(4);

        for (std::size_t i = 0; i < sortedDetections.size(); ++i) {
            const Detection& detection = sortedDetections[i];
            if (i > 0) detectionStream << ';';

            detectionStream << detection.classId << ':'
                            << detection.box.x << ':'
                            << detection.box.y << ':'
                            << detection.box.width << ':'
                            << detection.box.height << ':'
                            << detection.confidence;
        }

        std::ostringstream trackStream;

        for (std::size_t i = 0; i < sortedTracks.size(); ++i) {
            const TrackedObject& track = sortedTracks[i];
            if (i > 0) trackStream << ';';

            trackStream << track.trackId << ':'
                        << track.classId << ':'
                        << track.box.x << ':'
                        << track.box.y << ':'
                        << track.box.width << ':'
                        << track.box.height;
        }

        const std::string riskLevel = leadRiskFound ? RiskAnalyzer::toString(leadRisk.level) : "NONE";

        std::string ttcText = "inf";

        if (leadRiskFound && std::isfinite(leadRisk.ttcSeconds)) {
            std::ostringstream ttcStream;
            ttcStream << std::fixed << std::setprecision(3) << leadRisk.ttcSeconds;
            ttcText = ttcStream.str();
        }

        // CSV용 데이터 준비
        csvFile
            << processedFrames << ','
            << (sceneChanged ? 1 : 0) << ','
            << detections.size() << ','
            << detectionStream.str() << ','
            << trackedObjects.size() << ','
            << trackStream.str() << ','
            << activeLeadId << ','
            << riskLevel << ','
            << ttcText
            << '\n';

        // 배너 기록. ttcText 는 위에서 만든 값을 그대로 씀. bannerLevel 은 화면 배너 (homography 면 H)
        bannerCsv
            << processedFrames << ','
            << RiskAnalyzer::toString(screenBannerLevel) << ','
            << activeLeadId << ','
            << ttcText;
        // TTR-H 모드: P·H 배너, LEAD 의 TTC-P(= ttc)·TTR-H (둘 다 게이트 뒤, 없으면 inf), H 상태 (LEAD 없으면 빈 칸)
        if (homographyMode) {
            bannerCsv
                << ',' << RiskAnalyzer::toString(warningPolicy.bannerLevel())
                << ',' << RiskAnalyzer::toString(homographyWarningPolicy.bannerLevel())
                << ',' << ttcText
                << ',' << (leadRiskFound && std::isfinite(leadHomographyRisk.ttcSeconds) ? cv::format("%.3f", leadHomographyRisk.ttcSeconds) : std::string("inf"))
                << ',' << (leadRiskFound ? leadHomographyRisk.hState : "");
        }
        bannerCsv << '\n';

        if (options.writeVideo) writer.write(frame);
        const auto outputEnd = std::chrono::steady_clock::now();

        // 실행 로그 한 행 — 어느 측정 구간에도 포함되지 않도록 모든 시각을 잰 뒤에 기록
        FrameRecord record;
        record.frame = processedFrames;
        record.frameSeq = captured.frameSeq;
        record.captureTsNs = captured.captureTimestampNs;
        record.captureTsClock = toString(captured.captureTimestampClock);
        record.captureTsSource = toString(captured.captureTimestampSource);
        record.dequeueTsNs = std::chrono::duration_cast<std::chrono::nanoseconds>(dequeueTime.time_since_epoch()).count();
        record.decisionTsNs = std::chrono::duration_cast<std::chrono::nanoseconds>(decisionTime.time_since_epoch()).count();
        record.captureMs = std::chrono::duration<double, std::milli>(dequeueTime - readStart).count();
        record.sceneMs = std::chrono::duration<double, std::milli>(sceneEnd - dequeueTime).count();
        record.preprocessFullMs = detectionTiming.fullInference.preprocessMilliseconds;
        record.inferenceFullMs = detectionTiming.fullInference.inferenceMilliseconds;
        record.postprocessFullMs = detectionTiming.fullInference.postprocessMilliseconds;
        record.preprocessCropMs = detectionTiming.farInference.preprocessMilliseconds;
        record.inferenceCropMs = detectionTiming.farInference.inferenceMilliseconds;
        record.postprocessCropMs = detectionTiming.farInference.postprocessMilliseconds;
        // 전처리 세부 타이머 (그 경로에 없는 단계는 빈 칸)
        record.resizeFullMs = detectionTiming.fullInference.resizeMilliseconds;
        record.padFullMs = detectionTiming.fullInference.padMilliseconds;
        record.blobFullMs = detectionTiming.fullInference.blobMilliseconds;
        record.pinnedCopyFullMs = detectionTiming.fullInference.pinnedCopyMilliseconds;
        record.resizeCropMs = detectionTiming.farInference.resizeMilliseconds;
        record.padCropMs = detectionTiming.farInference.padMilliseconds;
        record.blobCropMs = detectionTiming.farInference.blobMilliseconds;
        record.pinnedCopyCropMs = detectionTiming.farInference.pinnedCopyMilliseconds;
        record.cropCloneMs = detectionTiming.cropCloneMilliseconds;
        record.gpuPreprocessFullMs = detectionTiming.fullInference.gpuPreprocessMilliseconds;
        record.gpuPreprocessCropMs = detectionTiming.farInference.gpuPreprocessMilliseconds;
        record.gpuPostprocessFullMs = detectionTiming.fullInference.gpuPostprocessMilliseconds;
        record.gpuPostprocessCropMs = detectionTiming.farInference.gpuPostprocessMilliseconds;
        record.mergeMs = postprocessMilliseconds;
        record.detectMs = inferenceMilliseconds;
        record.trackingMs = std::chrono::duration<double, std::milli>(trackingEnd - trackingStart).count();
        record.decisionMs = std::chrono::duration<double, std::milli>(decisionTime - trackingEnd).count();
        record.totalProcessingMs = std::chrono::duration<double, std::milli>(decisionTime - dequeueTime).count();
        record.outputMs = std::chrono::duration<double, std::milli>(outputEnd - decisionTime).count();
        record.deadlineMiss = record.totalProcessingMs > runMetadata.deadlineMs;
        record.detections = static_cast<int>(detections.size());
        record.tracks = static_cast<int>(trackedObjects.size());
        record.leadId = activeLeadId;
        record.leadFound = leadRiskFound;
        if (leadRiskFound && leadRisk.valid && std::isfinite(leadRisk.ttcSeconds)) record.ttcP = leadRisk.ttcSeconds;
        record.riskState = riskLevel;
        record.warningState = RiskAnalyzer::toString(screenBannerLevel);
        record.sceneChanged = sceneChanged;
        record.sourceDrops = captured.droppedBySource;
        record.appDrops = captured.droppedByApp;
        // P 단계는 모든 모드에서, TTR-H 값은 homography·both 에서만 (LEAD 기준)
        if (leadRiskFound) record.pLevel = riskLevel;
        if (homographyMode && leadRiskFound) {
            if (leadHomographyRisk.hObserved) record.distanceM = leadHomographyRisk.distanceM;
            if (std::isfinite(leadHomographyRisk.ttcSeconds)) record.ttrH = leadHomographyRisk.ttcSeconds;
            record.hValid = leadHomographyRisk.hValid;
            record.hLevel = RiskAnalyzer::toString(leadHomographyRisk.level);
        }
        runLogger.writeFrame(record);

        // 진단 로그 — 실행 로그처럼 모든 시각을 잰 뒤에 씀. 배너 열은 이번 프레임 갱신이 끝난 값이라 같은 프레임 행에 똑같이 붙음
        // 지표 열(heightGrowthRatio~ttcP, rawLevel)이 비어 있으면 그 프레임엔 계산 안 됨 (샘플 8개 미만·held·분석 대상 아님)
        for (const DiagTrackRow& row : diagRows) {
            const RiskResult& r = row.rawRisk;
            const bool metricsComputed = !r.observationHeld && r.sampleCount >= 8;
            diagCsv << processedFrames << ',' << row.trackId << ',' << row.classId << ','
                    << row.box.x << ',' << row.box.y << ',' << row.box.width << ',' << row.box.height << ','
                    << (r.boxHeight > 0.0F ? cv::format("%.1f", r.boxHeight) : std::string()) << ','
                    << (r.aspectRatio > 0.0F ? cv::format("%.3f", r.aspectRatio) : std::string()) << ','
                    << (row.box.y + row.box.height >= height - 2 ? 1 : 0) << ','
                    << (r.groundY > 0.0F ? cv::format("%.1f", r.groundY) : std::string()) << ','
                    << r.sampleCount << ',' << r.historyReset << ','
                    << (metricsComputed ? cv::format("%.4f", r.heightGrowthRatio) : std::string()) << ','
                    << (metricsComputed ? cv::format("%.4f", r.logHeightRatePerSecond) : std::string()) << ','
                    << (metricsComputed ? cv::format("%.2f", r.groundSpeedPixelsPerSecond) : std::string()) << ','
                    << (metricsComputed ? (std::isfinite(r.ttcSeconds) ? cv::format("%.3f", r.ttcSeconds) : std::string("inf")) : std::string()) << ','
                    << (metricsComputed ? RiskAnalyzer::toString(r.rawLevel) : std::string()) << ','
                    << RiskAnalyzer::toString(r.level) << ',' << (row.gated ? 1 : 0) << ',' << (r.observationHeld ? 1 : 0) << ','
                    << (row.analysisTarget ? 1 : 0) << ',' << (row.lead ? 1 : 0) << ',' << (row.leadTarget ? 1 : 0) << ','
                    << cv::format("%.3f", row.laneOverlap) << ',' << (row.passingBy ? 1 : 0) << ','
                    << warningPolicy.warningCandidateLeadId() << ',' << warningPolicy.dangerCandidateFrames() << ','
                    << warningPolicy.cautionCandidateFrames() << ',' << warningPolicy.dangerHoldRemaining() << ','
                    << RiskAnalyzer::toString(warningPolicy.bannerLevel());
            // TTR-H 모드: H 열. 회귀 값·hRawLevel 은 이번 프레임 H 를 계산했을 때만 (held·분석 대상 아님이면 빈 칸)
            if (homographyMode) {
                const bool homographyComputed = r.hState[0] != '\0' && std::string(r.hState) != "held";
                diagCsv << ',' << (r.hObserved ? cv::format("%.2f", r.distanceM) : std::string()) << ','
                        << r.hSampleCount << ','
                        << (homographyComputed && r.hSampleCount >= 2 ? cv::format("%.3f", r.hSpeedMps) : std::string()) << ','
                        << (homographyComputed && r.hSampleCount >= 3 ? cv::format("%.3f", r.hResidualM) : std::string()) << ','
                        << (r.hValid ? cv::format("%.3f", r.ttrH) : std::string()) << ','
                        << r.hState << ','
                        << (homographyComputed ? RiskAnalyzer::toString(r.hRawLevel) : std::string()) << ','
                        << RiskAnalyzer::toString(r.hLevel) << ',' << (row.homographyGated ? 1 : 0) << ','
                        << homographyWarningPolicy.dangerCandidateFrames() << ',' << homographyWarningPolicy.cautionCandidateFrames() << ','
                        << RiskAnalyzer::toString(homographyWarningPolicy.bannerLevel());
            }
            diagCsv << '\n';
        }

        // turn 로그는 측정 종료 뒤에 기록함. 차량이 없어도 배경 추정 결과 한 행을 남김
        if (turnCsv.is_open()) {
            const auto writeTurnRow = [&](int trackId, const ObjectGeometry& g) {
                turnCsv << processedFrames << ',' << trackId << ',' << (backgroundMotion.valid ? 1 : 0) << ','
                        << backgroundMotion.dxPixels << ',' << backgroundMotion.leftCount << ',' << backgroundMotion.rightCount << ','
                        << backgroundMotion.leftDxPixels << ',' << backgroundMotion.rightDxPixels << ','
                        << g.turnWindowDx << ',' << g.rawOutwardDrift << ',' << g.correctedOutwardDrift << ','
                        << (g.turnCorrectionUsed ? 1 : 0) << ',' << (g.passingByRaw ? 1 : 0) << ','
                        << (g.passingBy ? 1 : 0) << ',' << (g.held ? 1 : 0) << ','
                        << (trackId >= 0 && trackId == activeLeadId ? 1 : 0) << ',' << backgroundMotionMs << ',' << backgroundMotion.state << '\n';
            };
            bool wroteVehicle = false;
            for (const TrackedObject& object : trackedObjects) {
                const auto it = geometryById.find(object.trackId);
                if (isVehicleClass(object.classId) && it != geometryById.end()) {
                    writeTurnRow(object.trackId, it->second);
                    wroteVehicle = true;
                }
            }
            if (!wroteVehicle) writeTurnRow(-1, ObjectGeometry{});
        }

        // --measured-frames: warmup + 측정 프레임 수를 채우면 정지 (반복 측정용)
        if (options.measuredFrames > 0 && processedFrames >= options.warmupFrames + options.measuredFrames) break;

        readStart = std::chrono::steady_clock::now();
    }

    runLogger.setTemperatureEnd(
        jetson_env::readSocTemperatureC()
    );

    runLogger.finish();

    const auto totalEnd = std::chrono::steady_clock::now();
    const double elapsedSeconds = std::chrono::duration<double>(totalEnd - totalStart).count();
    const double processingFps = elapsedSeconds > 0.0 ? static_cast<double>(processedFrames) / elapsedSeconds : 0.0;
    const double averageInferenceMilliseconds = processedFrames > 0 ? totalInferenceMilliseconds / static_cast<double>(processedFrames) : 0.0;
    const double averageFullYoloMilliseconds = processedFrames > 0 ? totalFullYoloMilliseconds / static_cast<double>(processedFrames) : 0.0;
    const double averageFarYoloMilliseconds = processedFrames > 0 ? totalFarYoloMilliseconds / static_cast<double>(processedFrames) : 0.0;
    const double averagePostprocessMilliseconds = processedFrames > 0 ? totalPostprocessMilliseconds / static_cast<double>(processedFrames) : 0.0;
    const double inferenceFps = averageInferenceMilliseconds > 0.0 ? 1000.0 / averageInferenceMilliseconds : 0.0;

    writer.release();
    csvFile.close();
    bannerCsv.close();

    std::cout << '\n';
    std::cout << "[SUCCESS] Step 7 장면 전환/검출 오류 보완 영상 생성 완료\n";
    std::cout << "처리 프레임 수: " << processedFrames << '\n';
    std::cout << "전체 YOLO 평균: " << std::fixed << std::setprecision(2) << averageFullYoloMilliseconds << " ms\n";
    std::cout << "원거리 YOLO 평균: " << std::fixed << std::setprecision(2) << averageFarYoloMilliseconds << " ms\n";
    std::cout << "후처리 평균: " << std::fixed << std::setprecision(3) << averagePostprocessMilliseconds << " ms\n";
    std::cout << "평균 추론 시간: " << std::fixed << std::setprecision(2) << averageInferenceMilliseconds << " ms\n";
    std::cout << "추론 기준 FPS: " << std::fixed << std::setprecision(2) << inferenceFps << " FPS\n";
    std::cout << "전체 처리 속도: " << std::fixed << std::setprecision(2) << processingFps << " FPS\n";
    if (useCamera) {
        const double averageFrameAgeMs = processedFrames > 0 ? totalFrameAgeMs / static_cast<double>(processedFrames) : 0.0;
        std::cout << "Frame Age 평균 / 최대 (준비 구간 포함): " << std::fixed << std::setprecision(1) << averageFrameAgeMs << " / " << maxFrameAgeMs << " ms\n";
        std::cout << "Frame Drop 카메라 쪽 / 프로그램 쪽: " << totalSourceDrops << " / " << totalAppDrops << '\n';
    }
    if (options.writeVideo) std::cout << "결과 파일: " << outputPath << '\n';
    else                    std::cout << "결과 영상: 생략 (--no-video)\n";
    std::cout << "실행 로그: " << runLogger.runDirectory() << '\n';

    return 0;
}
