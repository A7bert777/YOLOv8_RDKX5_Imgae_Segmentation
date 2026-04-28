/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * *
 *
 * Copyright (c) 2024-2026, WuChao && MaChao D-Robotics. (Original Author)
 * Copyright (c) 2026, A7bert777. (Modifications & RDK X5 Adaptation)
 *
 * This file incorporates work covered by the following copyright and
 * permission notice:
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * -----------------------------------------------------------------------
 *
 * Modified by: A7bert777
 * Contact:
 * - Email: 2506245294@qq.com
 * - QQ: 2506245294
 *
 * Description:
 * Adapted and optimized for Horizon RDK X5 deployment. 
 * Key modifications include:
 * 1. Added robust handling for BPU quantized tensors with/without 
 * dequantization nodes.
 * 2. Implemented absolute memory offset calculation to correctly handle 
 * hardware memory padding/alignment.
 * 3. Integrated `<dirent.h>` for efficient batch image processing.
 * 4. Added instance segmentation mask generation (YOLOv8-Seg/YOLO11-Seg).
 *
 * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */





// 注意: 此程序在RDK板端运行
// Attention: This program runs on RDK board.

// ============================================================================
// Configuration Parameters
// ============================================================================

// D-Robotics *.bin 模型路径 (硬编码为相对路径或绝对路径)
#define MODEL_PATH "../model/yolov8nseg_carpet.bin"

// 测试图片输入文件夹路径
#define INPUT_FOLDER_PATH "../inputimage"

// 结果保存文件夹路径
#define OUTPUT_FOLDER_PATH "../outputimage"

// ----------------------------------------------------------------------------
// 核心参数：选择 .bin 模型的类型
// 1 = 模型去除了反量化节点 (使用修改后的绝对偏移+动态类型转换逻辑)
// 0 = 模型未去除反量化节点 (使用原始相对偏移+Float逻辑)
// ----------------------------------------------------------------------------
#define REMOVE_DEQUANT_NODE 0

// 前处理方式: 0=Resize, 1=LetterBox
#define RESIZE_TYPE 0
#define LETTERBOX_TYPE 1
#define PREPROCESS_TYPE LETTERBOX_TYPE

// 模型参数 / Model Parameters
#define CLASSES_NUM 1        // 类别数量 / Number of classes
#define NMS_THRESHOLD 0.45   // NMS阈值 / NMS threshold
#define SCORE_THRESHOLD 0.1  // 分数阈值 / Score threshold
#define REG 16               // DFL 回归参数 / DFL regression parameter

// 分割参数 / Segmentation Parameters
#define MCES 32              // 掩码系数数量 / Mask Coefficients
#define MASK_THRESHOLD 0.2   // 掩码阈值 / Mask threshold

// ============================================================================
// Includes
// ============================================================================

#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <dirent.h>
#include <sys/types.h>
#include <unistd.h>
#include <cstring>

// OpenCV
#include <opencv2/opencv.hpp>
#include <opencv2/dnn/dnn.hpp>

// RDK BPU libDNN API
#include "dnn/hb_dnn.h"
#include "dnn/hb_dnn_ext.h"
#include "dnn/plugin/hb_dnn_layer.h"
#include "dnn/plugin/hb_dnn_plugin.h"
#include "dnn/hb_sys.h"

// ============================================================================
// Macros
// ============================================================================

#define CHECK_SUCCESS(value, errmsg)                                         \
    do {                                                                     \
        auto ret_code = value;                                               \
        if (ret_code != 0) {                                                 \
            std::cerr << "\033[1;31m[ERROR]\033[0m " << __FILE__ << ":"     \
                      << __LINE__ << " " << errmsg                           \
                      << ", error code: " << ret_code << std::endl;          \
            return ret_code;                                                 \
        }                                                                    \
    } while (0)

#define LOG_INFO(msg) \
    std::cout << "\033[1;32m[INFO]\033[0m " << msg << std::endl

#define LOG_WARN(msg) \
    std::cout << "\033[1;33m[WARN]\033[0m " << msg << std::endl

#define LOG_ERROR(msg) \
    std::cerr << "\033[1;31m[ERROR]\033[0m " << msg << std::endl

#define LOG_TIME(msg, duration) \
    std::cout << "\033[1;31m" << msg << " = " << std::fixed            \
              << std::setprecision(2) << (duration) << " ms\033[0m"    \
              << std::endl

// ============================================================================
// COCO Names and Colors
// ============================================================================

const std::vector<std::string> COCO_NAMES = {
    "carpet"
};

const std::vector<cv::Scalar> RDK_COLORS = {
    cv::Scalar(0, 0, 255), cv::Scalar(151, 157, 255), cv::Scalar(31, 112, 255), cv::Scalar(29, 178, 255),
    cv::Scalar(49, 210, 207), cv::Scalar(10, 249, 72), cv::Scalar(23, 204, 146), cv::Scalar(134, 219, 61),
    cv::Scalar(52, 147, 26), cv::Scalar(187, 212, 0), cv::Scalar(168, 153, 44), cv::Scalar(255, 194, 0),
    cv::Scalar(147, 69, 52), cv::Scalar(255, 115, 100), cv::Scalar(236, 24, 0), cv::Scalar(255, 56, 132),
    cv::Scalar(133, 0, 82), cv::Scalar(255, 56, 203), cv::Scalar(200, 149, 255), cv::Scalar(199, 55, 255)
};

// ============================================================================
// Detection Result Structure
// ============================================================================

struct Detection {
    cv::Rect2d bbox;           // Bounding box
    float score;               // Confidence score
    int class_id;              // Class ID
    std::vector<float> mask_coeffs;  // Mask coefficients (32)
};

// ============================================================================
// Utility Functions
// ============================================================================

std::string extractFileNameWithoutExtension(const std::string& path) {  
    auto pos = path.find_last_of("/\\");  
    std::string filename = (pos == std::string::npos) ? path : path.substr(pos + 1);  
      
    // 查找并去除文件后缀  
    pos = filename.find_last_of(".");  
    if (pos != std::string::npos) {  
        filename = filename.substr(0, pos);  
    }  
      
    return filename;  
}

/**
 * @brief Convert BGR image to NV12 format
 */
cv::Mat bgr2nv12(const cv::Mat& bgr_img) {
    int height = bgr_img.rows;
    int width = bgr_img.cols;

    // BGR to YUV420P
    cv::Mat yuv_mat;
    cv::cvtColor(bgr_img, yuv_mat, cv::COLOR_BGR2YUV_I420);
    uint8_t* yuv = yuv_mat.ptr<uint8_t>();

    // Allocate NV12 image
    cv::Mat nv12_img(height * 3 / 2, width, CV_8UC1);
    uint8_t* nv12 = nv12_img.ptr<uint8_t>();

    // Copy Y plane
    int y_size = height * width;
    memcpy(nv12, yuv, y_size);

    // Convert UV planar to UV packed (NV12)
    int uv_height = height / 2;
    int uv_width = width / 2;
    uint8_t* nv12_uv = nv12 + y_size;
    uint8_t* u_data = yuv + y_size;
    uint8_t* v_data = u_data + uv_height * uv_width;

    for (int i = 0; i < uv_width * uv_height; i++) {
        *nv12_uv++ = *u_data++;
        *nv12_uv++ = *v_data++;
    }

    return nv12_img;
}

/**
 * @brief Preprocess image with letterbox or resize
 */
cv::Mat preprocess_image(const cv::Mat& img, int input_h, int input_w,
                         float& x_scale, float& y_scale,
                         int& x_shift, int& y_shift) {
    cv::Mat result;

    if (PREPROCESS_TYPE == LETTERBOX_TYPE) {
        // Letterbox preprocessing
        x_scale = std::min(1.0f * input_h / img.rows, 1.0f * input_w / img.cols);
        y_scale = x_scale;

        if (x_scale <= 0 || y_scale <= 0) {
            throw std::runtime_error("Invalid scale factor");
        }

        int new_w = static_cast<int>(img.cols * x_scale);
        int new_h = static_cast<int>(img.rows * y_scale);

        x_shift = (input_w - new_w) / 2;
        y_shift = (input_h - new_h) / 2;
        int x_other = input_w - new_w - x_shift;
        int y_other = input_h - new_h - y_shift;

        cv::resize(img, result, cv::Size(new_w, new_h));
        cv::copyMakeBorder(result, result, y_shift, y_other, x_shift, x_other,
                          cv::BORDER_CONSTANT, cv::Scalar(127, 127, 127));

    } else if (PREPROCESS_TYPE == RESIZE_TYPE) {
        // Resize preprocessing
        cv::resize(img, result, cv::Size(input_w, input_h));

        x_scale = 1.0f * input_w / img.cols;
        y_scale = 1.0f * input_h / img.rows;
        x_shift = 0;
        y_shift = 0;
    }

    return result;
}

/**
 * @brief Softmax function for DFL
 */
void softmax(float* input, float* output, int length) {
    float max_val = input[0];
    for (int i = 1; i < length; i++) {
        if (input[i] > max_val) {
            max_val = input[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < length; i++) {
        output[i] = std::exp(input[i] - max_val);
        sum += output[i];
    }

    for (int i = 0; i < length; i++) {
        output[i] /= sum;
    }
}

/**
 * @brief Draw detection results on image (with label position adjustment)
 */
void draw_detection(cv::Mat& img, const Detection& det) {
    int x1 = static_cast<int>(det.bbox.x);
    int y1 = static_cast<int>(det.bbox.y);
    int x2 = static_cast<int>(det.bbox.x + det.bbox.width);
    int y2 = static_cast<int>(det.bbox.y + det.bbox.height);

    cv::Scalar color = RDK_COLORS[det.class_id % RDK_COLORS.size()];
    cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

    std::string label = COCO_NAMES[det.class_id] + ": " +
                       std::to_string(det.score).substr(0, 4);

    int baseline;
    cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);

    int label_y;
    // If label would go above image boundary, draw it below the bbox instead
    if (y1 - label_size.height < 0) {
        label_y = y2 + label_size.height;
        cv::rectangle(img, cv::Point(x1, y2),
                     cv::Point(x1 + label_size.width, y2 + label_size.height + baseline),
                     color, cv::FILLED);
        cv::putText(img, label, cv::Point(x1, y2 + label_size.height),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    } else {
        label_y = y1;
        cv::rectangle(img, cv::Point(x1, label_y - label_size.height),
                     cv::Point(x1 + label_size.width, label_y + baseline),
                     color, cv::FILLED);
        cv::putText(img, label, cv::Point(x1, label_y),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
}

// ============================================================================
// Main Function
// ============================================================================

int main(int argc, char** argv) {
    LOG_INFO("=== Ultralytics YOLO Segment Batch Demo (RDK X5) ===");
    LOG_INFO("OpenCV Version: " << CV_VERSION);

    std::string model_path = MODEL_PATH;
    std::string input_folder = INPUT_FOLDER_PATH;
    std::string output_folder = OUTPUT_FOLDER_PATH;

    // 允许通过命令行传参覆盖默认路径
    if (argc >= 2) model_path = argv[1];
    if (argc >= 3) input_folder = argv[2];
    if (argc >= 4) output_folder = argv[3];

    // ========================================================================
    // 1. Load BPU model
    // ========================================================================
    LOG_INFO("Loading model: " << model_path);
    hbPackedDNNHandle_t packed_dnn_handle;
    const char* model_file_name = model_path.c_str();
    CHECK_SUCCESS(
        hbDNNInitializeFromFiles(&packed_dnn_handle, &model_file_name, 1),
        "Failed to initialize model from file");

    const char** model_name_list;
    int model_count = 0;
    CHECK_SUCCESS(hbDNNGetModelNameList(&model_name_list, &model_count, packed_dnn_handle), "Failed to get model name list");

    const char* model_name = model_name_list[0];
    hbDNNHandle_t dnn_handle;
    CHECK_SUCCESS(hbDNNGetModelHandle(&dnn_handle, packed_dnn_handle, model_name), "Failed to get model handle");

    // ========================================================================
    // 2. Check model input
    // ========================================================================
    int32_t input_count = 0;
    CHECK_SUCCESS(hbDNNGetInputCount(&input_count, dnn_handle), "Failed to get input count");

    hbDNNTensorProperties input_properties;
    CHECK_SUCCESS(hbDNNGetInputTensorProperties(&input_properties, dnn_handle, 0), "Failed to get input tensor properties");

    int32_t input_h = input_properties.validShape.dimensionSize[2];
    int32_t input_w = input_properties.validShape.dimensionSize[3];
    LOG_INFO("Input shape: (1, 3, " << input_h << ", " << input_w << ")");

    // ========================================================================
    // 3. Check model outputs
    // ========================================================================
    int32_t output_count = 0;
    CHECK_SUCCESS(hbDNNGetOutputCount(&output_count, dnn_handle), "Failed to get output count");

    LOG_INFO("Model has " << output_count << " outputs");

    // Print output shapes
    for (int i = 0; i < output_count; i++) {
        hbDNNTensorProperties output_properties;
        CHECK_SUCCESS(hbDNNGetOutputTensorProperties(&output_properties, dnn_handle, i), "Failed to get output tensor properties");

        std::cout << "output[" << i << "] shape: ("
                 << output_properties.validShape.dimensionSize[0] << ", "
                 << output_properties.validShape.dimensionSize[1] << ", "
                 << output_properties.validShape.dimensionSize[2] << ", "
                 << output_properties.validShape.dimensionSize[3] << "), ";

        if (output_properties.quantiType == SHIFT)
            std::cout << "SHIFT";
        else if (output_properties.quantiType == SCALE)
            std::cout << "SCALE";
        else if (output_properties.quantiType == NONE)
            std::cout << "NONE";
        std::cout << std::endl;
    }

    // ========================================================================
    // 4. Allocate System Memory
    // ========================================================================
    hbDNNTensor input;
    input.properties = input_properties;
    int input_memSize = input_h * input_w * 3 / 2;
    hbSysAllocCachedMem(&input.sysMem[0], input_memSize);

    hbDNNTensor* output = new hbDNNTensor[output_count];
    for (int i = 0; i < output_count; i++) {
        hbDNNGetOutputTensorProperties(&output[i].properties, dnn_handle, i);
        int out_size = output[i].properties.alignedByteSize;
        hbSysAllocCachedMem(&output[i].sysMem[0], out_size);
    }

    // ========================================================================
    // 5. Batch Process Images in Folder
    // ========================================================================
    DIR *dir = opendir(input_folder.c_str());  
    if (dir == nullptr) {  
        LOG_ERROR("Failed to open input directory: " << input_folder);  
        return -1;  
    }  
  
    struct dirent *entry;  
    int image_idx = 0;
    
    while ((entry = readdir(dir)) != nullptr) {  
        std::string fileName = entry->d_name;  
        std::string fullPath = input_folder + "/" + fileName;  
        
        // 检查文件扩展名
        if ((fileName.size() >= 4 && strcmp(fileName.c_str() + fileName.size() - 4, ".jpg") == 0) ||  
            (fileName.size() >= 5 && strcmp(fileName.c_str() + fileName.size() - 5, ".jpeg") == 0) ||  
            (fileName.size() >= 4 && strcmp(fileName.c_str() + fileName.size() - 4, ".png") == 0)) {  
            
            image_idx++;
            std::string outputFileName = output_folder + "/" + extractFileNameWithoutExtension(fullPath) + "_out.jpg";  
            
            LOG_INFO("---------------------------------------------------------");
            LOG_INFO("[" << image_idx << "] Processing: " << fileName);

            cv::Mat img = cv::imread(fullPath);
            if (img.empty()) {
                LOG_ERROR("Failed to load image: " << fullPath);
                continue;
            }

            // Preprocess image
            float x_scale, y_scale;
            int x_shift, y_shift;
            cv::Mat preprocessed = preprocess_image(img, input_h, input_w, x_scale, y_scale, x_shift, y_shift);

            // Convert to NV12
            cv::Mat nv12_img = bgr2nv12(preprocessed);

            // Copy memory to BPU mapped memory and flush cache
            memcpy(input.sysMem[0].virAddr, nv12_img.ptr<uint8_t>(), input_memSize);
            hbSysFlushMem(&input.sysMem[0], HB_SYS_MEM_CACHE_CLEAN);

            // Run inference
            hbDNNTaskHandle_t task_handle = nullptr;
            hbDNNInferCtrlParam infer_ctrl_param;
            HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&infer_ctrl_param);

            auto start_time = std::chrono::high_resolution_clock::now();
            hbDNNInfer(&task_handle, &output, &input, dnn_handle, &infer_ctrl_param);
            hbDNNWaitTaskDone(task_handle, 0);
            
            auto infer_duration = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::high_resolution_clock::now() - start_time).count() / 1000.0;
            LOG_TIME("  Inference time", infer_duration);

            hbDNNReleaseTask(task_handle);

            // ========================================================================
            // 6. Post-process (Original Segment Logic)
            // ========================================================================
            float CONF_THRES_RAW = -std::log(1.0f / SCORE_THRESHOLD - 1.0f);

            std::vector<Detection> detections;

            // Process proto mask first (output[9])
            int proto_h = input_h / 4;
            int proto_w = input_w / 4;

            hbSysFlushMem(&output[9].sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE);
            float* proto_data = reinterpret_cast<float*>(output[9].sysMem[0].virAddr);

            // Create proto matrix (proto_h*proto_w × MCES)
            cv::Mat proto_mat(proto_h * proto_w, MCES, CV_32F, proto_data);

            // Process 3 scales
            const int strides[3] = {8, 16, 32};
            const int grid_sizes[3] = {input_h / 8, input_h / 16, input_h / 32};

            for (int scale = 0; scale < 3; scale++) {
                int cls_idx = scale * 3 + 0;  // cls output index
                int box_idx = scale * 3 + 1;  // bbox output index
                int mce_idx = scale * 3 + 2;  // mask coefficients index

                int grid_h = grid_sizes[scale];
                int grid_w = grid_sizes[scale];
                float stride = strides[scale];

                // Flush memory
                hbSysFlushMem(&output[cls_idx].sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE);
                hbSysFlushMem(&output[box_idx].sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE);
                hbSysFlushMem(&output[mce_idx].sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE);

#if REMOVE_DEQUANT_NODE == 1
                // ========================================================================
                // 模式 1: 模型去除了反量化节点 (使用修改后的绝对偏移+动态类型转换逻辑)
                // ========================================================================
                float cls_scale = 1.0f;
                if (output[cls_idx].properties.quantiType == SCALE) {
                    cls_scale = output[cls_idx].properties.scale.scaleData[0];
                }
                float bbox_scale = 1.0f;
                if (output[box_idx].properties.quantiType == SCALE) {
                    bbox_scale = output[box_idx].properties.scale.scaleData[0];
                }
                float mce_scale = 1.0f;
                if (output[mce_idx].properties.quantiType == SCALE) {
                    mce_scale = output[mce_idx].properties.scale.scaleData[0];
                }

                int cls_aligned_w = output[cls_idx].properties.alignedShape.dimensionSize[2];
                int cls_aligned_c = output[cls_idx].properties.alignedShape.dimensionSize[3];
                int cls_type = output[cls_idx].properties.tensorType;
                void* cls_base = output[cls_idx].sysMem[0].virAddr; 
                
                int bbox_aligned_w = output[box_idx].properties.alignedShape.dimensionSize[2];
                int bbox_aligned_c = output[box_idx].properties.alignedShape.dimensionSize[3];
                int bbox_type = output[box_idx].properties.tensorType;
                void* bbox_base = output[box_idx].sysMem[0].virAddr;

                int mce_aligned_w = output[mce_idx].properties.alignedShape.dimensionSize[2];
                int mce_aligned_c = output[mce_idx].properties.alignedShape.dimensionSize[3];
                int mce_type = output[mce_idx].properties.tensorType;
                void* mce_base = output[mce_idx].sysMem[0].virAddr;

                for (int h = 0; h < grid_h; h++) {
                    for (int w = 0; w < grid_w; w++) {
                        int cls_offset = h * cls_aligned_w * cls_aligned_c + w * cls_aligned_c;
                        int bbox_offset = h * bbox_aligned_w * bbox_aligned_c + w * bbox_aligned_c;
                        int mce_offset = h * mce_aligned_w * mce_aligned_c + w * mce_aligned_c;

                        // Find max class score
                        int cls_id = 0;
                        float max_cls_score = -10000.0f;
                        for (int i = 0; i < CLASSES_NUM; i++) {
                            float current_score = 0.0f;
                            if (cls_type == HB_DNN_TENSOR_TYPE_S32) {
                                current_score = ((int32_t*)cls_base)[cls_offset + i] * cls_scale;
                            } else if (cls_type == HB_DNN_TENSOR_TYPE_S8) {
                                current_score = ((int8_t*)cls_base)[cls_offset + i] * cls_scale;
                            } else {
                                current_score = ((float*)cls_base)[cls_offset + i];
                            }
                            if (current_score > max_cls_score) {
                                cls_id = i;
                                max_cls_score = current_score;
                            }
                        }

                        // Check threshold (before sigmoid)
                        if (max_cls_score < CONF_THRES_RAW) {
                            continue;
                        }

                        // Apply sigmoid to get confidence score
                        float score = 1.0f / (1.0f + std::exp(-max_cls_score));

                        // Decode bbox using DFL (Distribution Focal Loss)
                        float ltrb[4] = {0.0f};
                        for (int i = 0; i < 4; i++) {
                            float dfl_values[REG];
                            float dfl_softmax[REG];

                            for (int j = 0; j < REG; j++) {
                                int idx = REG * i + j;
                                float bbox_val = 0.0f;
                                if (bbox_type == HB_DNN_TENSOR_TYPE_S32) {
                                    bbox_val = ((int32_t*)bbox_base)[bbox_offset + idx] * bbox_scale;
                                } else if (bbox_type == HB_DNN_TENSOR_TYPE_S8) {
                                    bbox_val = ((int8_t*)bbox_base)[bbox_offset + idx] * bbox_scale;
                                } else {
                                    bbox_val = ((float*)bbox_base)[bbox_offset + idx];
                                }
                                dfl_values[j] = bbox_val;
                            }

                            softmax(dfl_values, dfl_softmax, REG);

                            for (int j = 0; j < REG; j++) {
                                ltrb[i] += dfl_softmax[j] * j;
                            }
                        }

                        // Convert to bbox coordinates
                        float cx = (w + 0.5f) * stride;
                        float cy = (h + 0.5f) * stride;
                        float x1 = cx - ltrb[0] * stride;
                        float y1 = cy - ltrb[1] * stride;
                        float x2 = cx + ltrb[2] * stride;
                        float y2 = cy + ltrb[3] * stride;

                        // Check validity
                        if (x1 >= 0 && y1 >= 0 && x2 > x1 && y2 > y1 &&
                            x2 <= input_w && y2 <= input_h) {

                            Detection det;
                            det.bbox = cv::Rect2d(x1, y1, x2 - x1, y2 - y1);
                            det.score = score;
                            det.class_id = cls_id;
                            det.mask_coeffs.resize(MCES);

                            // Copy mask coefficients
                            for (int i = 0; i < MCES; i++) {
                                float mce_val = 0.0f;
                                if (mce_type == HB_DNN_TENSOR_TYPE_S32) {
                                    mce_val = ((int32_t*)mce_base)[mce_offset + i] * mce_scale;
                                } else if (mce_type == HB_DNN_TENSOR_TYPE_S8) {
                                    mce_val = ((int8_t*)mce_base)[mce_offset + i] * mce_scale;
                                } else {
                                    mce_val = ((float*)mce_base)[mce_offset + i];
                                }
                                det.mask_coeffs[i] = mce_val;
                            }

                            detections.push_back(det);
                        }
                    }
                }
#else
                // ========================================================================
                // 模式 0: 模型未去除反量化节点 (使用原始相对偏移+Float逻辑)
                // ========================================================================
                // Get data pointers (all are float32 NONE type)
                float* cls_raw = reinterpret_cast<float*>(output[cls_idx].sysMem[0].virAddr);
                float* box_raw = reinterpret_cast<float*>(output[box_idx].sysMem[0].virAddr);
                float* mce_raw = reinterpret_cast<float*>(output[mce_idx].sysMem[0].virAddr);

                // Process each grid cell
                for (int h = 0; h < grid_h; h++) {
                    for (int w = 0; w < grid_w; w++) {
                        int offset = h * grid_w + w;

                        float* cur_cls = cls_raw + offset * CLASSES_NUM;
                        float* cur_box = box_raw + offset * (4 * REG);
                        float* cur_mce = mce_raw + offset * MCES;

                        // Find max class score
                        int cls_id = 0;
                        for (int i = 1; i < CLASSES_NUM; i++) {
                            if (cur_cls[i] > cur_cls[cls_id]) {
                                cls_id = i;
                            }
                        }

                        // Check threshold (before sigmoid)
                        if (cur_cls[cls_id] < CONF_THRES_RAW) {
                            continue;
                        }

                        // Apply sigmoid to get confidence score
                        float score = 1.0f / (1.0f + std::exp(-cur_cls[cls_id]));

                        // Decode bbox using DFL (Distribution Focal Loss)
                        float ltrb[4] = {0.0f};

                        for (int i = 0; i < 4; i++) {
                            float dfl_values[REG];
                            float dfl_softmax[REG];

                            for (int j = 0; j < REG; j++) {
                                dfl_values[j] = cur_box[i * REG + j];
                            }

                            softmax(dfl_values, dfl_softmax, REG);

                            for (int j = 0; j < REG; j++) {
                                ltrb[i] += dfl_softmax[j] * j;
                            }
                        }

                        // Convert to bbox coordinates
                        float cx = (w + 0.5f) * stride;
                        float cy = (h + 0.5f) * stride;
                        float x1 = cx - ltrb[0] * stride;
                        float y1 = cy - ltrb[1] * stride;
                        float x2 = cx + ltrb[2] * stride;
                        float y2 = cy + ltrb[3] * stride;

                        // Check validity
                        if (x1 >= 0 && y1 >= 0 && x2 > x1 && y2 > y1 &&
                            x2 <= input_w && y2 <= input_h) {

                            Detection det;
                            det.bbox = cv::Rect2d(x1, y1, x2 - x1, y2 - y1);
                            det.score = score;
                            det.class_id = cls_id;
                            det.mask_coeffs.resize(MCES);

                            // Copy mask coefficients
                            for (int i = 0; i < MCES; i++) {
                                det.mask_coeffs[i] = cur_mce[i];
                            }

                            detections.push_back(det);
                        }
                    }
                }
#endif
            }

            LOG_INFO("  Detections before NMS: " << detections.size());

            // ========================================================================
            // 7. NMS (Non-Maximum Suppression)
            // ========================================================================
            std::vector<cv::Rect2d> nms_boxes;
            std::vector<float> nms_scores;
            std::vector<int> nms_indices;

            for (const auto& det : detections) {
                nms_boxes.push_back(det.bbox);
                nms_scores.push_back(det.score);
            }

            if (!nms_boxes.empty()) {
                cv::dnn::NMSBoxes(nms_boxes, nms_scores, SCORE_THRESHOLD, NMS_THRESHOLD, nms_indices);
            }

            LOG_INFO("  Detections after NMS: " << nms_indices.size());

            // ========================================================================
            // 8. Generate masks on preprocessed image
            // ========================================================================
            cv::Mat mask_overlay = cv::Mat::zeros(input_h, input_w, CV_8UC3);

            // Process each detection after NMS
            for (int idx : nms_indices) {
                const Detection& det = detections[idx];

                LOG_INFO("  Detection: " << COCO_NAMES[det.class_id]
                         << ", score=" << std::fixed << std::setprecision(3) << det.score);

                // Generate instance mask
                // 1. Matrix multiplication: (proto_h*proto_w × MCES) × (MCES × 1)
                cv::Mat mce_mat(MCES, 1, CV_32F, (void*)det.mask_coeffs.data());
                cv::Mat mask_flat = proto_mat * mce_mat;
                cv::Mat mask_low_res = mask_flat.reshape(1, proto_h);

                // 2. Apply sigmoid
                cv::Mat sigmoid_mask;
                cv::exp(-mask_low_res, sigmoid_mask);
                sigmoid_mask = 1.0 / (1.0 + sigmoid_mask);

                // 3. Resize to input size
                cv::Mat resized_mask;
                cv::resize(sigmoid_mask, resized_mask, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);

                // 4. Binarize mask
                cv::Mat binary_mask;
                cv::threshold(resized_mask, binary_mask, MASK_THRESHOLD, 1.0, cv::THRESH_BINARY);
                binary_mask.convertTo(binary_mask, CV_8U, 255);

                // 5. Crop mask to bbox region
                int x1 = std::max(0.0, det.bbox.x);
                int y1 = std::max(0.0, det.bbox.y);
                int x2 = std::min(static_cast<double>(input_w), det.bbox.x + det.bbox.width);
                int y2 = std::min(static_cast<double>(input_h), det.bbox.y + det.bbox.height);

                int mask_w = x2 - x1;
                int mask_h = y2 - y1;

                if (mask_w <= 0 || mask_h <= 0) continue;

                cv::Rect roi(x1, y1, mask_w, mask_h);
                cv::Mat roi_mask = binary_mask(roi);

                // 6. Create colored mask
                cv::Scalar color = RDK_COLORS[det.class_id % RDK_COLORS.size()];
                cv::Mat color_mask(mask_h, mask_w, CV_8UC3, color);

                // 7. Apply mask
                cv::Mat masked_color;
                cv::bitwise_and(color_mask, color_mask, masked_color, roi_mask);

                // 8. Add to overlay
                cv::Mat overlay_roi = mask_overlay(roi);
                cv::addWeighted(overlay_roi, 1.0, masked_color, 0.6, 0, overlay_roi);
            }

            // Crop mask overlay to remove letterbox padding
            int crop_x1 = x_shift;
            int crop_y1 = y_shift;
            int crop_w = input_w - 2 * x_shift;
            int crop_h = input_h - 2 * y_shift;
            cv::Mat mask_cropped = mask_overlay(cv::Rect(crop_x1, crop_y1, crop_w, crop_h));

            // Resize mask to original image size
            cv::Mat mask_resized;
            cv::resize(mask_cropped, mask_resized, cv::Size(img.cols, img.rows), 0, 0, cv::INTER_LINEAR);

            // Transform detection boxes from preprocessed space to original image space
            // In letterbox: original image is scaled and shifted
            // Reverse: (preprocessed_coord - shift) / scale = original_coord
            float inv_scale = 1.0f / x_scale;
            std::vector<Detection> detections_original;
            for (int idx : nms_indices) {
                const Detection& det = detections[idx];
                Detection det_orig;
                // Transform bbox from preprocessed space (with padding) to original image space
                double orig_x1 = (det.bbox.x - x_shift) * inv_scale;
                double orig_y1 = (det.bbox.y - y_shift) * inv_scale;
                double orig_x2 = (det.bbox.x + det.bbox.width - x_shift) * inv_scale;
                double orig_y2 = (det.bbox.y + det.bbox.height - y_shift) * inv_scale;
                det_orig.bbox = cv::Rect2d(orig_x1, orig_y1, orig_x2 - orig_x1, orig_y2 - orig_y1);
                det_orig.score = det.score;
                det_orig.class_id = det.class_id;
                detections_original.push_back(det_orig);
            }

            // Draw everything on original image
            cv::Mat final_result = img.clone();
            // Overlay mask on original image
            cv::addWeighted(final_result, 1.0, mask_resized, 0.6, 0, final_result);
            // Draw bounding boxes and labels on original image
            for (const auto& det : detections_original) {
                draw_detection(final_result, det);
            }

            // Save result
            cv::imwrite(outputFileName, final_result);
        }
    }
    
    closedir(dir);

    // ========================================================================
    // 9. Cleanup
    // ========================================================================
    hbSysFreeMem(&input.sysMem[0]);
    for (int i = 0; i < output_count; i++) {
        hbSysFreeMem(&output[i].sysMem[0]);
    }
    delete[] output;
    hbDNNRelease(packed_dnn_handle);

    LOG_INFO("=== Batch Demo completed successfully ===");
    return 0;
}
