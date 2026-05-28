#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <omp.h>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace chrono;

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

// Generate Gaussian kernel (1D)
vector<float> generateGaussianKernel(int radius, float sigma = 2.0f) {
    int size = 2 * radius + 1;
    vector<float> kernel(size);
    float sum = 0;
    for (int i = -radius; i <= radius; i++) {
        kernel[i + radius] = exp(-(i * i) / (2 * sigma * sigma));
        sum += kernel[i + radius];
    }
    for (float& k : kernel) k /= sum;
    return kernel;
}

// Calculate PSNR between original and filtered images
double calculatePSNR(const vector<vector<int>>& original, 
                     const vector<vector<int>>& filtered,
                     int height, int width) {
    double mse = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double diff = (double)original[y][x] - (double)filtered[y][x];
            mse += diff * diff;
        }
    }
    mse /= (height * width);
    if (mse == 0) return 100;
    return 20 * log10(255.0 / sqrt(mse));
}

// NEW: Calculate PSNR using OpenCV (alternative)
double calculatePSNR_OpenCV(const cv::Mat& original, const cv::Mat& filtered) {
    cv::Mat diff;
    cv::absdiff(original, filtered, diff);
    diff.convertTo(diff, CV_64F);
    diff = diff.mul(diff);
    
    cv::Scalar mse_scalar = cv::mean(diff);
    double mse = mse_scalar[0];
    
    if (mse == 0) return 100;
    return 20 * log10(255.0 / sqrt(mse));
}

// Add mixed noise (15% impulse, 85% additive, total noiseLevel%)
void addMixedNoise(vector<vector<int>>& image, int height, int width, int noiseLevelPercent) {
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<> dis(0, 100);
    uniform_int_distribution<> pixelDis(0, 255);
    normal_distribution<> additiveDis(0, 255 * 0.15); // 15% of dynamic range
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double r = dis(gen);
            if (r < noiseLevelPercent) { // Apply noise
                // 15% impulse, 85% additive
                if (dis(gen) < 15) { // Impulse noise
                    image[y][x] = (dis(gen) < 50) ? 0 : 255;
                } else { // Additive noise
                    int noise = (int)additiveDis(gen);
                    image[y][x] = clamp(image[y][x] + noise, 0, 255);
                }
            }
        }
    }
}

// NEW: Add mixed noise to OpenCV Mat
cv::Mat addMixedNoise_OpenCV(const cv::Mat& original, int noiseLevelPercent) {
    cv::Mat noisy = original.clone();
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<> dis(0, 100);
    normal_distribution<> additiveDis(0, 255 * 0.15);
    
    for (int y = 0; y < original.rows; y++) {
        for (int x = 0; x < original.cols; x++) {
            double r = dis(gen);
            if (r < noiseLevelPercent) {
                if (dis(gen) < 15) { // 15% impulse
                    noisy.at<uchar>(y, x) = (dis(gen) < 50) ? 0 : 255;
                } else { // 85% additive
                    int noise = (int)additiveDis(gen);
                    int value = original.at<uchar>(y, x) + noise;
                    noisy.at<uchar>(y, x) = (uchar)max(0, min(255, value));
                }
            }
        }
    }
    return noisy;
}


cv::Mat vectorToMat(const vector<vector<int>>& image, int height, int width) {
    cv::Mat mat(height, width, CV_8U);
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            mat.at<uchar>(y, x) = (uchar)image[y][x];
        }
    }
    return mat;
}

// NEW: Convert cv::Mat to vector<vector<int>>
vector<vector<int>> matToVector(const cv::Mat& mat) {
    vector<vector<int>> result(mat.rows, vector<int>(mat.cols));
    for (int y = 0; y < mat.rows; y++) {
        for (int x = 0; x < mat.cols; x++) {
            result[y][x] = mat.at<uchar>(y, x);
        }
    }
    return result;
}

// NEW: Load image using OpenCV
vector<vector<int>> loadImage(const string& filename, int& height, int& width) {
    cv::Mat img = cv::imread(filename, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        cerr << "Error: Could not load image " << filename << endl;
        return {};
    }
    height = img.rows;
    width = img.cols;
    return matToVector(img);
}

// NEW: Save image using OpenCV
void saveImage(const string& filename, const vector<vector<int>>& image, int height, int width) {
    cv::Mat mat = vectorToMat(image, height, width);
    cv::imwrite(filename, mat);
}

// ============================================================================
// MEAN FILTER - Classic vs Optimized
// ============================================================================

// Classic Mean Filter (no optimization, no threading)
void meanFilterClassic(const vector<vector<int>>& input, vector<vector<int>>& output,
                       int height, int width, int radius) {
    int kernelSize = (2 * radius + 1) * (2 * radius + 1);
    for (int y = radius; y < height - radius; y++) {
        for (int x = radius; x < width - radius; x++) {
            int sum = 0;
            for (int dy = -radius; dy <= radius; dy++) {
                for (int dx = -radius; dx <= radius; dx++) {
                    sum += input[y + dy][x + dx];
                }
            }
            output[y][x] = sum / kernelSize;
        }
    }
}

// Optimized Mean Filter (sliding window + OpenMP parallelization)
void meanFilterOptimized(const vector<vector<int>>& input, vector<vector<int>>& output,
                         int height, int width, int radius, int threads) {
    int kernelHeight = 2 * radius + 1;
    int kernelWidth = 2 * radius + 1;
    int kernelSize = kernelHeight * kernelWidth;
    
    omp_set_num_threads(threads);
    #pragma omp parallel for
    for (int y = radius; y < height - radius; y++) {
    
        int currentSum = 0;
        for (int dy = -radius; dy <= radius; dy++) {
            for (int dx = -radius; dx <= radius; dx++) {
                currentSum += input[y + dy][radius + dx];
            }
        }
        output[y][radius] = currentSum / kernelSize;
        
        // Slide window horizontally
        for (int x = radius + 1; x < width - radius; x++) {
            for (int dy = -radius; dy <= radius; dy++) {
                currentSum -= input[y + dy][x - radius - 1];
                currentSum += input[y + dy][x + radius];
            }
            output[y][x] = currentSum / kernelSize;
        }
    }
}

// ============================================================================
// GAUSSIAN FILTER - Classic vs Optimized (Separable 1D x 2)
// ============================================================================

// Classic 2D Gaussian Filter
void gaussianFilterClassic(const vector<vector<int>>& input, vector<vector<int>>& output,
                           int height, int width, int radius, float sigma) {
    vector<float> kernel1D = generateGaussianKernel(radius, sigma);
    vector<vector<float>> kernel2D(2*radius+1, vector<float>(2*radius+1));
    
    // Generate 2D kernel
    for (int i = -radius; i <= radius; i++) {
        for (int j = -radius; j <= radius; j++) {
            kernel2D[i+radius][j+radius] = kernel1D[i+radius] * kernel1D[j+radius];
        }
    }
    
    for (int y = radius; y < height - radius; y++) {
        for (int x = radius; x < width - radius; x++) {
            float sum = 0;
            for (int dy = -radius; dy <= radius; dy++) {
                for (int dx = -radius; dx <= radius; dx++) {
                    sum += input[y + dy][x + dx] * kernel2D[dy+radius][dx+radius];
                }
            }
            output[y][x] = (int)sum;
        }
    }
}

// Optimized Gaussian Filter (Separable 1D x 2 passes + OpenMP)
void gaussianFilterOptimized(const vector<vector<int>>& input, vector<vector<int>>& output,
                             int height, int width, int radius, float sigma, int threads) {
    vector<float> kernel = generateGaussianKernel(radius, sigma);
    vector<vector<float>> temp(height, vector<float>(width, 0));
    
    omp_set_num_threads(threads);
    
    // Horizontal pass
    #pragma omp parallel for
    for (int y = radius; y < height - radius; y++) {
        for (int x = radius; x < width - radius; x++) {
            float sum = 0;
            for (int i = -radius; i <= radius; i++) {
                sum += input[y][x + i] * kernel[i + radius];
            }
            temp[y][x] = sum;
        }
    }
    
    // Vertical pass
    #pragma omp parallel for
    for (int y = radius; y < height - radius; y++) {
        for (int x = radius; x < width - radius; x++) {
            float sum = 0;
            for (int i = -radius; i <= radius; i++) {
                sum += temp[y + i][x] * kernel[i + radius];
            }
            output[y][x] = (int)sum;
        }
    }
}

// ============================================================================
// MEDIAN FILTER - Classic vs Optimized (Histogram-based)
// ============================================================================

// Classic Median Filter (sorting-based)
void medianFilterClassic(const vector<vector<int>>& input, vector<vector<int>>& output,
                         int height, int width, int radius) {
    int kernelSize = (2 * radius + 1) * (2 * radius + 1);
    for (int y = radius; y < height - radius; y++) {
        for (int x = radius; x < width - radius; x++) {
            vector<int> window;
            window.reserve(kernelSize);
            for (int dy = -radius; dy <= radius; dy++) {
                for (int dx = -radius; dx <= radius; dx++) {
                    window.push_back(input[y + dy][x + dx]);
                }
            }
            sort(window.begin(), window.end());
            output[y][x] = window[kernelSize / 2];
        }
    }
}

// Optimized Median Filter (Histogram-based + OpenMP)
void medianFilterOptimized(const vector<vector<int>>& input, vector<vector<int>>& output,
                           int height, int width, int radius, int threads) {
    int kernelHeight = 2 * radius + 1;
    int kernelSize = kernelHeight * kernelHeight;
    int halfKernel = kernelSize / 2;
    
    omp_set_num_threads(threads);
    #pragma omp parallel for
    for (int y = radius; y < height - radius; y++) {
        // Initialize histogram for first column
        vector<int> hist(256, 0);
        
        // Build initial histogram for first pixel in row
        for (int dy = -radius; dy <= radius; dy++) {
            for (int dx = -radius; dx <= radius; dx++) {
                hist[input[y + dy][radius + dx]]++;
            }
        }
        
        // Find median
        int median = 0;
        int count = 0;
        for (int i = 0; i < 256; i++) {
            count += hist[i];
            if (count > halfKernel) {
                median = i;
                break;
            }
        }
        output[y][radius] = median;
        
        // Slide horizontally
        for (int x = radius + 1; x < width - radius; x++) {
            // Remove left column, add right column
            for (int dy = -radius; dy <= radius; dy++) {
                hist[input[y + dy][x - radius - 1]]--;
                hist[input[y + dy][x + radius]]++;
            }
            
            // Update median efficiently
            if (median < 256 && hist[median] > 0) {
                // Same median might still be valid
                int total = 0;
                for (int i = 0; i <= median; i++) total += hist[i];
                if (total > halfKernel) {
                    output[y][x] = median;
                    continue;
                }
            }
            
            // Re-find median
            int cumCount = 0;
            for (int i = 0; i < 256; i++) {
                cumCount += hist[i];
                if (cumCount > halfKernel) {
                    median = i;
                    break;
                }
            }
            output[y][x] = median;
        }
    }
}

// ============================================================================
// PERFORMANCE TESTING FUNCTIONS
// ============================================================================

struct TestResult {
    double timeMs;
    double psnr;
    double speedup;
};

TestResult testFilter(void (*filter)(const vector<vector<int>>&, vector<vector<int>>&,
                                     int, int, int, float, int),
                      const vector<vector<int>>& input, vector<vector<int>>& output,
                      vector<vector<int>>& original, int height, int width,
                      int radius, float sigma, int threads, bool isGaussian = false) {
    
    auto start = high_resolution_clock::now();
    
    if (isGaussian) {
        filter(input, output, height, width, radius, sigma, threads);
    } else {
        // Overload handling - simplified here
        auto f = (void(*)(const vector<vector<int>>&, vector<vector<int>>&, int, int, int, int))filter;
        f(input, output, height, width, radius, threads);
    }
    
    auto end = high_resolution_clock::now();
    double timeMs = duration<double, milli>(end - start).count();
    
    double psnr = calculatePSNR(original, output, height, width);
    
    return {timeMs, psnr, 0};
}

// ============================================================================
// NEW: MAIN FUNCTION WITH OPENCV IMAGE IMPORT
// ============================================================================

int main(int argc, char* argv[]) {
    cout << "============================================================================\n";
   
    cout << "Medical Image Enhancement using Spatial Optimized Filters and OpenMP\n";
    cout << "WITH OPENCV IMAGE IMPORT\n";
    cout << "============================================================================\n\n";
    
    // NEW: Load real image using OpenCV
    string inputFilename;
    if (argc > 1) {
        inputFilename = argv[1];
    } else {
        inputFilename = "medical_image.png";
        cout << "Usage: ./main <image_filename>\n";
        cout << "Example: ./main chest_xray.png\n";
        cout << "\nNo image provided. Using synthetic test images...\n\n";
    }
    
    int height, width;
    vector<vector<int>> realImage;
    
    // Try to load real image, if fails use synthetic
    if (argc > 1) {
        realImage = loadImage(inputFilename, height, width);
        if (!realImage.empty()) {
            cout << "✓ Successfully loaded image: " << inputFilename << endl;
            cout << "✓ Image size: " << width << " x " << height << " pixels\n";
            cout << "✓ Total pixels: " << (width * height / 1000000.0) << " MP\n\n";
            
            // Save original image
            saveImage("original_image.png", realImage, height, width);
            cout << "✓ Saved: original_image.png\n";
            
            // Add noise and save
            vector<vector<int>> noisyReal = realImage;
            addMixedNoise(noisyReal, height, width, 15);
            saveImage("noisy_image_real.png", noisyReal, height, width);
            cout << "✓ Saved: noisy_image_real.png\n";
            
            // Apply filters to real image
            vector<vector<int>> meanResult(height, vector<int>(width, 0));
            vector<vector<int>> gaussResult(height, vector<int>(width, 0));
            vector<vector<int>> medianResult(height, vector<int>(width, 0));
            
            cout << "\nApplying filters to REAL image (5x5 kernel, 4 threads)...\n";
            
            auto start = high_resolution_clock::now();
            meanFilterOptimized(noisyReal, meanResult, height, width, 2, 4);
            auto end = high_resolution_clock::now();
            double meanTime = duration<double, milli>(end - start).count();
            
            start = high_resolution_clock::now();
            gaussianFilterOptimized(noisyReal, gaussResult, height, width, 2, 2.0f, 4);
            end = high_resolution_clock::now();
            double gaussTime = duration<double, milli>(end - start).count();
            
            start = high_resolution_clock::now();
            medianFilterOptimized(noisyReal, medianResult, height, width, 2, 4);
            end = high_resolution_clock::now();
            double medianTime = duration<double, milli>(end - start).count();
            
            // Save results
            saveImage("mean_filtered_real.png", meanResult, height, width);
            saveImage("gaussian_filtered_real.png", gaussResult, height, width);
            saveImage("median_filtered_real.png", medianResult, height, width);
            
            // Calculate PSNR
            double meanPsnr = calculatePSNR(realImage, meanResult, height, width);
            double gaussPsnr = calculatePSNR(realImage, gaussResult, height, width);
            double medianPsnr = calculatePSNR(realImage, medianResult, height, width);
            
            cout << "\n=== RESULTS FOR REAL IMAGE ===\n";
            cout << "Mean Filter:    " << meanTime << " ms, PSNR = " << meanPsnr << " dB\n";
            cout << "Gaussian Filter: " << gaussTime << " ms, PSNR = " << gaussPsnr << " dB\n";
            cout << "Median Filter:  " << medianTime << " ms, PSNR = " << medianPsnr << " dB\n";
            cout << "\n✓ Saved filtered images\n\n";
        }
    }
    
    // ========================================================================
    // ORIGINAL EXPERIMENTS (Keep all original code below)
    // ========================================================================
    
    // Image sizes from Table II (in megapixels)
    vector<pair<int,int>> imageSizes = {
        {512, 512},    // 0.26 MP
        {640, 480},    // 0.31 MP
        {768, 768},    // 0.59 MP
        {1024, 768},   // 0.79 MP
        {1280, 720},   // 0.92 MP
        {1440, 1080},  // 1.56 MP
        {1920, 1080},  // 2.07 MP
        {1056, 2148},  // 2.17 MP
        {1396, 2168}   // 2.89 MP
    };
    
    // Kernel sizes 
    vector<int> kernelSizes = {3, 5, 7, 9, 11};
    vector<int> radii = {1, 2, 3, 4, 5};
    
    // Noise levels from Table IV
    vector<int> noiseLevels = {5, 10, 15, 20, 25};
    
    // Thread counts from Table III
    vector<int> threadCounts = {2, 3, 4};
    
    // ========================================================================
    // EXPERIMENT 1: Processing Time vs Image Size (Table II)
    // ========================================================================
    cout << "\n=== EXPERIMENT 1: Processing Time for Different Image Sizes ===\n";
    cout << "Kernel Size: 5x5, Threads: 4\n\n";
    cout << "Image Size\t\tMean Classic\tMean Opt\tGauss Classic\tGauss Opt\tMedian Classic\tMedian Opt\n";
    cout << "----------------------------------------------------------------------------------------\n";
    
    for (auto& size : imageSizes) {
        int height = size.first;
        int width = size.second;
        cout << height << "x" << width << "\t\t";
        
        // Create test images
        vector<vector<int>> original(height, vector<int>(width, 128));
        vector<vector<int>> noisy = original;
        vector<vector<int>> result(height, vector<int>(width, 0));
        
        // Add noise for realistic test (15% noise level)
        addMixedNoise(noisy, height, width, 15);
        
        // Test each filter (simplified timing)
        auto start = high_resolution_clock::now();
        meanFilterOptimized(noisy, result, height, width, 2, 4);
        auto end = high_resolution_clock::now();
        double meanOpt = duration<double, milli>(end - start).count();
        
        start = high_resolution_clock::now();
        meanFilterClassic(noisy, result, height, width, 2);
        end = high_resolution_clock::now();
        double meanClassic = duration<double, milli>(end - start).count();
        
        cout << (int)meanClassic << "\t\t" << (int)meanOpt << "\t\t";
        
        // Gaussian
        start = high_resolution_clock::now();
        gaussianFilterOptimized(noisy, result, height, width, 2, 2.0f, 4);
        end = high_resolution_clock::now();
        double gaussOpt = duration<double, milli>(end - start).count();
        
        start = high_resolution_clock::now();
        gaussianFilterClassic(noisy, result, height, width, 2, 2.0f);
        end = high_resolution_clock::now();
        double gaussClassic = duration<double, milli>(end - start).count();
        
        cout << (int)gaussClassic << "\t\t" << (int)gaussOpt << "\t\t";
        
        // Median
        start = high_resolution_clock::now();
        medianFilterOptimized(noisy, result, height, width, 2, 4);
        end = high_resolution_clock::now();
        double medianOpt = duration<double, milli>(end - start).count();
        
        start = high_resolution_clock::now();
        medianFilterClassic(noisy, result, height, width, 2);
        end = high_resolution_clock::now();
        double medianClassic = duration<double, milli>(end - start).count();
        
        cout << (int)medianClassic << "\t\t" << (int)medianOpt << "\n";
    }
    
    // ========================================================================
    // EXPERIMENT 2: Acceleration Stability for Different Kernel Sizes (Table III)
    // ========================================================================
    cout << "\n\n=== EXPERIMENT 2: Acceleration Stability (Speedup) ===\n";
    cout << "Image Size: 1056x2148 \n\n";
    
    int testHeight = 1056;
    int testWidth = 2148;
    vector<vector<int>> original(testHeight, vector<int>(testWidth, 128));
    vector<vector<int>> noisy = original;
    vector<vector<int>> result(testHeight, vector<int>(testWidth, 0));
    addMixedNoise(noisy, testHeight, testWidth, 15);
    
    cout << "Filter\t\tThreads\tKernel 3x3\t5x5\t7x7\t9x9\t11x11\n";
    cout << "------------------------------------------------------------\n";
    
    // Mean Filter Speedup
    for (int t : threadCounts) {
        cout << "Mean Opt\t" << t << "\t";
        for (int i = 0; i < kernelSizes.size(); i++) {
            int radius = radii[i];
            auto start1 = high_resolution_clock::now();
            meanFilterClassic(noisy, result, testHeight, testWidth, radius);
            auto end1 = high_resolution_clock::now();
            double timeClassic = duration<double, milli>(end1 - start1).count();
            
            auto start2 = high_resolution_clock::now();
            meanFilterOptimized(noisy, result, testHeight, testWidth, radius, t);
            auto end2 = high_resolution_clock::now();
            double timeOpt = duration<double, milli>(end2 - start2).count();
            
            double speedup = timeClassic / timeOpt;
            cout << speedup << "\t";
        }
        cout << "\n";
    }
    
    // Gaussian Filter Speedup
    for (int t : threadCounts) {
        cout << "Gauss Opt\t" << t << "\t";
        for (int i = 0; i < kernelSizes.size(); i++) {
            int radius = radii[i];
            auto start1 = high_resolution_clock::now();
            gaussianFilterClassic(noisy, result, testHeight, testWidth, radius, 2.0f);
            auto end1 = high_resolution_clock::now();
            double timeClassic = duration<double, milli>(end1 - start1).count();
            
            auto start2 = high_resolution_clock::now();
            gaussianFilterOptimized(noisy, result, testHeight, testWidth, radius, 2.0f, t);
            auto end2 = high_resolution_clock::now();
            double timeOpt = duration<double, milli>(end2 - start2).count();
            
            double speedup = timeClassic / timeOpt;
            cout << speedup << "\t";
        }
        cout << "\n";
    }
    
    // Median Filter Speedup
    for (int t : threadCounts) {
        cout << "Median Opt\t" << t << "\t";
        for (int i = 0; i < kernelSizes.size(); i++) {
            int radius = radii[i];
            auto start1 = high_resolution_clock::now();
            medianFilterClassic(noisy, result, testHeight, testWidth, radius);
            auto end1 = high_resolution_clock::now();
            double timeClassic = duration<double, milli>(end1 - start1).count();
            
            auto start2 = high_resolution_clock::now();
            medianFilterOptimized(noisy, result, testHeight, testWidth, radius, t);
            auto end2 = high_resolution_clock::now();
            double timeOpt = duration<double, milli>(end2 - start2).count();
            
            double speedup = timeClassic / timeOpt;
            cout << speedup << "\t";
        }
        cout << "\n";
    }
    
    // ========================================================================
    // EXPERIMENT 3: PSNR Values for Different Noise Levels (Table IV)
    // ========================================================================
    cout << "\n\n=== EXPERIMENT 3: PSNR Values for Noise Suppression ===\n";
    cout << "Image Size: 1056x2148\n\n";
    
    int psnrHeight = 1056;
    int psnrWidth = 2148;
    vector<vector<int>> cleanImage(psnrHeight, vector<int>(psnrWidth, 0));
    
    // Create a gradient test image (more realistic)
    for (int y = 0; y < psnrHeight; y++) {
        for (int x = 0; x < psnrWidth; x++) {
            cleanImage[y][x] = (int)(128 + 64 * sin(x * 0.01) + 64 * cos(y * 0.01));
        }
    }
    
    cout << "\nNoise Level 5%:\n";
    cout << "Filter\t\t3x3\t\t5x5\t\t7x7\t\t9x9\t\t11x11\n";
    cout << "--------------------------------------------------------\n";
    
    for (int noiseLevel : {5, 10, 15, 20, 25}) {
        cout << "\nNoise Level " << noiseLevel << "%:\n";
        
        // Create noisy image
        vector<vector<int>> noisyImg = cleanImage;
        addMixedNoise(noisyImg, psnrHeight, psnrWidth, noiseLevel);
        
        // Calculate PSNR of noisy image
        double noisyPsnr = calculatePSNR(cleanImage, noisyImg, psnrHeight, psnrWidth);
        cout << "Noisy Image PSNR: " << noisyPsnr << "\n";
        
        cout << "Mean\t\t";
        for (int radius : radii) {
            vector<vector<int>> filtered(psnrHeight, vector<int>(psnrWidth, 0));
            meanFilterOptimized(noisyImg, filtered, psnrHeight, psnrWidth, radius, 1);
            double psnr = calculatePSNR(cleanImage, filtered, psnrHeight, psnrWidth);
            cout << psnr << "\t";
        }
        cout << "\n";
        
        cout << "Gaussian\t";
        for (int radius : radii) {
            vector<vector<int>> filtered(psnrHeight, vector<int>(psnrWidth, 0));
            gaussianFilterOptimized(noisyImg, filtered, psnrHeight, psnrWidth, radius, 2.0f, 1);
            double psnr = calculatePSNR(cleanImage, filtered, psnrHeight, psnrWidth);
            cout << psnr << "\t";
        }
        cout << "\n";
        
        cout << "Median\t\t";
        for (int radius : radii) {
            vector<vector<int>> filtered(psnrHeight, vector<int>(psnrWidth, 0));
            medianFilterOptimized(noisyImg, filtered, psnrHeight, psnrWidth, radius, 1);
            double psnr = calculatePSNR(cleanImage, filtered, psnrHeight, psnrWidth);
            cout << psnr << "\t";
        }
        cout << "\n";
    }
    
    // ========================================================================
    // EXPERIMENT 4: Thread Scaling 
    // ========================================================================
    cout << "\n\n=== EXPERIMENT 4: Processing Time vs Thread Count ===\n";
    cout << "Image Size: 1056x2148, Kernel Size: 9x9\n\n";
    cout << "Threads\tMean Filter (ms)\tGaussian (ms)\tMedian (ms)\n";
    cout << "--------------------------------------------------------\n";
    
    for (int t : {1, 2, 3, 4}) {
        cout << t << "\t\t";
        
        auto start = high_resolution_clock::now();
        meanFilterOptimized(noisy, result, testHeight, testWidth, 4, t);
        auto end = high_resolution_clock::now();
        cout << duration<double, milli>(end - start).count() << "\t\t";
        
        start = high_resolution_clock::now();
        gaussianFilterOptimized(noisy, result, testHeight, testWidth, 4, 2.0f, t);
        end = high_resolution_clock::now();
        cout << duration<double, milli>(end - start).count() << "\t\t";
        
        start = high_resolution_clock::now();
        medianFilterOptimized(noisy, result, testHeight, testWidth, 4, t);
        end = high_resolution_clock::now();
        cout << duration<double, milli>(end - start).count() << "\n";
    }
    
    cout << "\n============================================================================\n";
    cout << "All experiments completed.\n";
    cout << "============================================================================\n";
    
    return 0;
}
