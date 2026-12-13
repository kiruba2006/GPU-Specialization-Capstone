#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cctype>

using namespace std;
namespace fs = std::filesystem;

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error: " << cudaGetErrorString(err) << endl; \
        exit(1); \
    } \
} while (0)

struct Image {
    int width, height;
    vector<unsigned char> rgb;
};

string readToken(ifstream& file) {
    string token;
    char ch;

    while (file.get(ch)) {
        if (isspace(static_cast<unsigned char>(ch))) continue;
        if (ch == '#') {
            file.ignore(10000, '\n');
            continue;
        }
        token += ch;
        break;
    }

    while (file.get(ch)) {
        if (isspace(static_cast<unsigned char>(ch))) break;
        token += ch;
    }

    return token;
}

Image loadPPM(const string& filename) {
    ifstream file(filename, ios::binary);

    if (!file) {
        throw runtime_error("Cannot open " + filename);
    }

    if (readToken(file) != "P6") {
        throw runtime_error("Input must be binary PPM (P6)");
    }

    Image img;
    img.width = stoi(readToken(file));
    img.height = stoi(readToken(file));

    if (readToken(file) != "255") {
        throw runtime_error("Only 8-bit PPM images are supported");
    }

    img.rgb.resize(static_cast<size_t>(img.width) * img.height * 3);
    file.read(reinterpret_cast<char*>(img.rgb.data()),
              static_cast<streamsize>(img.rgb.size()));

    if (!file) {
        throw runtime_error("Incomplete PPM image: " + filename);
    }

    return img;
}

void savePPM(const string& filename,
             const vector<unsigned char>& gray,
             int width, int height) {
    ofstream file(filename, ios::binary);

    file << "P6\n" << width << " " << height << "\n255\n";

    for (unsigned char value : gray) {
        file.put(static_cast<char>(value));
        file.put(static_cast<char>(value));
        file.put(static_cast<char>(value));
    }
}

__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* gray,
    int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int pixel = y * width + x;
        int index = pixel * 3;

        gray[pixel] = static_cast<unsigned char>(
            0.299f * input[index] +
            0.587f * input[index + 1] +
            0.114f * input[index + 2]
        );
    }
}

__global__ void sobelKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int pixel = y * width + x;

    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        output[pixel] = 0;
        return;
    }

    int gx =
        -input[(y-1)*width + (x-1)] +
         input[(y-1)*width + (x+1)] -
        2*input[y*width + (x-1)] +
        2*input[y*width + (x+1)] -
        input[(y+1)*width + (x-1)] +
         input[(y+1)*width + (x+1)];

    int gy =
        -input[(y-1)*width + (x-1)] -
        2*input[(y-1)*width + x] -
        input[(y-1)*width + (x+1)] +
         input[(y+1)*width + (x-1)] +
        2*input[(y+1)*width + x] +
         input[(y+1)*width + (x+1)];

    float magnitude = sqrtf(float(gx * gx + gy * gy));
    output[pixel] = static_cast<unsigned char>(
        fminf(255.0f, magnitude)
    );
}

void cpuGrayscale(
    const vector<unsigned char>& rgb,
    vector<unsigned char>& gray,
    int width, int height) {

    for (int i = 0; i < width * height; i++) {
        gray[i] = static_cast<unsigned char>(
            0.299f * rgb[i*3] +
            0.587f * rgb[i*3+1] +
            0.114f * rgb[i*3+2]
        );
    }
}

void cpuSobel(
    const vector<unsigned char>& input,
    vector<unsigned char>& output,
    int width, int height) {

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int p = y * width + x;

            if (x == 0 || y == 0 ||
                x == width-1 || y == height-1) {
                output[p] = 0;
                continue;
            }

            int gx =
                -input[(y-1)*width+x-1] +
                 input[(y-1)*width+x+1] -
                2*input[y*width+x-1] +
                2*input[y*width+x+1] -
                input[(y+1)*width+x-1] +
                 input[(y+1)*width+x+1];

            int gy =
                -input[(y-1)*width+x-1] -
                2*input[(y-1)*width+x] -
                input[(y-1)*width+x+1] +
                 input[(y+1)*width+x-1] +
                2*input[(y+1)*width+x] +
                 input[(y+1)*width+x+1];

            output[p] = static_cast<unsigned char>(
                min(255.0f, sqrtf(float(gx*gx + gy*gy)))
            );
        }
    }
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        cerr << "Usage: ./image_processor INPUT_DIR OUTPUT_DIR\n";
        return 1;
    }

    fs::path inputDir = argv[1];
    fs::path outputDir = argv[2];

    fs::create_directories(outputDir / "grayscale");
    fs::create_directories(outputDir / "edges");

    ofstream csv(outputDir / "performance.csv");
    csv << "image,width,height,cpu_ms,gpu_ms,speedup\n";

    int count = 0;

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.path().extension() != ".ppm") continue;

        Image img = loadPPM(entry.path().string());

        int width = img.width;
        int height = img.height;
        size_t pixels = static_cast<size_t>(width) * height;
        size_t rgbBytes = pixels * 3;

        vector<unsigned char> cpuGray(pixels), cpuEdges(pixels);
        vector<unsigned char> gpuGray(pixels), gpuEdges(pixels);

        auto cpuStart = chrono::high_resolution_clock::now();

        cpuGrayscale(img.rgb, cpuGray, width, height);
        cpuSobel(cpuGray, cpuEdges, width, height);

        auto cpuEnd = chrono::high_resolution_clock::now();

        double cpuMs = chrono::duration<double, milli>(
            cpuEnd - cpuStart
        ).count();

        unsigned char *dInput, *dGray, *dEdges;

        CUDA_CHECK(cudaMalloc(&dInput, rgbBytes));
        CUDA_CHECK(cudaMalloc(&dGray, pixels));
        CUDA_CHECK(cudaMalloc(&dEdges, pixels));

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);

        CUDA_CHECK(cudaEventRecord(start));

        CUDA_CHECK(cudaMemcpy(
            dInput, img.rgb.data(), rgbBytes, cudaMemcpyHostToDevice
        ));

        grayscaleKernel<<<grid, block>>>(
            dInput, dGray, width, height
        );
        CUDA_CHECK(cudaGetLastError());

        sobelKernel<<<grid, block>>>(
            dGray, dEdges, width, height
        );
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(
            gpuGray.data(), dGray, pixels, cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            gpuEdges.data(), dEdges, pixels, cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float gpuMs = 0;
        CUDA_CHECK(cudaEventElapsedTime(&gpuMs, start, stop));

        int grayMismatch = 0;
        int edgeMismatch = 0;

        for (size_t i = 0; i < pixels; i++) {
            if (cpuGray[i] != gpuGray[i])
                grayMismatch++;

            if (cpuEdges[i] != gpuEdges[i])
                edgeMismatch++;
        }

        cout << "Correctness Check: "
             << "Grayscale mismatches = " << grayMismatch
             << " | Edge mismatches = " << edgeMismatch << "\\n";

        savePPM(
            (outputDir / "grayscale" /
             (entry.path().stem().string() + "_gray.ppm")).string(),
            gpuGray, width, height
        );

        savePPM(
            (outputDir / "edges" /
             (entry.path().stem().string() + "_edges.ppm")).string(),
            gpuEdges, width, height
        );

        double speedup = gpuMs > 0 ? cpuMs / gpuMs : 0;

        csv << entry.path().filename().string() << ","
            << width << "," << height << ","
            << fixed << setprecision(4)
            << cpuMs << "," << gpuMs << "," << speedup << "\n";

        cout << "Processed: " << entry.path().filename()
             << " | CPU: " << cpuMs << " ms"
             << " | GPU: " << gpuMs << " ms"
             << " | Speedup: " << speedup << "x\n";

        CUDA_CHECK(cudaFree(dInput));
        CUDA_CHECK(cudaFree(dGray));
        CUDA_CHECK(cudaFree(dEdges));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        count++;
    }

    csv.close();

    cout << "\nTotal images processed: " << count << endl;
    cout << "Results saved in: " << outputDir << endl;

    return count == 0 ? 1 : 0;
}
