#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "AWGN_Channel.h"
#include "BSC_Channel.h"
#include "LDPC.h"
#include "Utils_2.h"

// === 稀疏矩阵加载器 ===
bool LoadSparseMatrix(const std::string &filename, LDPC_Code &code) {
    std::cout << "[Step 1] Opening file: " << filename << "..." << std::endl;
    std::ifstream f(filename);
    if (!f.is_open()) {
        std::cerr << "Error: Cannot open file! Please run ./ldpc_gen first." << std::endl;
        return false;
    }

    int M_rows = 0, N_cols = 0, q_order = 0;
    if (!(f >> M_rows >> N_cols >> q_order)) {
        std::cerr << "Error: Invalid file header." << std::endl;
        return false;
    }

    std::cout << "[Step 2] Header read: " << M_rows << "x" << N_cols << " GF(" << q_order << ")"
              << std::endl;

    code.BlockLength = N_cols;
    GFq::Initialize(q_order);

    std::cout << "[Step 3] Reading edges..." << std::endl;

    std::map<int, int> row_degs;
    std::map<int, int> col_degs;
    int r, c, val;
    long long edge_count = 0;

    while (f >> r >> c >> val) {
        // 每读一行打印一次，看看是不是在动
        std::cout << "  -> Read edge: " << r << " " << c << " " << val << std::endl;

        row_degs[r]++;
        col_degs[c]++;
        edge_count++;
    }
    // ... (文件读取循环结束，f.close() 之后) ...
    f.close();
    std::cout << "[Step 4] Edges read: " << edge_count << ". Calculating distributions..."
              << std::endl;

    // 计算度分布
    std::map<int, long long> lambda_counts, rho_counts;
    for (auto const &[col, deg] : col_degs)
        lambda_counts[deg]++;
    for (auto const &[row, deg] : row_degs)
        rho_counts[deg]++;

    // --- 修复开始：增加数组越界检查 ---
    std::cout << "  -> Unique Lambda degrees: " << lambda_counts.size() << std::endl;
    std::cout << "  -> Unique Rho degrees: " << rho_counts.size() << std::endl;

    int idx = 0;
    for (auto const &[deg, count] : lambda_counts) {
        if (idx >= MAX_LAMBDAS) {
            std::cerr << "Warning: Too many unique variable node degrees! Truncating at "
                      << MAX_LAMBDAS << std::endl;
            break;
        }
        code.lambda_degs[idx] = deg;
        code.lambda_wts[idx] = (double)(count * deg) / edge_count;
        idx++;
    }
    code.lambda_degs[idx] = -1; // 确保以 -1 结尾

    idx = 0;
    for (auto const &[deg, count] : rho_counts) {
        if (idx >= MAX_RHOS) {
            std::cerr << "Warning: Too many unique check node degrees! Truncating at " << MAX_RHOS
                      << std::endl;
            break;
        }
        code.rho_degs[idx] = deg;
        code.rho_wts[idx] = (double)(count * deg) / edge_count;
        idx++;
    }
    code.rho_degs[idx] = -1; // 确保以 -1 结尾
    // --- 修复结束 ---

    return true;
}

int main(int argc, char *argv[]) {
    std::string code_file = "code.txt"; // 默认读取当前目录
    std::string channel_type = "AWGN";

    if (argc > 1)
        channel_type = argv[1];

    std::cout << "=== DEBUG SIMULATION START ===" << std::endl;

    LDPC_Code my_code;

    // 1. 加载
    if (!LoadSparseMatrix(code_file, my_code))
        return -1;

    // 2. 构建图
    std::cout << "[Step 5] Resetting Graph (Allocating Memory)..." << std::endl;
    my_code.ResetGraph();
    std::cout << "[Step 6] Graph Ready." << std::endl;

    // 随机数
    std::mt19937 rng(12345);
    std::normal_distribution<double> dist_norm(0.0, 1.0);

    // 仿真参数
    double param = 2.0; // 固定测试一个 SNR 看看动不动
    double sigma = 1.0 / std::sqrt(2.0 * 0.5 * std::pow(10.0, param / 10.0));
    channel *current_channel = new AWGN_Channel(sigma);
    my_code.SetChannel(*current_channel);

    std::cout << "[Step 7] Entering Loop (Target: 10 frames)..." << std::endl;

    int frames = 0;
    int max_frames = 10; // 先只跑10帧测试

    while (frames < max_frames) {
        std::cout << "  -> Frame " << frames + 1 << ": Encoding..." << std::flush;

        ::vector codeword;
        my_code.GetZeroCodeword(codeword);

        std::cout << " Channel..." << std::flush;
        ::vector channel_out;
        channel_out.Allocate(my_code.BlockLength);
        for (int i = 0; i < my_code.BlockLength; ++i) {
            double y = 1.0 + sigma * dist_norm(rng);
            channel_out[i] = (2.0 * y) / (sigma * sigma);
        }
        my_code.Init_Messages(channel_out);

        std::cout << " Decoding..." << std::flush;
        my_code.Belief_Propagation_Decoder(10); // 迭代10次试试

        std::cout << " Done." << std::endl; // 这一行打印出来才算一帧跑完

        frames++;
    }

    std::cout << "=== SUCCESS! Program Finished Normally ===" << std::endl;
    return 0;
}
