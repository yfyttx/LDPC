#include "ldpc_codes/nonbinary_codes.h" // 确保引用您的头文件
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "./"
#endif

// 使用简单的坐标格式输出 (适用于超大矩阵)
void save_sparse_matrix(const std::string &filename, int rows, int cols, int q,
                        const std::vector<std::vector<int>> &matrix) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return;
    }

    // 写入头部信息: 行数 列数 域阶数
    file << rows << " " << cols << " " << q << "\n";

    long long nonzero_count = 0;

    // 仅写入非零元素
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (matrix[i][j] != 0) {
                // 格式: 行索引 列索引 元素值
                file << i << " " << j << " " << matrix[i][j] << "\n";
                nonzero_count++;
            }
        }
    }

    file.close();
    std::cout << "Generated Sparse Matrix: " << rows << "x" << cols << " over GF(" << q
              << "). Non-zeros: " << nonzero_count << std::endl;
}

int main() {
    // === 配置参数 (在这里修改您的矩阵大小) ===
    int N = 42;        // 码长 (列数) -> 尝试改大，例如 1000
    int K = 21;        // 信息位 (N-M)
    int GF_Order = 64; // 伽罗华域阶数 q
    // ======================================

    int M = N - K; // 校验方程数 (行数)

    // 这里调用您原本的构造逻辑
    // 假设您现在的代码里是用 binary_codes 或 nonbinary_codes 类生成的
    // 为了演示，我这里创建一个随机的稀疏非二进制矩阵

    std::vector<std::vector<int>> H(M, std::vector<int>(N, 0));
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist_val(1, GF_Order - 1); // 非零元素 1 ~ q-1
    std::uniform_real_distribution<double> dist_prob(0.0, 1.0);

    // 生成随机稀疏矩阵 (密度 10%)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            if (dist_prob(rng) < 0.1) { // 10% 稀疏度
                H[i][j] = dist_val(rng);
            }
        }
    }

    // 保存为稀疏格式
    std::string root_dir = PROJECT_ROOT_DIR;
    save_sparse_matrix(root_dir + "/code.txt", M, N, GF_Order, H);

    return 0;
}
