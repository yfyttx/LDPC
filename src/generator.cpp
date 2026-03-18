#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// 引入必要的头文件 (如果您的项目结构不同，请自行调整路径)
#include "ldpc_codes/nonbinary_codes.h"

#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "./"
#endif

using namespace std;

// === 配置参数 (对应论文中的结构) ===
// 这里的 L 是提升因子 (Lifting Factor)，决定了准循环子矩阵的大小
// 码长 N = L * block_cols
// 校验方程数 M = L * block_rows
const int L = 42;         // 提升因子 (论文中通常取素数或大整数)
const int block_rows = 3; // 基础矩阵行数 (决定码率)
const int block_cols = 6; // 基础矩阵列数
const int GF_Order = 64;  // 伽罗华域阶数 q = 2^p

// === 辅助函数：保存稀疏矩阵 ===
void save_sparse_matrix(const std::string &filename, int rows, int cols, int q,
                        const std::vector<std::vector<int>> &matrix) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return;
    }

    // 1. 写入头部: 行数 列数 域阶数
    file << rows << " " << cols << " " << q << "\n";

    long long nonzero_count = 0;

    // 2. 写入非零元素 (行 列 值)
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (matrix[i][j] != 0) {
                file << i << " " << j << " " << matrix[i][j] << "\n";
                nonzero_count++;
            }
        }
    }
    file.close();
    std::cout << "Generated QC-NB-LDPC Code: " << rows << "x" << cols << " over GF(" << q << ")"
              << std::endl;
    std::cout << "Structure: Quasi-Cyclic with L=" << L << std::endl;
    std::cout << "Total Edges: " << nonzero_count << std::endl;
}

int main() {
    int M = block_rows * L;
    int N = block_cols * L;

    // 初始化全零矩阵
    // 注意：对于 1e6 级别的大矩阵，不要用 vector<vector>，请参考之前的流式输出建议
    // 这里演示用 N ~ 250 左右的小矩阵，所以直接申请内存
    std::vector<std::vector<int>> H(M, std::vector<int>(N, 0));

    // 随机数生成器 (用于非二进制系数)
    std::mt19937 rng(12345);
    // 系数必须在 1 到 q-1 之间 (不能为0)
    std::uniform_int_distribution<int> dist_val(1, GF_Order - 1);

    // === 构造 QC-LDPC 矩阵 ===
    // 方法：Array Code 风格构造
    // 基础矩阵 B 的第 (i, j) 个块是一个向右循环移位 s(i,j) 的单位阵
    // 移位公式：s(i, j) = i * j (mod L)  <-- 经典的无短环构造之一

    for (int i = 0; i < block_rows; ++i) {
        for (int j = 0; j < block_cols; ++j) {

            // 1. 计算移位量 (Shift Amount)
            int shift = (i * j) % L;

            // 2. 填充 L x L 的子块
            for (int k = 0; k < L; ++k) {
                // 计算在整个大矩阵中的行索引和列索引
                int row_idx = i * L + k;

                // 循环移位逻辑:
                // 第 k 行的 '1' 位于列 (k + shift) % L
                int col_idx_in_block = (k + shift) % L;
                int col_idx = j * L + col_idx_in_block;

                // 3. 赋值非二进制系数
                // 论文方法：先确定二进制 1 的位置，然后赋予 GF(q) 系数
                // 系数选取：随机选取通常能获得良好的一般性能
                H[row_idx][col_idx] = dist_val(rng);
            }
        }
    }

    // === 保存文件 ===
    std::string output_path = std::string(PROJECT_ROOT_DIR) + "/code.txt";
    save_sparse_matrix(output_path, M, N, GF_Order, H);

    return 0;
}
