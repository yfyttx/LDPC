#include "GFq.h" // 确保引用了你的库
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// 简单的随机正则非二元矩阵构造器
void generate_matrix(int M, int N, int J, int K, int q, std::string filename) {
    std::cout << "Generating (" << J << "," << K << ") NB-LDPC Matrix over GF(" << q << ")..."
              << std::endl;

    // 简单的构造逻辑：这里我们为了演示，生成一个伪随机的规则矩阵
    // 实际科研中，你应该替换为你论文复现的 QC-LDPC 构造逻辑
    std::vector<std::vector<int>> H(M, std::vector<int>(N, 0));

    std::mt19937 gen(42);
    std::uniform_int_distribution<> dis_element(1, q - 1); // 非零元素
    std::uniform_int_distribution<> dis_col(0, N - 1);

    // --- 这是一个极其简化的构造示例，仅用于确保仿真器有输入 ---
    // 真正的构造应该保证无4环等特性
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {  // 每行 K 个非零元
            int col = (i * K + k) % N; // 简单的规则排列
            H[i][col] = dis_element(gen);
        }
    }
    // -------------------------------------------------------

    // 保存文件
    std::ofstream out(filename);
    if (!out.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }

    // 写入头部信息 (格式需匹配你的库的读取器 Matrix::Load)
    // 通常格式是: M N (有时还有非零元个数)
    // 假设你的库使用的是直接的矩阵文本格式
    out << M << " " << N << std::endl;

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            out << H[i][j] << " ";
        }
        out << "\n";
    }
    out.close();
    std::cout << "Matrix saved to: " << filename << std::endl;
}

int main() {
    // 1. 设置参数 (需与 simulation 中的 p, q 一致)
    int p = 4;
    int q = 16; // GF(16)
    int N = 42; // 码长
    int M = 21; // 校验方程数 (码率 0.5)
    int J = 2;  // 列重
    int K = 4;  // 行重

    // 2. 路径设置
    std::string root_dir = PROJECT_ROOT_DIR;
    fs::path output_dir = fs::path(root_dir) / "build";

    // 确保目录存在
    if (!fs::exists(output_dir))
        fs::create_directories(output_dir);

    fs::path file_path = output_dir / "H_gamma.txt";

    // 3. 生成
    generate_matrix(M, N, J, K, q, file_path.string());

    return 0;
}
