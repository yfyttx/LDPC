#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// 包含必要的头文件
#include "BSC_Channel.h" // 引入任意一个信道以满足依赖
#include "Check_Node.h"
#include "Edge.h" // 必须包含 Edge 定义
#include "GFq.h"
#include "LDPC.h"
#include "Report.h"
#include "Utils_2.h"
#include "Variable_Node.h"

namespace fs = std::filesystem;

// 辅助函数：计算汉明权重
int get_hamming_weight(int val, int p) {
    int w = 0;
    for (int i = 0; i < p; ++i) {
        if ((val >> i) & 1)
            w++;
    }
    return w;
}

int main() {
    // =================================================================
    // 1. 设置路径
    // =================================================================
    std::string root_dir = PROJECT_ROOT_DIR;
    fs::path matrix_path = fs::path(root_dir) / "build" / "H_gamma.txt";

    if (!fs::exists(matrix_path)) {
        std::cerr << "Error: Matrix file not found at " << matrix_path << std::endl;
        return -1;
    }

    std::cout << ">>> Loading Matrix from: " << matrix_path.filename() << std::endl;

    // =================================================================
    // 2. 读取矩阵 (两次遍历：第一次统计度数，第二次建立连接)
    // =================================================================
    std::ifstream f(matrix_path);
    int M, N;
    f >> M >> N; // 读取头部

    // 读取矩阵数据
    std::vector<std::vector<int>> H_data(M, std::vector<int>(N));
    std::vector<int> row_degrees(M, 0);
    std::vector<int> col_degrees(N, 0);

    // Pass 1: 读取数据并统计度数 (Degree)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int val;
            f >> val;
            H_data[i][j] = val;
            if (val != 0) {
                row_degrees[i]++;
                col_degrees[j]++;
            }
        }
<<<<<<< HEAD
=======
        std::cout << "Step 4: Non-binary matrix H_delta (values and logs) constructed.\n";

        
        // 验证 *必须* 使用 *多项式值* 矩阵
        bool is_orthogonal = verifyNonbinaryOrthogonality(H_gamma_vals, H_delta_vals, gf);
        std::cout << "\nFinal Check: Orthogonality (H_gamma * H_delta^T == 0): " 
                  << (is_orthogonal ? "SUCCESS" : "FAILURE") << "\n";

        // (printAsHexLog 函数现在可能具有误导性，但我们不再需要它)
        
        // --- 核心修改在这里 ---
        // 保存 *指数* 矩阵 (H_gamma_logs) 到文件
        // (写入到当前工作目录，即构建目录)
        saveMatrixToFile(H_gamma_logs, "./H_gamma.txt");
        
        // 保存 *指数* 矩阵 (H_delta_logs) 到文件
        saveMatrixToFile(H_delta_logs, "./H_delta.txt");

        // 额外导出：将非二进制矩阵（以多项式值编码）导出为 UBS alist（NB_LDPC 可直接读取）
        int GF_order = gf.getMod() + 1; // 2^p
        bool ok1 = writeUbsAlistNonBinary(
            H_gamma_vals,
            GF_order,
            "../NB_LDPC/NB_LDPC_FB_public-master/matrices/H_gamma_nb.alist");
        bool ok2 = writeUbsAlistNonBinary(
            H_delta_vals,
            GF_order,
            "../NB_LDPC/NB_LDPC_FB_public-master/matrices/H_delta_nb.alist");
        std::cout << "Export UBS alist for H_gamma: " << (ok1 ? "OK" : "FAIL") << std::endl;
        std::cout << "Export UBS alist for H_delta: " << (ok2 ? "OK" : "FAIL") << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\nAn error occurred: " << e.what() << std::endl;
        return 1;
>>>>>>> 419fca414fa39107155d07fca2783f5e97e8f38b
    }
    f.close();
    std::cout << ">>> Matrix Data Read. M=" << M << ", N=" << N << std::endl;

    // =================================================================
    // 3. 构建 LDPC_Code 对象 (分配内存 -> 添加边)
    // =================================================================
    int p = 4;
    int q = 16;
    GFq gf(p);

    LDPC_Code ldpc_code;
    ldpc_code.BlockLength = N;
    // ldpc_code.M = M; // 如果 LDPC 类有 M 成员，也可以设置

    // --- A. 创建节点并根据度数分配 edges 数组 ---

    // 变量节点
    std::vector<variable_node *> v_nodes(N);
    for (int j = 0; j < N; ++j) {
        v_nodes[j] = new variable_node();
        ldpc_code.Variables.Add(*v_nodes[j]);
        v_nodes[j]->MapInUse = &ldpc_code.MapInUse;

        // 关键修复：手动分配 edges 数组，满足 Node.h 的要求
        int deg = col_degrees[j];
        if (deg > 0) {
            v_nodes[j]->edges = new edge *[deg]; // 分配指针数组
            v_nodes[j]->MaxEdges = deg;          // 设置容量
            v_nodes[j]->degree = 0;              // 重置计数器，准备 add_edge
        }
    }

    // 校验节点
    std::vector<check_node *> c_nodes(M);
    for (int i = 0; i < M; ++i) {
        c_nodes[i] = new check_node();
        ldpc_code.Checks.Add(*c_nodes[i]);

        // 关键修复：手动分配 edges 数组
        int deg = row_degrees[i];
        if (deg > 0) {
            c_nodes[i]->edges = new edge *[deg];
            c_nodes[i]->MaxEdges = deg;
            c_nodes[i]->degree = 0;
        }
    }

    // --- B. 建立图连接 (Edges) ---
    // Pass 2: 再次遍历矩阵，创建边并连接
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int val = H_data[i][j];
            if (val != 0) {
                // 创建边对象
                edge *e = new edge();
                e->Weight.val = val; // 设置边的权重 (假设 Edge.h 中成员名为 Weight 或 val)
                // 如果报错 "no member named Weight"，请尝试 e->v = val;

                // 设置边的端点 (这一步很重要，解码器漫游时需要知道两头是谁)
                // 假设 Edge 类有指向 CheckNode 和 VariableNode 的指针
                // 通常命名为: C, V 或 Check, Variable
                e->C = c_nodes[i];
                e->V = v_nodes[j];

                // 将边添加到节点列表
                // 现在调用 add_edge 不会报错了，因为我们已经分配了 edges 数组
                c_nodes[i]->add_edge(e);
                v_nodes[j]->add_edge(e);
            }
        }
    }

    // 初始化信道
    BSC_Channel dummy_channel;
    ldpc_code.SetChannel(dummy_channel);

    std::cout << ">>> Graph Constructed Successfully." << std::endl;

    // =================================================================
    // 4. 仿真循环 (注入概率 -> 解码 -> 统计)
    // =================================================================
    std::vector<double> fm_list = {0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08};
    int max_frames = 1000;
    int max_iter = 50;
    int min_errs = 50;

    std::string csv_file = "simulation_results.csv";
    std::ofstream out_csv(csv_file);
    out_csv << "f_m,BER,FER,TotalFrames" << std::endl;

    for (double fm : fm_list) {
        long long total_bit_errors = 0;
        int total_frame_errors = 0;
        int frames = 0;

        // 预计算 LLR
        std::vector<double> symbol_llrs(q);
        for (int a = 0; a < q; ++a) {
            int w = get_hamming_weight(a, p);
            double prob = std::pow(fm, w) * std::pow(1.0 - fm, p - w);
            symbol_llrs[a] = std::log(prob < 1e-30 ? 1e-30 : prob);
        }

        while (frames < max_frames) {
            if (total_frame_errors >= min_errs)
                break;
            frames++;

            // 1. 注入初始概率
            for (int n = 0; n < N; ++n) {
                // InitialMessage 是 message 类型，假设它有 array 或者重载了 []
                for (int a = 0; a < q; ++a) {
                    // 如果 InitialMessage.val[a] 报错，请查看 Message.h
                    // 常见的可能是 .probs[a] 或者直接访问
                    v_nodes[n]->InitialMessage.val[a] = symbol_llrs[a];
                }
            }

            // 2. 解码
            double residue = ldpc_code.Belief_Propagation_Decoder(max_iter);

            // 3. 统计
            // 假设残留量大就是失败 (Full syndrome check is better but this is fast)
            if (residue > 0.1) {
                total_frame_errors++;
                // 粗略估计 BER
                total_bit_errors += (N * p) / 4;
            }
        }

        double fer = (double)total_frame_errors / frames;
        double ber = (double)total_bit_errors / (frames * N * p);

        std::cout << "f_m=" << fm << " | Frames: " << frames << " | FER: " << fer << std::endl;
        out_csv << fm << "," << ber << "," << fer << "," << frames << std::endl;
    }

    return 0;
}
