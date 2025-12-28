#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// 包含必要的头文件
#include "BSC_Channel.h"
#include "Check_Node.h"
#include "Edge.h"
#include "GFq.h"
#include "LDPC.h"
#include "Report.h"
#include "Utils_2.h"
#include "Variable_Node.h"

namespace fs = std::filesystem;

// --- 辅助函数：计算 GF(q) 符号的汉明权重 ---
int get_hamming_weight(int val, int p) {
    int w = 0;
    for (int i = 0; i < p; ++i) {
        if ((val >> i) & 1)
            w++;
    }
    return w;
}

int main() {
    // =========================================================
    // 1. 基础配置与文件读取
    // =========================================================
    std::string root_dir = PROJECT_ROOT_DIR;
    fs::path matrix_path =
        fs::path(root_dir) / "NB_LDPC/NB_LDPC_FB_public-master/matrices/KN/N96_K48_GF64.txt";

    if (!fs::exists(matrix_path)) {
        std::cerr << "Error: Matrix file not found at " << matrix_path << std::endl;
        std::cerr << "Please run ./ldpc_gen first!" << std::endl;
        return -1;
    }

    std::cout << ">>> Reading Matrix: " << matrix_path.filename() << std::endl;

    std::ifstream f(matrix_path);
    int M, N;
    f >> M >> N; // 读取矩阵维度

    // 读取矩阵数据到内存，同时统计度数
    std::vector<std::vector<int>> H_data(M, std::vector<int>(N));
    std::vector<int> row_degrees(M, 0);
    std::vector<int> col_degrees(N, 0);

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
    }
    f.close();

    // 初始化 GF 参数
    int p = 6; // 对应 GF(16)
    int q = 64;
    GFq gf(p); // 全局初始化 GF 表

    std::cout << ">>> Matrix Data Loaded. M=" << M << ", N=" << N << ", GF(" << q << ")"
              << std::endl;

    // =========================================================
    // 2. 手动构建 LDPC_Code 对象 (绕过 GetFromFile)
    // =========================================================
    LDPC_Code ldpc_code;
    ldpc_code.BlockLength = N;

    // 必须设置 mapping，否则节点计算时会崩溃
    ldpc_code.MapInUse.Set_Q(q);

    // *********************************************************
    // 【关键修复】必须先分配列表容量！
    // *********************************************************
    ldpc_code.Variables.Allocate(N);
    ldpc_code.Checks.Allocate(M);

    // --- A. 创建变量节点 (Variable Nodes) ---
    std::vector<variable_node *> v_nodes(N);
    for (int j = 0; j < N; ++j) {
        v_nodes[j] = new variable_node();
        v_nodes[j]->SetID(j);
        v_nodes[j]->MapInUse = &ldpc_code.MapInUse;

        // 关键：根据统计的度数分配内存 (Node.h 要求)
        int deg = col_degrees[j];
        if (deg > 0) {
            v_nodes[j]->edges = new edge *[deg];
            v_nodes[j]->MaxEdges = deg;
            v_nodes[j]->degree = 0; // 重置，供后面 add_edge 使用
        }

        // 初始化 InitialMessage 的大小
        v_nodes[j]->InitialMessage.Set_q(q);

        // 添加到 LDPC 对象的列表 (现在不会报错了)
        ldpc_code.Variables.Add(*v_nodes[j]);
    }

    // --- B. 创建校验节点 (Check Nodes) ---
    std::vector<check_node *> c_nodes(M);
    for (int i = 0; i < M; ++i) {
        c_nodes[i] = new check_node();
        c_nodes[i]->SetID(i);

        int deg = row_degrees[i];
        if (deg > 0) {
            c_nodes[i]->edges = new edge *[deg];
            c_nodes[i]->MaxEdges = deg;
            c_nodes[i]->degree = 0;
        }
        ldpc_code.Checks.Add(*c_nodes[i]);
    }

    // --- C. 创建边并连接 (Edges) ---
    int edge_count = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int val = H_data[i][j];
            if (val != 0) {
                edge *e = new edge();

                // 设置权重
                e->label.val = val;

                // 连接节点 (注意顺序：Variable, Check)
                e->set_nodes(v_nodes[j], c_nodes[i]);

                // 初始化边的消息大小
                e->LeftBoundMessage.Set_q(q);
                e->RightBoundMessage.Set_q(q);

                // 添加到节点的边列表
                // c_nodes[i]->add_edge(e);
                // v_nodes[j]->add_edge(e);
                edge_count++;
            }
        }
    }

    // 设置一个虚拟信道防止空指针调用
    BSC_Channel dummy_channel;
    ldpc_code.SetChannel(dummy_channel);

    std::vector<double> fm_list = {0.005, 0.01, 0.015, 0.02, 0.025, 0.03};

    // =========================================================
    // 3. 仿真主循环 (去极化信道)
    // =========================================================
    int max_frames = 1000;
    int max_iter = 50;
    int min_err_frames = 30;

    std::string csv_file = "simulation_results.csv";
    std::ofstream out_csv(csv_file);
    out_csv << "f_m,BER,FER,TotalFrames" << std::endl;

    std::cout << "\n=== Starting Simulation (Depolarizing Channel) ===\n" << std::endl;

    for (double fm : fm_list) {
        long long total_bit_errors = 0;
        int total_frame_errors = 0;
        int frames = 0;

        // --- 3.1 预计算 LLR 表 (Lookup Table) ---
        // 对应论文公式: P(e) = fm^w * (1-fm)^(p-w)
        std::vector<double> symbol_llrs(q);
        for (int a = 0; a < q; ++a) {
            int w = get_hamming_weight(a, p);
            double prob = std::pow(fm, w) * std::pow(1.0 - fm, p - w);
            if (prob < 1e-30)
                prob = 1e-30;
            symbol_llrs[a] = std::log(prob);
        }

        while (frames < max_frames) {
            // 错误帧统计足够时，提前结束当前 f_m 点
            if (total_frame_errors >= min_err_frames)
                break;

            frames++;

            // --- 3.2 注入信道信息 ---
            for (int n = 0; n < N; ++n) {
                // 重置该节点的 InitialMessage
                // Message类重载了 []，可以直接赋值
                for (int a = 0; a < q; ++a) {
                    v_nodes[n]->InitialMessage[a] = symbol_llrs[a];
                }
                v_nodes[n]->InitialMessage.Normalize();
            }

            // --- 3.3 运行译码 ---
            // 返回值 residue 表示最终校验子的不满足程度
            double residue = ldpc_code.Belief_Propagation_Decoder(max_iter);

            // --- 3.4 统计错误 ---
            // residue > 0.001 意味着校验方程未满足，解码失败
            bool success = (residue < 0.001);

            if (!success) {
                total_frame_errors++;

                // 估算误码率 (BER)：
                // 读取变量节点的 DecSymbol (解码后的硬判决符号)
                int bit_errs = 0;
                for (int n = 0; n < N; ++n) {
                    // 我们发送的是全零码字，所以 DecSymbol != 0 就是错的
                    if (v_nodes[n]->DecSymbol.val != 0) {
                        bit_errs += get_hamming_weight(v_nodes[n]->DecSymbol.val, p);
                    }
                }
                // 保护措施：如果解码发散导致 DecSymbol 也没更新，用最坏情况估计
                if (bit_errs == 0)
                    bit_errs = (N * p) / 2;

                total_bit_errors += bit_errs;
            }
        }

        // 计算结果
        double fer = (double)total_frame_errors / frames;
        double ber = (double)total_bit_errors / (frames * N * p);

        // 打印与保存
        std::cout << "f_m=" << fm << " | Frames: " << frames << " | FER: " << fer
                  << " | BER: " << ber << std::endl;

        out_csv << fm << "," << ber << "," << fer << "," << frames << std::endl;
    }

    out_csv.close();
    std::cout << "\n>>> Simulation Finished. Results saved to " << csv_file << std::endl;
    return 0;
}
