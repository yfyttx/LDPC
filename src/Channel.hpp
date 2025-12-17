#ifndef CHANNEL_UTILS_HPP
#define CHANNEL_UTILS_HPP

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

class ChannelUtils {
  private:
    std::mt19937 rng; // 随机数生成器

  public:
    ChannelUtils() : rng(std::random_device{}()) {
    }

    // ==========================================
    // 1. BSC Channel (二元对称信道)
    // ==========================================
    // 输入: 发送的码字 (std::vector<int>)
    // 参数: p (翻转概率)
    // 输出: 接收到的硬判决码字
    std::vector<int> pass_through_bsc(const std::vector<int> &codeword, double p) {
        std::bernoulli_distribution dist(p);
        std::vector<int> received = codeword;

        for (auto &bit : received) {
            if (dist(rng)) {
                // 如果随机数命中概率 p，则翻转比特
                bit = 1 - bit;
            }
        }
        return received;
    }

    // ==========================================
    // 2. AWGN Channel (加性高斯白噪声信道)
    // ==========================================
    // 适用于 GF(q) 非二元码
    // 输入: 发送的符号码字 (std::vector<int>, 每个元素是 0 到 q-1)
    // 参数:
    //   - sigma: 噪声标准差 (sigma = sqrt(N0/2))
    //   - q: 伽罗瓦域大小 (例如 16, 64, 256)
    // 输出:
    //   - LLRs: N x q 的二维向量。LLRs[n][a] 表示第 n 个符号是 GF 元素 a 的对数似然。
    std::vector<std::vector<double>> pass_through_awgn(const std::vector<int> &codeword,
                                                       double sigma, int q) {
        int N = codeword.size();
        int p_bits = std::log2(q); // 每个符号的比特数，例如 GF(16) -> 4 bits

        // 1. 调制 + 加噪 (Symbol -> Bits -> BPSK -> +Noise)
        // 我们不直接存储波形，而是直接计算接收到的比特 LLR

        std::normal_distribution<double> norm_dist(0.0, sigma);
        std::vector<std::vector<double>> received_signal_llrs(N, std::vector<double>(p_bits));

        for (int n = 0; n < N; ++n) {
            int symbol = codeword[n];
            for (int b = 0; b < p_bits; ++b) {
                // 提取符号的第 b 个比特 (从低位到高位)
                int bit = (symbol >> b) & 1;

                // BPSK 调制: 0 -> +1.0, 1 -> -1.0
                double tx_signal = (bit == 0) ? 1.0 : -1.0;

                // 加噪: y = x + n
                double noise = norm_dist(rng);
                double rx_signal = tx_signal + noise;

                // 计算该比特的 LLR (Log-Likelihood Ratio)
                // LLR(b) = log( P(y|b=0) / P(y|b=1) ) = 2 * y / sigma^2
                double bit_llr = (2.0 * rx_signal) / (sigma * sigma);

                received_signal_llrs[n][b] = bit_llr;
            }
        }

        // 2. 组装符号 LLR (Bit LLRs -> Symbol LLRs)
        // 计算每个可能的 GF 符号 (0 到 q-1) 的概率
        std::vector<std::vector<double>> symbol_llrs(N, std::vector<double>(q));

        for (int n = 0; n < N; ++n) {
            for (int element = 0; element < q; ++element) {
                double log_prob = 0.0;

                // 一个符号的概率是其组成比特概率的乘积 (在对数域是求和)
                for (int b = 0; b < p_bits; ++b) {
                    int bit_val = (element >> b) & 1;

                    // 如果 element 的第 b 位是 0，我们加上 P(b=0) 的 log 似然
                    // 如果 element 的第 b 位是 1，我们加上 P(b=1) 的 log 似然
                    // 注意: bit_llr > 0 意味着倾向于 0，< 0 倾向于 1

                    if (bit_val == 0) {
                        // log(P(b=0)) ∝ 0 if LLR is huge positive.
                        // 使用 Jacobian Log 或简单近似。这里简化处理：
                        // LogProb(0) ≈ (LLR > 0) ? 0 : LLR
                        // 更精确的: log(1 / (1 + exp(-LLR))) = -log(1 + exp(-LLR))
                        // 为简单起见，我们直接累加匹配度
                        log_prob +=
                            (received_signal_llrs[n][b] > 0) ? received_signal_llrs[n][b] : 0;
                    } else {
                        // log(P(b=1))
                        log_prob +=
                            (received_signal_llrs[n][b] < 0) ? -received_signal_llrs[n][b] : 0;
                    }
                }
                // 注意：这只是一个相对的度量（Metric），不是严格归一化的 Log Probability
                // 但对于 BP 译码器来说，只要相对大小正确即可。
                // 也可以直接用简单的欧氏距离: - || y - mod(element) ||^2

                // 这里使用最标准的定义：初始概率向量
                // 重新计算：直接计算符号概率
                symbol_llrs[n][element] = 0; // 重置
            }

            // 更标准的做法：直接计算后验概率
            // P(Si = a | Y) ∝ exp( - || Y - mod(a) ||^2 / 2sigma^2 )
            // Log P ∝ - sum ( (y_b - mod(a)_b)^2 )
            for (int element = 0; element < q; ++element) {
                double dist_sq = 0.0;
                for (int b = 0; b < p_bits; ++b) {
                    int bit_val = (element >> b) & 1;
                    double expected_val = (bit_val == 0) ? 1.0 : -1.0;
                    // 重建刚才的 rx_signal
                    double rx_val = received_signal_llrs[n][b] * (sigma * sigma) / 2.0;

                    double d = rx_val - expected_val;
                    dist_sq += d * d;
                }
                // 译码器通常需要 log-probability
                symbol_llrs[n][element] = -dist_sq;
            }
        }

        return symbol_llrs;
    }
};

#endif // CHANNEL_UTILS_HPP
