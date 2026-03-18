import subprocess
import matplotlib.pyplot as plt
import re
import os
import sys

# ================= 配置区域 (请根据实际情况修改) =================

# C++ 可执行文件路径
executable_path = "./q_LDPC"

# 校验矩阵文件路径 (请修改为你实际存在的 .alist 文件路径)
# 常见的在你的目录下可能是: matrices/H_gamma_nb.alist 或 matrices/N128_K64_GF256.txt
matrix_file = "../NB_LDPC_FB_public-master/matrices/H_gamma_nb.alist"

# 仿真参数
max_iter = "50"      # 最大迭代次数 (测试时设小一点，跑大图时设 500)
num_runs = "200"     # 运行多少个 Frame (越大曲线越平滑，但也越慢)

# 要仿真的信道类型: 'AWGN' 或 'BSC'
# 注意: 你的 C++ 帮助信息显示 BSC 可能未实现 (BSC Channel Options :Not implemented yet)
# 如果跑 BSC 报错，请切换回 AWGN
sim_type = 'AWGN' 

# 扫描范围
if sim_type == 'AWGN':
    # SNR 范围 (dB)
    x_range = [1.0, 1.5, 2.0, 2.5, 3.0]
    channel_flag = "G"
    xlabel_text = "SNR (dB)"
elif sim_type == 'BSC':
    # 交叉概率范围
    x_range = [0.08, 0.06, 0.04, 0.02, 0.01]
    channel_flag = "B"
    xlabel_text = "Crossover Probability (p)"

# =============================================================

def parse_output(output):
    """
    尝试从 C++ 输出中提取 BER 和 FER。
    这里使用正则表达式匹配常见的输出格式。
    """
    # 假设输出中包含 "BER=..." 或 "Bit Error Rate: ..." 
    # 你可能需要根据实际运行结果调整这里的正则表达式
    ber = None
    fer = None
    
    # 尝试匹配: BER=1.23e-05 或 BER : 1.23e-05
    ber_match = re.search(r"(?i)BER\s*[:=]?\s*([\d\.eE+-]+)", output)
    if ber_match:
        ber = float(ber_match.group(1))
        
    # 尝试匹配: FER=1.23e-03 或 FER : 1.23e-03
    fer_match = re.search(r"(?i)FER\s*[:=]?\s*([\d\.eE+-]+)", output)
    if fer_match:
        fer = float(fer_match.group(1))
        
    return ber, fer

def run_simulation():
    if not os.path.exists(matrix_file):
        print(f"错误: 找不到矩阵文件: {matrix_file}")
        print("请修改脚本中的 'matrix_file' 变量。")
        return

    results_ber = []
    results_fer = []
    
    print(f"开始仿真 ({sim_type} Channel)...")
    print(f"{xlabel_text}\tBER\t\tFER")
    print("-" * 40)

    for x_val in x_range:
        # 构造命令
        # 用法: ./q_LDPC <input file> <SNR/crossover> -c <type> -i <iter> -r <runs>
        cmd = [
            executable_path,
            matrix_file,
            str(x_val),
            "-c", channel_flag,
            "-i", max_iter,
            "-r", num_runs
        ]
        
        try:
            # 运行 C++ 程序
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            output = result.stdout + result.stderr # 合并标准输出和错误输出
            
            # 解析结果
            ber, fer = parse_output(output)
            
            # 如果正则表达式没抓到，尝试打印原始输出供调试
            if ber is None or fer is None:
                print(f"\n警告: 无法在 SNR/p={x_val} 处解析结果。")
                print("C++ 程序的原始输出如下，请根据此修改脚本中的正则表达式 (parse_output 函数):")
                print("="*20)
                print(output)
                print("="*20)
                # 为了防止脚本崩溃，暂时填 None
                results_ber.append(None)
                results_fer.append(None)
                continue

            results_ber.append(ber)
            results_fer.append(fer)
            
            print(f"{x_val:.4f}\t\t{ber:.2e}\t{fer:.2e}")

        except subprocess.TimeoutExpired:
            print(f"{x_val}: 超时")
        except Exception as e:
            print(f"{x_val}: 运行错误 {e}")

    return results_ber, results_fer

def plot_results(ber, fer):
    # 过滤掉 None 的数据
    valid_indices = [i for i, v in enumerate(ber) if v is not None]
    if not valid_indices:
        print("没有有效数据用于绘图。")
        return

    x_valid = [x_range[i] for i in valid_indices]
    ber_valid = [ber[i] for i in valid_indices]
    fer_valid = [fer[i] for i in valid_indices]

    plt.figure(figsize=(10, 6))
    
    plt.semilogy(x_valid, ber_valid, 'b-o', label='BER', linewidth=2)
    plt.semilogy(x_valid, fer_valid, 'r--s', label='FER', linewidth=2)
    
    plt.xlabel(xlabel_text)
    plt.ylabel('Error Rate')
    plt.title(f'NB-LDPC Performance ({sim_type} Channel)')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    
    # 如果是 BSC 信道，通常对数坐标看 x 轴可能更好，这里看情况
    if sim_type == 'BSC':
        plt.gca().invert_xaxis() # 概率越小越好，通常习惯翻转 X 轴
        # plt.xscale('log') 

    filename = f"ldpc_results_{sim_type}.png"
    plt.savefig(filename)
    print(f"\n图表已保存为: {filename}")
    plt.show()

if __name__ == "__main__":
    ber, fer = run_simulation()
    if ber and fer:
        plot_results(ber, fer)
