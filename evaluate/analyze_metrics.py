import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

def main():
    # ==========================================
    # 1. 动态解析命令行参数
    # ==========================================
    parser = argparse.ArgumentParser(description="自动分析延迟注入实验数据")
    parser.add_argument("--delay", type=int, default=150, help="注入的延迟时间(ms)，例如 0, 50, 100, 2500")
    args = parser.parse_args()
    
    delay_ms = args.delay
    
    # ==========================================
    # 2. 自动推导文件路径与名称
    # ==========================================
    folder = f"delay{delay_ms}" if delay_ms > 0 else "delay0"
    
    # 文件路径 (根据你之前的命名规范推导)
    FILE_LIBERO = f"{folder}/metrics_libero_test_delay{delay_ms}ms.csv"
    if delay_ms == 0: 
        FILE_LIBERO = f"{folder}/metrics_libero_baseline.csv"
        
    FILE_SPARK = f"{folder}/metrics_spark_delay_{delay_ms}.csv"
    FILE_CPP = f"{folder}/metrics_cpp.csv"
    
    # 输出文件名
    MD_FILE = f"experiment_report_delay{delay_ms}.md"
    HIST_PNG = f"latency_histogram_delay{delay_ms}.png"
    CDF_PNG = f"latency_cdf_delay{delay_ms}.png"

    print(f" Loading data for Delay = {delay_ms} ms from folder '{folder}'...")
    if not all(os.path.exists(f) for f in [FILE_LIBERO, FILE_SPARK, FILE_CPP]):
        print(f" Error: Data files not found! Expected:\n - {FILE_LIBERO}\n - {FILE_SPARK}\n - {FILE_CPP}")
        print(" 请检查文件夹名称和CSV文件命名是否匹配。")
        return

    df_libero = pd.read_csv(FILE_LIBERO)
    df_spark = pd.read_csv(FILE_SPARK)
    df_cpp = pd.read_csv(FILE_CPP)

    # 计算实际注入的延迟
    inject_delay_ms = df_spark['simulated_total_ms'].mean() - df_spark['policy_pipeline_ms'].mean()

    # ==========================================
    # 3. 开启 Markdown 文件写入
    # ==========================================
    with open(MD_FILE, "w", encoding="utf-8") as md:
        def log(text=""):
            print(text)
            md.write(text + "\n")

        log(f"# Experiment Report: Injected Delay ({delay_ms}ms)\n")
        log("*Hardware: Ubuntu (Simulator) + DGX Spark (Inference)*\n")

        # ------------------------------------------
        # Part 1: Success Rate
        # ------------------------------------------
        total_episodes = len(df_libero)
        success_count = df_libero['success'].sum()
        success_rate = (success_count / total_episodes) * 100
        avg_steps = df_libero['total_steps'].mean()
        timeout_count = len(df_libero[df_libero['total_steps'] >= 500])

        log("### Part 1: LIBERO Task Success Rate\n")
        log("| Metric | Value |")
        log("| :--- | :--- |")
        log(f"| **Total Episodes** | {total_episodes} |")
        log(f"| **Successful Episodes** | {success_count} |")
        log(f"| **Overall Success Rate** | **{success_rate:.1f}%** |")
        log(f"| Average Steps / Episode | {avg_steps:.1f} steps (~{avg_steps * 0.1:.1f} sec) |")
        log(f"| Timeout Failures (>=500 steps) | {timeout_count} |\n")

        # ------------------------------------------
        # Part 2 & 3: Latency Analysis
        # ------------------------------------------
        df_spark_warm = df_spark.iloc[1:] if len(df_spark) > 10 else df_spark
        
        def get_p(data, name):
            p50 = np.percentile(data, 50)
            p95 = np.percentile(data, 95)
            p99 = np.percentile(data, 99)
            return p50, p95, p99

        infer_p50, infer_p95, infer_p99 = get_p(df_spark_warm['policy_pipeline_ms'], "Policy Pipeline")
        total_p50, total_p95, total_p99 = get_p(df_spark_warm['simulated_total_ms'], "Simulated Total")
        rtt_p50, rtt_p95, rtt_p99 = get_p(df_cpp['rtt_ms'], "Network RTT")

        log("### Part 2 & 3: Latency Breakdown (End-to-End)\n")
        log("| Component | P50 | P95 | P99 |")
        log("| :--- | :--- | :--- | :--- |")
        log(f"| **Spark Pipeline** (Preprocess+Infer+Post) | {infer_p50:.2f} ms | {infer_p95:.2f} ms | {infer_p99:.2f} ms |")
        
        if delay_ms > 0:
            log(f"| **Injected Delay** (Simulated Network) | ~{inject_delay_ms:.1f} ms | ~{inject_delay_ms:.1f} ms | ~{inject_delay_ms:.1f} ms |")
            
        log(f"| **Spark Total** (Pipeline + Delay) | {total_p50:.2f} ms | {total_p95:.2f} ms | {total_p99:.2f} ms |")
        log(f"| **C++ RTT** (End-to-End) | {rtt_p50:.2f} ms | {rtt_p95:.2f} ms | {rtt_p99:.2f} ms |")

        # ------------------------------------------
        # Part 4: Queue Backlog & Network Overhead
        # ------------------------------------------
        df_merge = pd.merge(df_cpp, df_spark, on="obs_id", how="inner")
        if not df_merge.empty:
            df_merge['network_pure_ms'] = (df_merge['rtt_ms'] - df_merge['simulated_total_ms']).clip(lower=0)
            net_p50, net_p95, net_p99 = get_p(df_merge['network_pure_ms'], "Pure Network")
            
            log(f"| **Pure Network Overhead** (ZMQ+PB) | **{net_p50:.2f} ms** | {net_p95:.2f} ms | {net_p99:.2f} ms |\n")
            log(f"*(Note: Aligned {len(df_merge)} observations. Pure Network = RTT - Simulated Total.)*\n")

            if 'dropped_observations' in df_spark.columns:
                total_dropped = df_spark['dropped_observations'].sum()
                max_dropped = df_spark['dropped_observations'].max()
                avg_dropped = df_spark['dropped_observations'].mean()
                
                log("### Part 4: Queue Backlog (Dropped Observations)\n")
                log(f"- **Total Dropped Frames in Spark Queue**: {total_dropped}")
                log(f"- **Max Dropped Frames in a single cycle**: {max_dropped}")
                log(f"- **Average Dropped Frames per request**: {avg_dropped:.2f}\n")
                log("*(Note: Due to `Latest-Only` strategy, these frames were discarded to maintain real-time performance.)*\n")
        else:
            log("Warning: No matching obs_id found between C++ and Spark CSVs.\n")

        # ------------------------------------------
        # Plotting (动态标题与图片名)
        # ------------------------------------------
        print(f"\n Generating plots for {delay_ms}ms...")
        
        # Figure 1: Latency Distribution Histogram
        plt.figure(figsize=(10, 6))
        plt.hist(df_cpp['rtt_ms'], bins=30, alpha=0.5, label='RTT (C++)', color='blue')
        plt.hist(df_spark_warm['policy_pipeline_ms'], bins=30, alpha=0.5, label='Pipeline (Spark)', color='orange')
        plt.title(f'Latency Distribution (Injected {delay_ms}ms)')
        plt.xlabel('Latency (ms)')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(HIST_PNG, dpi=300)

        # Figure 2: Latency CDF
        plt.figure(figsize=(10, 6))
        x_rtt = np.sort(df_cpp['rtt_ms'])
        y_rtt = np.arange(1, len(x_rtt) + 1) / len(x_rtt)
        plt.plot(x_rtt, y_rtt, marker='.', linestyle='none', label='RTT CDF', color='blue')
        
        x_infer = np.sort(df_spark_warm['simulated_total_ms'])
        y_infer = np.arange(1, len(x_infer) + 1) / len(x_infer)
        plt.plot(x_infer, y_infer, marker='.', linestyle='none', label='Simulated Total CDF', color='orange')
        plt.title(f'Latency CDF (Injected {delay_ms}ms)')
        plt.xlabel('Latency (ms)')
        plt.ylabel('Cumulative Probability')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(CDF_PNG, dpi=300)
        
        log("### Visualization\n")
        log(f"![Latency Histogram]({HIST_PNG})\n")
        log(f"![Latency CDF]({CDF_PNG})\n")

        print(f" Saved all results to {MD_FILE}")

if __name__ == "__main__":
    main()