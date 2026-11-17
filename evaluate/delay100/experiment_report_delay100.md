# Experiment Report: Injected Delay (100ms)

*Hardware: Ubuntu (Simulator) + DGX Spark (Inference)*

### Part 1: LIBERO Task Success Rate

| Metric | Value |
| :--- | :--- |
| **Total Episodes** | 10 |
| **Successful Episodes** | 6 |
| **Overall Success Rate** | **60.0%** |
| Average Steps / Episode | 350.0 steps (~35.0 sec) |
| Timeout Failures (>=500 steps) | 4 |

### Part 2 & 3: Latency Breakdown (End-to-End)

| Component | P50 | P95 | P99 |
| :--- | :--- | :--- | :--- |
| **Spark Pipeline** (Preprocess+Infer+Post) | 8.64 ms | 22.87 ms | 23.11 ms |
| **Injected Delay** (Simulated Network) | ~100.4 ms | ~100.4 ms | ~100.4 ms |
| **Spark Total** (Pipeline + Delay) | 108.98 ms | 123.50 ms | 123.73 ms |
| **C++ RTT** (End-to-End) | 165.61 ms | 213.68 ms | 223.17 ms |
| **Pure Network Overhead** (ZMQ+PB) | **51.84 ms** | 97.58 ms | 103.55 ms |

*(Note: Aligned 2888 observations. Pure Network = RTT - Simulated Total.)*

### Part 4: Queue Backlog (Dropped Observations)

- **Total Dropped Frames in Spark Queue**: 435
- **Max Dropped Frames in a single cycle**: 3
- **Average Dropped Frames per request**: 0.15

*(Note: Due to `Latest-Only` strategy, these frames were discarded to maintain real-time performance.)*

### Visualization

![Latency Histogram](latency_histogram_delay100.png)

![Latency CDF](latency_cdf_delay100.png)

