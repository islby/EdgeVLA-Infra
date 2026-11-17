# Experiment Report: Injected Delay (0ms)

*Hardware: Ubuntu (Simulator) + DGX Spark (Inference)*

### Part 1: LIBERO Task Success Rate

| Metric | Value |
| :--- | :--- |
| **Total Episodes** | 10 |
| **Successful Episodes** | 9 |
| **Overall Success Rate** | **90.0%** |
| Average Steps / Episode | 197.9 steps (~19.8 sec) |
| Timeout Failures (>=500 steps) | 1 |

### Part 2 & 3: Latency Breakdown (End-to-End)

| Component | P50 | P95 | P99 |
| :--- | :--- | :--- | :--- |
| **Spark Pipeline** (Preprocess+Infer+Post) | 19.25 ms | 21.30 ms | 21.82 ms |
| **Spark Total** (Pipeline + Delay) | 19.25 ms | 21.30 ms | 21.83 ms |
| **C++ RTT** (End-to-End) | 21.60 ms | 24.27 ms | 25.06 ms |
| **Pure Network Overhead** (ZMQ+PB) | **2.44 ms** | 3.16 ms | 3.62 ms |

*(Note: Aligned 1776 observations. Pure Network = RTT - Simulated Total.)*

### Part 4: Queue Backlog (Dropped Observations)

- **Total Dropped Frames in Spark Queue**: 972
- **Max Dropped Frames in a single cycle**: 972
- **Average Dropped Frames per request**: 0.55

*(Note: Due to `Latest-Only` strategy, these frames were discarded to maintain real-time performance.)*

### Visualization

![Latency Histogram](latency_histogram_delay0.png)

![Latency CDF](latency_cdf_delay0.png)

