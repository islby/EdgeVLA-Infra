# Experiment Report: Injected Delay (50ms)

*Hardware: Ubuntu (Simulator) + DGX Spark (Inference)*

### Part 1: LIBERO Task Success Rate

| Metric | Value |
| :--- | :--- |
| **Total Episodes** | 10 |
| **Successful Episodes** | 9 |
| **Overall Success Rate** | **90.0%** |
| Average Steps / Episode | 213.8 steps (~21.4 sec) |
| Timeout Failures (>=500 steps) | 1 |

### Part 2 & 3: Latency Breakdown (End-to-End)

| Component | P50 | P95 | P99 |
| :--- | :--- | :--- | :--- |
| **Spark Pipeline** (Preprocess+Infer+Post) | 21.69 ms | 22.39 ms | 22.80 ms |
| **Injected Delay** (Simulated Network) | ~50.5 ms | ~50.5 ms | ~50.5 ms |
| **Spark Total** (Pipeline + Delay) | 72.27 ms | 72.79 ms | 73.21 ms |
| **C++ RTT** (End-to-End) | 75.34 ms | 76.14 ms | 107.35 ms |
| **Pure Network Overhead** (ZMQ+PB) | **3.09 ms** | 3.61 ms | 14.49 ms |

*(Note: Aligned 1791 observations. Pure Network = RTT - Simulated Total.)*

### Part 4: Queue Backlog (Dropped Observations)

- **Total Dropped Frames in Spark Queue**: 3
- **Max Dropped Frames in a single cycle**: 3
- **Average Dropped Frames per request**: 0.00

*(Note: Due to `Latest-Only` strategy, these frames were discarded to maintain real-time performance.)*

### Visualization

![Latency Histogram](latency_histogram_delay50.png)

![Latency CDF](latency_cdf_delay50.png)

