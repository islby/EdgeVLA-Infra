# Experiment Report: Injected Delay (150ms)

*Hardware: Ubuntu (Simulator) + DGX Spark (Inference)*

### Part 1: LIBERO Task Success Rate

| Metric | Value |
| :--- | :--- |
| **Total Episodes** | 10 |
| **Successful Episodes** | 3 |
| **Overall Success Rate** | **30.0%** |
| Average Steps / Episode | 417.4 steps (~41.7 sec) |
| Timeout Failures (>=500 steps) | 7 |

### Part 2 & 3: Latency Breakdown (End-to-End)

| Component | P50 | P95 | P99 |
| :--- | :--- | :--- | :--- |
| **Spark Pipeline** (Preprocess+Infer+Post) | 8.20 ms | 21.40 ms | 21.65 ms |
| **Injected Delay** (Simulated Network) | ~150.3 ms | ~150.3 ms | ~150.3 ms |
| **Spark Total** (Pipeline + Delay) | 158.53 ms | 171.78 ms | 172.07 ms |
| **C++ RTT** (End-to-End) | 210.98 ms | 256.99 ms | 266.22 ms |
| **Pure Network Overhead** (ZMQ+PB) | **51.20 ms** | 96.89 ms | 102.97 ms |

*(Note: Aligned 2524 observations. Pure Network = RTT - Simulated Total.)*

### Part 4: Queue Backlog (Dropped Observations)

- **Total Dropped Frames in Spark Queue**: 1512
- **Max Dropped Frames in a single cycle**: 4
- **Average Dropped Frames per request**: 0.60

*(Note: Due to `Latest-Only` strategy, these frames were discarded to maintain real-time performance.)*

### Visualization

![Latency Histogram](latency_histogram_delay150.png)

![Latency CDF](latency_cdf_delay150.png)

