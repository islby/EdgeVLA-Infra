import matplotlib.pyplot as plt

delays = [0, 50, 100, 150]
success_rates = [90, 90, 60, 30]
dropped = [972, 3, 435, 1512]

fig, ax1 = plt.subplots(figsize=(8, 5))

# 画成功率折线
ax1.plot(delays, success_rates, marker='o', color='green', label='Success Rate (%)', linewidth=2)
ax1.set_xlabel('Injected Latency (ms)', fontsize=12)
ax1.set_ylabel('Success Rate (%)', color='green', fontsize=12)
ax1.set_ylim(0, 100)

# 画积压丢帧柱状图 (用右轴)
ax2 = ax1.twinx()
ax2.bar(delays, dropped, alpha=0.3, color='red', width=15, label='Dropped Frames')
ax2.set_ylabel('Dropped Frames (Queue Backlog)', color='red', fontsize=12)

plt.title('System Identification: Latency vs. Task Success Rate')
plt.grid(True, linestyle='--')
plt.tight_layout()
plt.savefig("latency_vs_success.png", dpi=300)
plt.show()