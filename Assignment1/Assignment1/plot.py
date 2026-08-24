import numpy as np
import matplotlib.pyplot as plt

t8_m1 = np.loadtxt("timing_data/Timing_P8_M262144.dat")[:, 2]
t16_m1 = np.loadtxt("timing_data/Timing_P16_M262144.dat")[:, 2]
t32_m1 = np.loadtxt("timing_data/Timing_P32_M262144.dat")[:, 2]

t8_m2 = np.loadtxt("timing_data/Timing_P8_M1048576.dat")[:, 2]
t16_m2 = np.loadtxt("timing_data/Timing_P16_M1048576.dat")[:, 2]
t32_m2 = np.loadtxt("timing_data/Timing_P32_M1048576.dat")[:, 2]

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

axes[0].boxplot([t8_m1, t16_m1, t32_m1], tick_labels=["8", "16", "32"], showmeans=True)

axes[0].set_title("M = 262144")
axes[0].set_xlabel("Processes (P)")
axes[0].set_ylabel("Time (seconds)")
axes[0].set_ylim(0, 1.4)
axes[0].grid(axis="y", linestyle="--", alpha=0.6)

axes[1].boxplot([t8_m2, t16_m2, t32_m2], tick_labels=["8", "16", "32"], showmeans=True)

axes[1].set_title("M = 1048576")
axes[1].set_xlabel("Processes (P)")
axes[0].set_ylim(0, 1.4)
axes[1].grid(axis="y", linestyle="--", alpha=0.6)

plt.suptitle("Execution Time vs Number of Processes")
plt.tight_layout()
plt.savefig("Timing_Boxplot.pdf")
plt.show()
