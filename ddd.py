import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-10, 10, 100)
y = 2 * x + 3

plt.figure(figsize=(8, 6))
plt.plot(x, y, 'b-', linewidth=2, label='y = 2x + 3')
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
plt.grid(True, alpha=0.3)
plt.xlabel('x')
plt.ylabel('y')
plt.title('一次函数 y = 2x + 3')
plt.legend()
plt.xlim(-10, 10)
plt.ylim(-20, 25)

plt.show()
