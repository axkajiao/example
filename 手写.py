import torch
from torch.utils.data import TensorDataset  # 构造数据集对象
from torch.utils.data import DataLoader  # 数据加载器
from torch import nn  # nn模块有平方损失函数和假设函数
from torch import optim  # optim模块中有优化器函数
from sklearn.datasets import make_regression  # 创建线性回归模型
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def create_dataset():
    x, y, coef = make_regression(
        n_samples=100,
        n_features=1,
        noise=10,
        coef=True,
        bias=14.5,
        random_state=42
    )

    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    return x, y, coef


def train(x, y, coef):
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    model = nn.Linear(1, 1)
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    epochs, loss_list = 100, []
    for epoch in range(epochs):
        total_loss, total_samples = 0.0, 0
        for train_x, train_y in dataloader:
            y_pred = model(train_x)
            loss = criterion(y_pred, train_y.reshape(-1, 1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(train_x)
            total_samples += len(train_x)
        loss_list.append(total_loss / total_samples)
        # print(f'第{epoch + 1}轮，平均损失值{loss_list[-1]:.3f}')
    print(f'权重：{model.weight.item():.3f},偏置:{model.bias.item():.3f}')
    plt.plot(range(epochs), loss_list)
    plt.title("平均损失函数")
    plt.grid(True)
    plt.show()
    plt.figure()
    plt.scatter(x, y)
    plt.grid()
    plt.show()
    plt.figure()

    with torch.no_grad():
        y_pred = torch.tensor([(v * model.weight + model.bias).item() for v in x])
    y_true = torch.tensor([v.item() * coef + 14.5 for v in x])  # 方括号：列表推导，不是生成器
    plt.plot(x, y_pred, color='red', label='预测值')
    plt.plot(x, y_true, color='blue', label='真实值')
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == '__main__':
    x, y, coef = create_dataset()
    print(f"x:{x}, y:{y}, 偏置:{coef}")
    train(x, y, coef)
