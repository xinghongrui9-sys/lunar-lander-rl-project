import pygame
pygame.init()
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt

# -------------------------- 1. 配置参数 --------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先使用GPU
ENV_NAME = "LunarLander-v3"
EPISODES = 500  # 训练轮数
MAX_STEPS = 1000  # 每轮最大步数
BATCH_SIZE = 128  # 经验回放批次大小
GAMMA = 0.99  # 折扣因子
LEARNING_RATE = 5e-4  # 学习率
EPSILON_START = 1.0  # 初始探索率（随机动作概率）
EPSILON_END = 0.01  # 最小探索率
EPSILON_DECAY = 0.998  # 探索率衰减系数
MEMORY_SIZE = 100000  # 经验回放缓冲区大小
TARGET_UPDATE_FREQ = 10  # 目标网络更新频率（每10轮更新一次）

# -------------------------- 2. DQN网络定义 --------------------------
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        # 8维状态 → 64维隐藏层 → 64维隐藏层 → 4维动作（对应4个离散动作）
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        # 前向传播：输入状态 → 输出每个动作的Q值
        return self.network(x)

# -------------------------- 3. 经验回放缓冲区 --------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)  # 双端队列，超出容量自动丢弃旧数据

    def add(self, state, action, reward, next_state, done):
        # 添加经验（状态、动作、奖励、下一状态、是否结束）
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        # 随机采样批次经验
        batch = random.sample(self.buffer, batch_size)
        # 转换为numpy数组，再转为torch张量
        states = torch.tensor(np.array([item[0] for item in batch]), dtype=torch.float32).to(DEVICE)
        actions = torch.tensor([item[1] for item in batch], dtype=torch.long).to(DEVICE)
        rewards = torch.tensor([item[2] for item in batch], dtype=torch.float32).to(DEVICE)
        next_states = torch.tensor(np.array([item[3] for item in batch]), dtype=torch.float32).to(DEVICE)
        dones = torch.tensor([item[4] for item in batch], dtype=torch.float32).to(DEVICE)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)

# -------------------------- 4. 智能体训练逻辑 --------------------------
def train_agent():
    # 关键修改：render_mode="human" 开启实时可视化
    env = gym.make(ENV_NAME, render_mode="human")  # 训练时实时显示窗口
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy_net = DQN(state_dim, action_dim).to(DEVICE)
    target_net = DQN(state_dim, action_dim).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(MEMORY_SIZE)
    epsilon = EPSILON_START
    episode_rewards = []

    for episode in range(EPISODES):
        state, _ = env.reset()
        total_reward = 0

        for step in range(MAX_STEPS):
            # -------------------------- 新增：键盘控制（保存/退出） --------------------------
            for event in pygame.event.get():  # 监听键盘事件（依赖pygame，Gymnasium渲染默认用pygame）
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_s:  # 按 S 键保存当前模型
                        torch.save(policy_net.state_dict(), "lunar_lander_temp.pth")
                        print(f"\n临时模型已保存：lunar_lander_temp.pth（当前轮次：{episode+1}，奖励：{total_reward:.2f}）")
                    if event.key == pygame.K_q:  # 按 Q 键中断训练
                        print(f"\n手动中断训练，最后模型已保存：lunar_lander_temp.pth")
                        env.close()
                        return
            # --------------------------------------------------------------------------------

            # 原有动作选择逻辑（不变）
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                q_values = policy_net(state_tensor)
                action = q_values.argmax().item()

            # 原有环境交互逻辑（不变）
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            replay_buffer.add(state, action, reward, next_state, done)

            # 原有经验回放逻辑（不变）
            if len(replay_buffer) >= BATCH_SIZE:
                states, actions, rewards, next_states, dones = replay_buffer.sample(BATCH_SIZE)
                current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = target_net(next_states).max(1)[0]
                    target_q = rewards + GAMMA * next_q * (1 - dones)
                loss = nn.MSELoss()(current_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            state = next_state
            if done:
                break

        # 原有轮次结束逻辑（不变）
        episode_rewards.append(total_reward)
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        if (episode + 1) % TARGET_UPDATE_FREQ == 0:
            target_net.load_state_dict(policy_net.state_dict())
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"Episode: {episode+1:4d} | Avg Reward: {avg_reward:6.2f} | Epsilon: {epsilon:.3f}")

        # （可选）保留原目标，但不强制等待——即使没到200分，也能手动保存
        if len(episode_rewards) >= 10 and np.mean(episode_rewards[-10:]) >= 200:
            print(f"\n训练完成！模型已保存：lunar_lander_dqn.pth")
            torch.save(policy_net.state_dict(), "lunar_lander_dqn.pth")
            break

    env.close()
    # 训练结束后自动保存最后模型
    torch.save(policy_net.state_dict(), "lunar_lander_final.pth")
    print(f"\n训练结束（未达200分目标），最后模型已保存：lunar_lander_final.pth")

# -------------------------- 5. 测试训练好的智能体 --------------------------
def test_agent(model_path="lunar_lander_dqn.pth"):
    # 1. 初始化环境（开启实时渲染，可视化着陆过程）
    env = gym.make(ENV_NAME, render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # 2. 加载训练好的模型
    policy_net = DQN(state_dim, action_dim).to(DEVICE)
    policy_net.load_state_dict(torch.load(model_path))
    policy_net.eval()  # 测试模式，不训练

    # 3. 测试5轮
    for episode in range(5):
        state, _ = env.reset()
        total_reward = 0

        for step in range(MAX_STEPS):
            # 用模型预测最优动作
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            q_values = policy_net(state_tensor)
            action = q_values.argmax().item()

            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

            # 更新状态
            state = next_state

            if done:
                break

        print(f"Test Episode {episode+1} | Total Reward: {total_reward:.2f}")

    env.close()

# -------------------------- 6. 运行入口 --------------------------
if __name__ == "__main__":
    # 第一步：训练智能体（约300-400轮可达到目标）
    train_agent()

    # 第二步：测试训练好的智能体（训练完成后执行）
    # test_agent()