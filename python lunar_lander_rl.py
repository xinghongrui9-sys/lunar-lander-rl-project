import random
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import namedtuple, deque
import matplotlib.pyplot as plt
import os
from datetime import datetime
import argparse

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------- 超参数配置 --------------------------
class Config:
    # 环境参数
    ENV_NAME = "LunarLander-v3"
    
    # 训练参数
    EPISODES = 1000           # 训练总轮数
    BATCH_SIZE = 128          # 批次大小
    GAMMA = 0.99              # 折扣因子
    LR = 1e-4                 # 学习率
    TAU = 0.005               # 目标网络软更新系数
    
    # 探索策略
    EPSILON_START = 1.0       # 初始探索率
    EPSILON_MIN = 0.01        # 最小探索率
    EPSILON_DECAY = 0.995     # 探索率衰减（每轮）
    
    # 经验回放
    REPLAY_CAPACITY = 10000   # 经验池容量
    WARMUP_STEPS = 1000       # 预热步数
    
    # 模型保存
    SAVE_FREQ = 50            # 保存频率
    MODEL_DIR = "models"      # 模型保存目录
    
    # 设备
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def __init__(self):
        # 创建模型目录
        if not os.path.exists(self.MODEL_DIR):
            os.makedirs(self.MODEL_DIR)
        
        # 创建时间戳用于区分不同训练
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_path = os.path.join(self.MODEL_DIR, f"dqn_lunar_lander_{self.timestamp}.pth")

# -------------------------- DQN网络定义 --------------------------
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        # 简单的3层网络
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """Xavier初始化"""
        for layer in [self.layer1, self.layer2, self.layer3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)  # 输出每个动作的Q值，不需要激活函数

# -------------------------- 经验回放缓冲区 --------------------------
Transition = namedtuple("Transition", ["state", "action", "next_state", "reward", "done"])

class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)
    
    def push(self, *args):
        """保存一条经验"""
        self.memory.append(Transition(*args))
    
    def sample(self, batch_size):
        """随机采样一批经验"""
        if batch_size >= len(self.memory):
            return self.memory
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)

# -------------------------- 智能体类 --------------------------
class DQNAgent:
    def __init__(self, config):
        self.config = config
        self.env = gym.make(config.ENV_NAME)
        
        # 状态和动作空间
        self.n_observations = self.env.observation_space.shape[0]
        self.n_actions = self.env.action_space.n
        
        # 网络初始化
        self.policy_net = DQN(self.n_observations, self.n_actions).to(config.DEVICE)
        self.target_net = DQN(self.n_observations, self.n_actions).to(config.DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # 目标网络设置为评估模式
        
        # 优化器和损失函数
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=config.LR)
        self.criterion = nn.SmoothL1Loss()  # Huber Loss
        
        # 经验回放
        self.memory = ReplayMemory(config.REPLAY_CAPACITY)
        
        # 训练状态
        self.epsilon = config.EPSILON_START
        self.steps_done = 0
        
        # 训练记录
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        self.epsilons = []
        
        print(f"使用设备: {config.DEVICE}")
        print(f"状态空间: {self.n_observations}, 动作空间: {self.n_actions}")
    
    def select_action(self, state, training=True):
        """选择动作（ε-greedy策略）"""
        if training and (self.steps_done < self.config.WARMUP_STEPS or 
                         np.random.rand() < self.epsilon):
            # 探索：随机选择动作
            action = self.env.action_space.sample()
            return torch.tensor([[action]], dtype=torch.long, device=self.config.DEVICE)
        else:
            # 利用：选择Q值最大的动作
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=self.config.DEVICE).unsqueeze(0)
                return self.policy_net(state_tensor).max(1).indices.view(1, 1)
    
    def optimize_model(self):
        """优化模型"""
        if len(self.memory) < self.config.BATCH_SIZE:
            return 0.0
        
        # 从经验池采样
        transitions = self.memory.sample(self.config.BATCH_SIZE)
        batch = Transition(*zip(*transitions))
        
        # 转换为张量
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)
        next_state_batch = torch.cat(batch.next_state)
        done_batch = torch.tensor(batch.done, dtype=torch.bool, device=self.config.DEVICE)
        
        # 计算当前Q值
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)
        
        # 计算目标Q值
        with torch.no_grad():
            # 使用目标网络计算下一状态的最大Q值
            next_state_values = self.target_net(next_state_batch).max(1)[0]
            # 如果回合结束，则没有下一状态的值
            next_state_values[done_batch] = 0.0
            expected_state_action_values = reward_batch + self.config.GAMMA * next_state_values
        
        # 计算损失
        loss = self.criterion(state_action_values, expected_state_action_values.unsqueeze(1))
        
        # 优化模型
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪（使用值裁剪，这是成功的关键）
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """软更新目标网络"""
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(
                self.config.TAU * policy_param.data + (1 - self.config.TAU) * target_param.data
            )
    
    def train_episode(self, episode_idx, max_steps=1000, render=False):
        """训练一个回合"""
        state, _ = self.env.reset()
        state = torch.tensor(state, dtype=torch.float32, device=self.config.DEVICE).unsqueeze(0)
        
        total_reward = 0
        episode_loss = 0
        update_count = 0
        
        for t in range(max_steps):
            # 选择动作
            action = self.select_action(state.cpu().numpy().squeeze())
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = self.env.step(action.item())
            done = terminated or truncated
            
            # 转换奖励和状态
            reward_tensor = torch.tensor([reward], device=self.config.DEVICE)
            next_state_tensor = torch.tensor(
                next_state, dtype=torch.float32, device=self.config.DEVICE
            ).unsqueeze(0)
            
            # 存储经验
            self.memory.push(state, action, next_state_tensor, reward_tensor, done)
            
            # 状态转移
            state = next_state_tensor
            total_reward += reward
            
            # 优化模型
            if len(self.memory) >= self.config.BATCH_SIZE:
                loss = self.optimize_model()
                if loss > 0:
                    episode_loss += loss
                    update_count += 1
                
                # 更新目标网络
                self.update_target_network()
            
            self.steps_done += 1
            
            if render and episode_idx % 10 == 0:  # 每10轮渲染一次
                self.env.render()
            
            if done:
                break
        
        # 计算平均损失
        avg_loss = episode_loss / max(update_count, 1)
        
        # 记录本回合数据
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(t + 1)
        self.losses.append(avg_loss)
        self.epsilons.append(self.epsilon)
        
        # 衰减探索率
        self.epsilon = max(self.config.EPSILON_MIN, self.epsilon * self.config.EPSILON_DECAY)
        
        return total_reward, avg_loss, t + 1
    
    def train(self, episodes=None, save_best=True, render_freq=10):
        """训练主函数"""
        if episodes is None:
            episodes = self.config.EPISODES
        
        print(f"开始训练，总轮数: {episodes}")
        print(f"模型将保存到: {self.config.model_path}")
        
        best_avg_reward = -np.inf
        best_model_path = None
        
        for episode in range(episodes):
            # 每10轮渲染一次
            render = (episode % render_freq == 0)
            
            # 训练一个回合
            total_reward, avg_loss, steps = self.train_episode(
                episode, max_steps=1000, render=render
            )
            
            # 定期输出训练信息
            if (episode + 1) % 10 == 0:
                avg_reward_10 = np.mean(self.episode_rewards[-10:])
                print(f"轮次 {episode+1:4d}/{episodes} | "
                      f"奖励: {total_reward:7.2f} | "
                      f"10轮平均: {avg_reward_10:6.2f} | "
                      f"损失: {avg_loss:.4f} | "
                      f"探索率: {self.epsilon:.3f}")
            
            # 保存最佳模型
            if (episode + 1) >= 100 and save_best:
                avg_recent = np.mean(self.episode_rewards[-100:])
                if avg_recent > best_avg_reward:
                    best_avg_reward = avg_recent
                    best_model_path = os.path.join(
                        self.config.MODEL_DIR, 
                        f"dqn_best_{self.config.timestamp}.pth"
                    )
                    torch.save(self.policy_net.state_dict(), best_model_path)
                    print(f"✓ 新的最佳模型！100轮平均: {best_avg_reward:.2f}")
            
            # 定期保存检查点
            if (episode + 1) % self.config.SAVE_FREQ == 0:
                checkpoint_path = os.path.join(
                    self.config.MODEL_DIR,
                    f"dqn_checkpoint_{episode+1}_{self.config.timestamp}.pth"
                )
                torch.save(self.policy_net.state_dict(), checkpoint_path)
            
            # 提前停止条件
            if len(self.episode_rewards) >= 100 and np.mean(self.episode_rewards[-100:]) >= 200:
                print(f"\n🎉 训练完成！连续100轮平均奖励达到200+")
                break
        
        # 保存最终模型
        torch.save(self.policy_net.state_dict(), self.config.model_path)
        print(f"\n✅ 训练完成！最终模型保存到: {self.config.model_path}")
        
        if best_model_path:
            print(f"🏆 最佳模型保存到: {best_model_path} (100轮平均奖励: {best_avg_reward:.2f})")
        
        self.env.close()
        return best_model_path if best_model_path else self.config.model_path
    
    def plot_training_curves(self, save_path=None):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        episodes = np.arange(1, len(self.episode_rewards) + 1)
        
        # 1. 奖励曲线
        axes[0, 0].plot(episodes, self.episode_rewards, alpha=0.6, label='单轮奖励')
        if len(self.episode_rewards) >= 10:
            moving_avg_10 = np.convolve(self.episode_rewards, np.ones(10)/10, mode='valid')
            axes[0, 0].plot(range(10, len(self.episode_rewards)+1), moving_avg_10, 
                          label='10轮移动平均', linewidth=2, color='red')
        if len(self.episode_rewards) >= 100:
            moving_avg_100 = np.convolve(self.episode_rewards, np.ones(100)/100, mode='valid')
            axes[0, 0].plot(range(100, len(self.episode_rewards)+1), moving_avg_100, 
                          label='100轮移动平均', linewidth=2, color='orange')
        axes[0, 0].axhline(y=200, color='green', linestyle='--', alpha=0.5, label='目标线(200)')
        axes[0, 0].set_xlabel('训练轮次')
        axes[0, 0].set_ylabel('奖励')
        axes[0, 0].set_title('训练奖励曲线')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 损失曲线
        if self.losses:
            axes[0, 1].plot(episodes, self.losses, alpha=0.6, color='orange')
            axes[0, 1].set_xlabel('训练轮次')
        axes[0, 1].set_ylabel('损失')
        axes[0, 1].set_title('训练损失曲线')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 探索率衰减
        axes[0, 2].plot(episodes, self.epsilons, color='purple')
        axes[0, 2].set_xlabel('训练轮次')
        axes[0, 2].set_ylabel('探索率(ε)')
        axes[0, 2].set_title('探索率衰减曲线')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 回合长度
        axes[1, 0].plot(episodes, self.episode_lengths, alpha=0.6, color='green')
        axes[1, 0].set_xlabel('训练轮次')
        axes[1, 0].set_ylabel('回合长度')
        axes[1, 0].set_title('回合长度变化')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 奖励分布直方图
        axes[1, 1].hist(self.episode_rewards, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(x=np.mean(self.episode_rewards), color='red', 
                          linestyle='--', label=f'平均值: {np.mean(self.episode_rewards):.1f}')
        axes[1, 1].set_xlabel('奖励')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].set_title('奖励分布直方图')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. 累积奖励
        cumulative_rewards = np.cumsum(self.episode_rewards)
        axes[1, 2].plot(episodes, cumulative_rewards, color='brown')
        axes[1, 2].set_xlabel('训练轮次')
        axes[1, 2].set_ylabel('累积奖励')
        axes[1, 2].set_title('累积奖励曲线')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.suptitle(f'LunarLander DQN 训练曲线 (最终100轮平均: {np.mean(self.episode_rewards[-100:]):.1f})', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📈 训练曲线已保存到: {save_path}")
        
        plt.show()
    
    def load_model(self, model_path):
        """加载预训练模型"""
        if os.path.exists(model_path):
            self.policy_net.load_state_dict(torch.load(model_path, map_location=self.config.DEVICE))
            self.target_net.load_state_dict(self.policy_net.state_dict())
            print(f"✅ 模型加载成功: {model_path}")
            return True
        else:
            print(f"❌ 模型文件不存在: {model_path}")
            return False
    
    def test(self, model_path=None, episodes=5, render=True):
        """测试模型"""
        if model_path:
            success = self.load_model(model_path)
            if not success:
                return
        
        # 创建测试环境（开启渲染）
        test_env = gym.make(self.config.ENV_NAME, render_mode="human" if render else None)
        
        test_rewards = []
        
        print(f"\n🔬 开始测试 ({episodes} 轮)...")
        
        for episode in range(episodes):
            state, _ = test_env.reset()
            total_reward = 0
            steps = 0
            
            for _ in range(1000):  # 最多1000步
                with torch.no_grad():
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=self.config.DEVICE).unsqueeze(0)
                    action = self.policy_net(state_tensor).max(1).indices.item()
                
                state, reward, terminated, truncated, _ = test_env.step(action)
                total_reward += reward
                steps += 1
                
                if render:
                    test_env.render()
                
                if terminated or truncated:
                    break
            
            test_rewards.append(total_reward)
            print(f"测试轮次 {episode+1}: 奖励 = {total_reward:7.2f}, 步数 = {steps}")
            
            # 判断着陆结果
            if total_reward > 200:
                result = "完美着陆 🎉"
            elif total_reward > 100:
                result = "良好着陆 👍"
            elif total_reward > 0:
                result = "安全着陆 ✅"
            elif total_reward > -100:
                result = "坠毁但可接受 ⚠️"
            else:
                result = "严重坠毁 💥"
            
            print(f"  结果: {result}")
        
        test_env.close()
        
        avg_reward = np.mean(test_rewards)
        print(f"\n📊 测试结果: 平均奖励 = {avg_reward:.2f}")
        print(f"最高奖励: {max(test_rewards):.2f}, 最低奖励: {min(test_rewards):.2f}")
        
        if avg_reward > 200:
            print("✨ 模型表现优秀！")
        elif avg_reward > 100:
            print("👍 模型表现良好！")
        elif avg_reward > 0:
            print("✅ 模型表现合格。")
        else:
            print("⚠️ 模型需要进一步训练。")

# -------------------------- 主程序 --------------------------
def main():
    parser = argparse.ArgumentParser(description='LunarLander DQN 训练与测试')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'both'],
                       help='运行模式: train(训练), test(测试), both(先训练后测试)')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='训练轮数 (默认: 1000)')
    parser.add_argument('--model', type=str, default=None,
                       help='要加载的模型路径 (测试模式下必填)')
    parser.add_argument('--no-render', action='store_true',
                       help='测试时不渲染')
    parser.add_argument('--plot-only', action='store_true',
                       help='仅绘制已有训练数据曲线')
    
    args = parser.parse_args()
    
    # 初始化配置
    config = Config()
    
    if args.plot_only:
        # 仅绘制曲线模式（需要先训练）
        print("仅绘制训练曲线功能需要先进行训练")
        return
    
    if args.mode in ['train', 'both']:
        print("=" * 60)
        print("🚀 开始 LunarLander DQN 训练")
        print("=" * 60)
        
        # 创建智能体并训练
        agent = DQNAgent(config)
        
        # 如果指定了预训练模型，加载它
        if args.model and os.path.exists(args.model):
            agent.load_model(args.model)
        
        # 开始训练
        trained_model_path = agent.train(episodes=args.episodes)
        
        # 绘制训练曲线
        plot_path = f"training_curves_{config.timestamp}.png"
        agent.plot_training_curves(save_path=plot_path)
        
        # 保存训练数据
        data_path = f"training_data_{config.timestamp}.npz"
        np.savez(data_path,
                rewards=agent.episode_rewards,
                lengths=agent.episode_lengths,
                losses=agent.losses,
                epsilons=agent.epsilons)
        print(f"📊 训练数据已保存到: {data_path}")
    
    if args.mode in ['test', 'both']:
        print("\n" + "=" * 60)
        print("🧪 开始 LunarLander DQN 测试")
        print("=" * 60)
        
        # 创建智能体
        agent = DQNAgent(config)
        
        # 确定要测试的模型路径
        if args.model:
            model_to_test = args.model
        elif args.mode == 'both':
            model_to_test = trained_model_path
        else:
            print("❌ 测试模式需要指定模型路径 (--model)")
            return
        
        # 开始测试
        agent.test(model_path=model_to_test, 
                  episodes=5, 
                  render=not args.no_render)

if __name__ == "__main__":
    main()