from snake_game import SnakeGame
from agent import DQNAgent
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

def train():
    game = SnakeGame(speed=500)  # Быстрая симуляция без графики (но render не вызываем)
    agent = DQNAgent()
    
    episodes = 1000
    scores = []
    avg_scores = []
    best_score = 0
    
    for episode in range(episodes):
        state = game.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.get_action(state)
            next_state, reward, done = game.step(action)
            
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            loss = agent.train()
        
        scores.append(total_reward)
        avg_score = np.mean(scores[-100:])
        avg_scores.append(avg_score)
        
        if total_reward > best_score:
            best_score = total_reward
            agent.save("snake_best.pth")
        
        print(f"Эпизод {episode:4d} | Счёт: {game.score:3d} | "
              f"Total reward: {total_reward:6.1f} | "
              f"Avg: {avg_score:6.1f} | "
              f"Epsilon: {agent.epsilon:.3f}")
        
        # Ранний стоп: если средний счёт за 100 эпизодов > 50
        if avg_score > 50:
            print(f"\n🎉 Обучение завершено! Средний счёт {avg_score:.1f}")
            break
    
    agent.save("snake_final.pth")
    
    # График обучения
    plt.figure(figsize=(12, 6))
    plt.plot(scores, alpha=0.3, label='Score')
    plt.plot(avg_scores, label='Avg (100 episodes)')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.legend()
    plt.title('Snake DQN Training')
    plt.savefig('training_plot.png')
    plt.show()
    
    game.close()

if __name__ == "__main__":
    train()
