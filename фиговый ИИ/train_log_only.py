from snake_game import SnakeGame
from agent import DQNAgent
import numpy as np
import time
from datetime import datetime
import random
import torch

LOG_FILE = "training_log_500.txt"

def log(msg):
    timestamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

def train():
    # Случайный seed для уникальной сети каждый раз
    seed = random.randint(0, 1000000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    with open(LOG_FILE, "w") as f:
        f.write(f"=== ТРЕНИРОВКА ЗМЕЙКИ (500 эпизодов) ===\n")
        f.write(f"Начало: {datetime.now()}\n")
        f.write(f"Seed: {seed} (уникальная нейронка)\n")
        f.write(f"Цели по яблокам: 1 -> 3 -> 5 -> 10 -> 20 -> 35 -> 50\n\n")
    
    game = SnakeGame(speed=2000)  # Очень быстро, без окон
    agent = DQNAgent()
    
    stages = [
        (10, "1 apple"),
        (25, "3 apples"),
        (50, "5 apples"),
        (100, "10 apples"),
        (200, "20 apples"),
        (350, "35 apples"),
        (500, "50 apples"),
    ]
    
    episodes = 500
    scores = []
    best_score = 0
    apples_eaten_total = 0
    current_stage = 0
    stage_label = stages[current_stage][1]
    start_time = time.time()
    
    for episode in range(episodes):
        while current_stage < len(stages) and episode + 1 > stages[current_stage][0]:
            current_stage += 1
            if current_stage < len(stages):
                stage_label = stages[current_stage][1]
                log(f"\n--- ЭТАП {current_stage}: цель {stage_label} ---\n")
        
        state = game.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.get_action(state)
            next_state, reward, done = game.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            agent.train()
        
        scores.append(game.score)
        apples_eaten_total += game.score
        avg50 = np.mean(scores[-50:]) if len(scores) >= 50 else np.mean(scores)
        avg100 = np.mean(scores[-100:]) if len(scores) >= 100 else np.mean(scores)
        
        if game.score > best_score:
            best_score = game.score
            agent.save("snake_best_500.pth")
            if game.score >= 10:
                log(f"🏆 НОВЫЙ РЕКОРД: {best_score} яблок! (эпизод {episode+1})")
        
        # Каждые 10 эпизодов — статус
        if (episode + 1) % 10 == 0:
            elapsed = time.time() - start_time
            log(f"Эп {episode+1:4d} | Счёт: {game.score:3d} | Avg50: {avg50:5.1f} | Avg100: {avg100:5.1f} | Рекорд: {best_score:3d} | Всего яблок: {apples_eaten_total:4d} | Eps: {agent.epsilon:.3f} | Время: {elapsed:.0f}с")
        
        # Каждые 100 эпизодов — подробный лог
        if (episode + 1) % 100 == 0:
            elapsed = time.time() - start_time
            log(f"\n{'='*60}")
            log(f"ОТЧЁТ: {episode+1} эпизодов")
            log(f"Среднее за 50: {avg50:.1f} | Среднее за 100: {avg100:.1f}")
            log(f"Рекорд: {best_score} | Всего съедено яблок: {apples_eaten_total}")
            log(f"Epsilon: {agent.epsilon:.4f} | Время: {elapsed:.0f} сек")
            log(f"{'='*60}\n")
    
    elapsed = time.time() - start_time
    log(f"\n{'='*60}")
    log(f"ТРЕНИРОВКА ЗАВЕРШЕНА!")
    log(f"Эпизодов: {episodes} | Рекорд: {best_score} яблок")
    log(f"Всего яблок: {apples_eaten_total} | Среднее: {np.mean(scores):.1f}")
    log(f"Время: {elapsed:.0f} сек ({elapsed/60:.1f} мин)")
    log(f"Seed: {seed}")
    log(f"{'='*60}\n")
    
    agent.save("snake_final_500.pth")
    game.close()
    log(f"Лог: {LOG_FILE}")
    log(f"Модели: snake_best_500.pth, snake_final_500.pth")

if __name__ == "__main__":
    train()
