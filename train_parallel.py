from snake_game_fast import SnakeGameFast
from agent import DQNAgent, SnakeNet
import numpy as np
import time
from datetime import datetime
import random
import torch
import os

def train_one(episodes, run_num, total, date_folder, hidden, lr, gamma, eps_decay, label):
    seed = random.randint(0, 1000000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    run_folder = os.path.join(date_folder, f"run_{run_num}")
    os.makedirs(run_folder, exist_ok=True)
    log_file = os.path.join(run_folder, f"log_seed{seed}_{label}.txt")
    
    # Базовое имя модели (без номера эпизода и рекорда)
    model_base = os.path.join(run_folder, f"model_seed{seed}_{label}")
    
    with open(log_file, "w") as lf:
        lf.write(f"Seed: {seed} | Режим: {label} | Нейронов: {hidden} | Эпизодов: {episodes}\n")
    
    game = SnakeGameFast()
    agent = DQNAgent(lr=lr, gamma=gamma, epsilon_decay=eps_decay)
    agent.policy_net = SnakeNet(hidden_size=hidden).to(agent.device)
    agent.target_net = SnakeNet(hidden_size=hidden).to(agent.device)
    agent.target_net.load_state_dict(agent.policy_net.state_dict())
    agent.optimizer = torch.optim.Adam(agent.policy_net.parameters(), lr=lr)
    
    scores = []
    best = 0
    total_apples = 0
    t0 = time.time()
    current_model_file = None
    
    for ep in range(episodes):
        state = game.reset()
        done = False
        while not done:
            action = agent.get_action(state)
            next_state, reward, done = game.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            agent.train()
        
        scores.append(game.score)
        total_apples += game.score
        
        if game.score > best:
            best = game.score
            # Удаляем старый файл модели, если он существует
            if current_model_file and os.path.exists(current_model_file):
                os.remove(current_model_file)
            # Сохраняем модель с номером эпизода и рекордом
            current_model_file = f"{model_base}_{ep+1}_{best}.pth"
            agent.save(current_model_file)
            with open(log_file, "a") as lf:
                lf.write(f"🏆 Новый рекорд: {best} (эп {ep+1})\n")
        
        if (ep + 1) % 100 == 0 or ep == episodes - 1:
            elapsed = time.time() - t0
            avg = np.mean(scores) if scores else 0
            print(f"[{run_num}/{total}] Эп {ep+1}/{episodes} | Рекорд: {best} | Сред: {avg:.1f} | {elapsed:.0f}с", flush=True)
    
    elapsed = time.time() - t0
    avg = np.mean(scores)
    
    # Если не было рекордов — сохраняем с 0 эпизодов и 0 яблок
    if current_model_file is None:
        current_model_file = f"{model_base}_0_0.pth"
        agent.save(current_model_file)
        with open(log_file, "a") as lf:
            lf.write(f"⚠️ Рекордов не было, сохранена модель с 0 эпизодов, 0 яблок\n")
    else:
        # Перезаписываем модель в конце (финальная)
        agent.save(current_model_file)
        with open(log_file, "a") as lf:
            lf.write(f"✅ Финальная модель сохранена: {current_model_file}\n")
    
    with open(log_file, "a") as lf:
        lf.write(f"Рекорд: {best} | Сред: {avg:.1f} | Яблок: {total_apples} | {elapsed:.1f}с\n")
    
    return (run_num, seed, best, avg, total_apples, elapsed)

def main():
    print("=" * 50)
    print("ТРЕНИРОВКА ЗМЕЕК (быстрый режим)")
    print("=" * 50)
    print("Режимы:")
    print("  1 - Сильный ИИ (256 нейронов, долго)")
    print("  2 - Слабый ИИ (32 нейрона, быстро)")
    print("  3 - Обычный (128 нейронов)")
    mode = input("Режим (1/2/3): ").strip()
    
    if mode == "1":
        hidden = 256
        lr = 0.0003
        gamma = 0.99
        eps_decay = 0.999
        label = "СИЛЬНЫЙ"
    elif mode == "2":
        hidden = 32
        lr = 0.002
        gamma = 0.9
        eps_decay = 0.99
        label = "СЛАБЫЙ"
    else:
        hidden = 128
        lr = 0.001
        gamma = 0.95
        eps_decay = 0.997
        label = "ОБЫЧНЫЙ"
    
    episodes = int(input("Эпизодов на нейронку: "))
    total = int(input("Всего нейронок: "))
    
    date_folder = os.path.join("logs", datetime.now().strftime("%Y-%m-%d_%H-%M"))
    os.makedirs(date_folder, exist_ok=True)
    print(f"\n📁 Папка: {date_folder}/")
    print(f"🧠 Режим: {label} | Нейронов: {hidden} | Эпизодов: {episodes} | Агентов: {total}\n")
    
    results = []
    t0 = time.time()
    
    for i in range(1, total + 1):
        print(f"\n🔄 [{i}/{total}] Запуск агента {i}...")
        res = train_one(episodes, i, total, date_folder, hidden, lr, gamma, eps_decay, label)
        results.append(res)
        print(f"✅ Агент {i} готов | Рекорд: {res[2]} | Сред: {res[3]:.1f} | Время: {res[5]:.0f}с")
    
    total_time = time.time() - t0
    
    print("\n" + "=" * 50)
    print(f"РЕЗУЛЬТАТЫ: {total} агентов по {episodes} эп. (режим: {label})")
    print("=" * 50)
    print(f"{'№':<5} {'Seed':<9} {'Рекорд':<8} {'Сред':<8} {'Яблок':<8} {'Время'}")
    print("-" * 50)
    for r in results:
        print(f"{r[0]:<5} {r[1]:<9} {r[2]:<8} {r[3]:<8.1f} {r[4]:<8} {r[5]:.0f}с")
    
    bests = [r[2] for r in results]
    avgs = [r[3] for r in results]
    print("-" * 50)
    print(f"🏆 Рекорд: {max(bests)} | 📊 Среднее: {max(avgs):.1f}")
    print(f"⏱ Общее время: {total_time:.0f}с ({total_time/60:.1f} мин)")
    print(f"📁 {date_folder}/")

if __name__ == "__main__":
    main()
