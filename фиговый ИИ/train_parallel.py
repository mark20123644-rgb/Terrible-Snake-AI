from snake_game_fast import SnakeGameFast
from agent import DQNAgent
import numpy as np
import time
from datetime import datetime
import random
import torch
import os

def train_one(episodes, run_num, total, date_folder):
    seed = random.randint(0, 1000000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    run_folder = os.path.join(date_folder, f"run_{run_num}")
    os.makedirs(run_folder, exist_ok=True)
    log_file = os.path.join(run_folder, f"log_seed{seed}.txt")
    model_file = os.path.join(run_folder, f"model_seed{seed}.pth")
    
    with open(log_file, "w") as lf:
        lf.write(f"Seed: {seed}\n")
    
    game = SnakeGameFast()
    agent = DQNAgent()
    
    scores = []
    best = 0
    total_apples = 0
    t0 = time.time()
    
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
    
    elapsed = time.time() - t0
    avg = np.mean(scores)
    agent.save(model_file)
    
    with open(log_file, "a") as lf:
        lf.write(f"Рекорд: {best} | Сред: {avg:.1f} | Яблок: {total_apples} | {elapsed:.1f}с\n")
    
    return (run_num, seed, best, avg, total_apples, elapsed)

def main():
    print("=" * 50)
    print("ТРЕНИРОВКА ЗМЕЕК (быстрый режим)")
    print("=" * 50)
    
    episodes = int(input("Эпизодов на нейронку: "))
    total = int(input("Всего нейронок: "))
    
    date_folder = os.path.join("logs", datetime.now().strftime("%Y-%m-%d_%H-%M"))
    os.makedirs(date_folder, exist_ok=True)
    print(f"\nПапка: {date_folder}/\n")
    
    results = []
    t0 = time.time()
    
    for i in range(1, total + 1):
        print(f"[{i}/{total}] Обучение нейронки {i}...", end=" ", flush=True)
        res = train_one(episodes, i, total, date_folder)
        results.append(res)
        print(f"Рекорд: {res[2]} | Сред: {res[3]:.1f} | {res[5]:.1f}с")
    
    total_time = time.time() - t0
    
    print("\n" + "=" * 50)
    print(f"РЕЗУЛЬТАТЫ: {total} нейронок по {episodes} эп.")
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
