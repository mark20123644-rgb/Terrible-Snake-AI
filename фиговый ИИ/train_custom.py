from snake_game import SnakeGame
from agent import DQNAgent
import numpy as np
import time
from datetime import datetime
import random
import torch
import os

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

def train_one(episodes, run_number, total_runs):
    """Обучает одну нейронку и возвращает статистику"""
    seed = random.randint(0, 1000000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    log_file = os.path.join(LOG_DIR, f"run_{run_number}_{datetime.now().strftime('%H-%M-%S')}_seed{seed}.txt")
    
    def log(msg):
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {msg}"
        print(f"[Запуск {run_number}/{total_runs}] {line}")
        with open(log_file, "a") as f:
            f.write(line + "\n")
    
    log(f"=== Запуск {run_number}/{total_runs} ===")
    log(f"Эпизодов: {episodes}")
    log(f"Seed: {seed}")
    log(f"Начало: {datetime.now()}\n")
    
    game = SnakeGame(speed=2000)
    agent = DQNAgent()
    
    scores = []
    best_score = 0
    apples_total = 0
    start_time = time.time()
    
    for episode in range(episodes):
        state = game.reset()
        done = False
        while not done:
            action = agent.get_action(state)
            next_state, reward, done = game.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            agent.train()
        
        scores.append(game.score)
        apples_total += game.score
        
        if game.score > best_score:
            best_score = game.score
            if best_score >= 10:
                log(f"🏆 Новый рекорд: {best_score} яблок! (эп {episode+1})")
        
        # Прогресс каждые 10%
        if (episode + 1) % max(1, episodes // 10) == 0:
            elapsed = time.time() - start_time
            avg = np.mean(scores[-50:]) if len(scores) >= 50 else np.mean(scores)
            log(f"Эп {episode+1:5d}/{episodes} | Среднее: {avg:5.1f} | Рекорд: {best_score:3d} | Яблок: {apples_total:5d} | {elapsed:.0f}с")
    
    elapsed = time.time() - start_time
    avg_all = np.mean(scores)
    
    log(f"\n=== РЕЗУЛЬТАТЫ запуска {run_number} ===")
    log(f"Эпизодов: {episodes}")
    log(f"Рекорд: {best_score} яблок")
    log(f"Среднее: {avg_all:.1f} яблок")
    log(f"Всего яблок: {apples_total}")
    log(f"Время: {elapsed:.0f} сек ({elapsed/60:.1f} мин)")
    log(f"Seed: {seed}")
    log(f"Лог: {log_file}\n")
    
    game.close()
    
    return {
        "seed": seed,
        "best": best_score,
        "avg": avg_all,
        "total_apples": apples_total,
        "time": elapsed,
        "log_file": log_file
    }

def main():
    print("=" * 50)
    print("ТРЕНИРОВКА ЗМЕЙКИ — НАСТРАИВАЕМЫЙ ЗАПУСК")
    print("=" * 50)
    
    # Ввод параметров
    while True:
        try:
            episodes = int(input("Сколько эпизодов? (например: 100, 500, 1000): "))
            if episodes > 0:
                break
            print("Введи положительное число!")
        except:
            print("Введи число!")
    
    while True:
        try:
            runs = int(input("Сколько нейронок обучить? (например: 1, 3, 5, 10): "))
            if runs > 0:
                break
            print("Введи положительное число!")
        except:
            print("Введи число!")
    
    print(f"\nЗапускаю {runs} нейронок по {episodes} эпизодов каждая...")
    print(f"Логи в папке: {LOG_DIR}/\n")
    
    all_results = []
    total_start = time.time()
    
    for run in range(1, runs + 1):
        result = train_one(episodes, run, runs)
        all_results.append(result)
    
    total_time = time.time() - total_start
    
    # Итоговая сводка
    print("\n" + "=" * 50)
    print("ИТОГОВАЯ СВОДКА")
    print("=" * 50)
    print(f"{'Запуск':<8} {'Seed':<8} {'Рекорд':<8} {'Среднее':<8} {'Яблок':<8} {'Время'}")
    print("-" * 50)
    
    for i, r in enumerate(all_results):
        print(f"{i+1:<8} {r['seed']:<8} {r['best']:<8} {r['avg']:<8.1f} {r['total_apples']:<8} {r['time']:.0f}с")
    
    print("-" * 50)
    bests = [r['best'] for r in all_results]
    avgs = [r['avg'] for r in all_results]
    print(f"Лучший рекорд: {max(bests)}")
    print(f"Лучшее среднее: {max(avgs):.1f}")
    print(f"Общее время: {total_time:.0f} сек ({total_time/60:.1f} мин)")
    print(f"Логи: {LOG_DIR}/")
    
    # Сохраняем сводку
    summary_file = os.path.join(LOG_DIR, f"summary_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt")
    with open(summary_file, "w") as f:
        f.write(f"Сводка: {runs} нейронок по {episodes} эпизодов\n")
        f.write(f"{'Запуск':<8} {'Seed':<8} {'Рекорд':<8} {'Среднее':<8} {'Яблок':<8} {'Время'}\n")
        for i, r in enumerate(all_results):
            f.write(f"{i+1:<8} {r['seed']:<8} {r['best']:<8} {r['avg']:<8.1f} {r['total_apples']:<8} {r['time']:.0f}с\n")
        f.write(f"\nЛучший рекорд: {max(bests)}\n")
        f.write(f"Лучшее среднее: {max(avgs):.1f}\n")
    print(f"Сводка: {summary_file}")

if __name__ == "__main__":
    main()
