from snake_game import SnakeGame
from agent import DQNAgent
import time
import pygame
import os

def find_all_models():
    """Находит все модели в logs/ и в корне"""
    models = []
    
    # Ищем в logs/
    if os.path.exists("logs"):
        for root, dirs, files in os.walk("logs"):
            for file in files:
                if file.endswith(".pth"):
                    path = os.path.join(root, file)
                    # Извлекаем seed из имени файла
                    seed = ""
                    if "seed" in file:
                        seed = file.split("seed")[1].split(".")[0].split("_")[0]
                    run = ""
                    if "run_" in root:
                        run = root.split("run_")[1].split("/")[0].split("\\")[0]
                    models.append({
                        "path": path,
                        "seed": seed,
                        "run": run,
                        "folder": os.path.basename(root) if run else "",
                    })
    
    # Ищем в корне
    for f in ["snake_best.pth", "snake_final.pth", "snake_best_500.pth", "snake_final_500.pth"]:
        if os.path.exists(f):
            models.append({
                "path": f,
                "seed": "?",
                "run": "",
                "folder": "корень",
            })
    
    return models

def play():
    models = find_all_models()
    
    if not models:
        print("Модели не найдены! Сначала обучи нейронку.")
        return
    
    print("=" * 50)
    print(f"Найдено моделей: {len(models)}")
    print("=" * 50)
    
    # Группируем по папкам
    folders = {}
    for m in models:
        folder = m["folder"] if m["folder"] else "корень"
        if folder not in folders:
            folders[folder] = []
        folders[folder].append(m)
    
    # Показываем все модели
    all_models = []
    for folder, items in folders.items():
        print(f"\n📁 {folder}:")
        for i, m in enumerate(items):
            idx = len(all_models) + 1
            seed_str = f"seed={m['seed']}" if m['seed'] and m['seed'] != '?' else ""
            run_str = f"запуск {m['run']}" if m['run'] else ""
            info = ", ".join(filter(None, [seed_str, run_str]))
            print(f"  [{idx}] {m['path']} ({info})")
            all_models.append(m)
    
    print("\n" + "=" * 50)
    
    while True:
        try:
            choice = input(f"Выбери номер (1-{len(all_models)}) или Enter для выхода: ")
            if choice == "":
                return
            idx = int(choice) - 1
            if 0 <= idx < len(all_models):
                break
            print(f"Введи число от 1 до {len(all_models)}!")
        except:
            print("Введи число!")
    
    chosen = all_models[idx]
    print(f"\nЗагружаю: {chosen['path']}")
    
    game = SnakeGame(speed=8)
    agent = DQNAgent(epsilon=0)
    
    if agent.load(chosen['path']):
        print("Модель загружена!")
        print(f"Seed: {chosen['seed'] if chosen['seed'] else 'неизвестен'}")
        print("Закрой окно для выхода.\n")
        
        running = True
        state = game.reset()
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            
            action = agent.get_action(state, training=False)
            state, reward, done = game.step(action)
            game.render()
            
            if done:
                print(f"Игра окончена. Яблок: {game.score}")
                time.sleep(2)
                state = game.reset()
    else:
        print("Ошибка загрузки модели!")
    
    game.close()

if __name__ == "__main__":
    play()
