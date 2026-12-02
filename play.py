import os
import pygame
import torch
import numpy as np
import re
from agent import DQNAgent, SnakeNet
from snake_game import SnakeGame
from PIL import Image

def format_date(date_str):
    try:
        parts = date_str.split('_')
        if len(parts) == 2:
            date_part = parts[0]
            time_part = parts[1]
            year = date_part[2:4]
            month_day = date_part[5:]
            time = time_part.replace('-', ':')
            return f"{year}-{month_day} {time}"
        elif len(parts) == 1:
            year = date_str[2:4]
            month_day = date_str[5:]
            return f"{year}-{month_day}"
        else:
            return date_str[:14]
    except:
        return date_str[:14]

def get_models():
    models = []
    logs_dir = "logs"
    if not os.path.exists(logs_dir):
        return models
    
    for root, dirs, files in os.walk(logs_dir):
        for file in files:
            if not file.endswith('.pth'):
                continue
                
            model_path = os.path.join(root, file)
            folder = os.path.basename(root)
            
            display_name = folder
            run_num = None
            
            if folder.startswith("run_"):
                run_num = folder.replace("run_", "")
                parent = os.path.basename(os.path.dirname(root))
                parent_fmt = format_date(parent)
                display_name = f"{parent_fmt}({run_num})"
            else:
                display_name = format_date(folder)
            
            name_parts = file.replace('.pth', '').split('_')
            
            seed = "unknown"
            label = "unknown"
            episodes = None
            best_score = 0
            hidden = 128
            
            offset = 0
            if name_parts[0] == 'best' and name_parts[1] == 'model':
                offset = 2
            elif name_parts[0] == 'model':
                offset = 1
            
            if len(name_parts) >= offset + 3:
                for part in name_parts:
                    if part.startswith('seed'):
                        seed = part.replace('seed', '')
                        break
                if offset + 1 < len(name_parts):
                    label = name_parts[offset + 1]
                try:
                    if len(name_parts) >= offset + 3:
                        episodes = int(name_parts[-2])
                        best_score = int(name_parts[-1])
                    else:
                        episodes = int(name_parts[-1])
                except:
                    pass
            
            txt_files = [f for f in os.listdir(root) if f.endswith('.txt')] if os.path.exists(root) else []
            for txt in txt_files:
                try:
                    with open(os.path.join(root, txt), 'r') as f:
                        content = f.read()
                        hmatch = re.search(r'Нейронов:\s*(\d+)', content)
                        if hmatch:
                            hidden = int(hmatch.group(1))
                        if best_score == 0:
                            match = re.search(r'Рекорд:\s*(\d+)', content)
                            if not match:
                                match = re.search(r'🏆\s*(\d+)\s*яблок', content)
                            if match:
                                best_score = int(match.group(1))
                except:
                    pass
            
            models.append({
                'display': display_name,
                'path': model_path,
                'seed': seed,
                'label': label,
                'hidden': hidden,
                'best_score': best_score,
                'episodes': episodes
            })
    
    models.sort(key=lambda x: x['best_score'])
    return models

def play_model(model_info):
    pygame.init()
    game = SnakeGame(start_size=15, max_size=200, speed=10)
    
    # Формируем информацию для отображения на экране
    seed = model_info['seed']
    label = model_info['label']
    best = model_info['best_score']
    episodes = model_info['episodes'] if model_info['episodes'] is not None else "?"
    
    # Устанавливаем заголовок окна
    pygame.display.set_caption(f"Snake AI | {seed} {label} | Рекорд: {best} | Эп: {episodes}")
    
    # Передаём информацию в игру для отображения на экране
    game.set_labels("ПРОСМОТР", f"{seed} {label} | Рекорд: {best} | Эп: {episodes}")
    
    clock = pygame.time.Clock()
    
    agent = DQNAgent()
    hidden = model_info['hidden']
    agent.policy_net = SnakeNet(hidden_size=hidden).to(agent.device)
    if not agent.load(model_info['path']):
        print("Ошибка загрузки модели!")
        return
    
    running = True
    game_num = 1
    while running:
        s = game.reset()
        d = False
        frames = []
        while not d:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                    d = True
                    break
            if not running:
                break
            a = agent.get_action(s, training=False)
            s, _, d = game.step(a)
            
            cell = game.cell_size
            head_x, head_y = game.snake[0]
            view_w, view_h = 800 // cell, 600 // cell
            cam_x = max(0, min(head_x - view_w//2, game.grid_width - view_w))
            cam_y = max(0, min(head_y - view_h//2, game.grid_height - view_h))
            game.screen.fill((0, 0, 0))
            for i, seg in enumerate(game.snake):
                x = (seg[0] - cam_x) * cell
                y = (seg[1] - cam_y) * cell
                if 0 <= x < 800 and 0 <= y < 600:
                    color = (0, 255, 0) if i == 0 else (0, 200, 0)
                    pygame.draw.rect(game.screen, color, (x, y, cell-1, cell-1))
            ax = (game.apple[0] - cam_x) * cell
            ay = (game.apple[1] - cam_y) * cell
            if 0 <= ax < 800 and 0 <= ay < 600:
                pygame.draw.rect(game.screen, (255, 0, 0), (ax, ay, cell-1, cell-1))
            font = game.font
            score_text = font.render(f"Apples: {game.score}  Field: {game.grid_width}x{game.grid_height}", True, (255, 255, 255))
            game.screen.blit(score_text, (10, 10))
            if game.info_label:
                info_text = font.render(game.info_label, True, (255, 255, 0))
                game.screen.blit(info_text, (10, 35))
            left = -cam_x * cell
            top = -cam_y * cell
            right = (game.grid_width - cam_x) * cell
            bottom = (game.grid_height - cam_y) * cell
            pygame.draw.rect(game.screen, (0, 100, 255), (left, top, right-left, bottom-top), 3)
            pygame.display.flip()
            clock.tick(game.speed)
            
            surf = pygame.surfarray.array3d(game.screen)
            surf = np.transpose(surf, (1, 0, 2))
            img = Image.fromarray(surf, 'RGB')
            frames.append(img)
        
        if not running:
            break
        
        print(f"Игра окончена! Съедено яблок: {game.score}")
        
        if len(frames) > 0:
            gif_dir = "play_gifs"
            os.makedirs(gif_dir, exist_ok=True)
            score = game.score
            gif_name = f"{score}_{game_num}_{seed}_{label}_{best}_{episodes}.gif"
            gif_path = os.path.join(gif_dir, gif_name)
            frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=100, loop=0)
            print(f"🎬 GIF сохранён: {gif_path}")
            game_num += 1
        else:
            print("⚠️ Нет кадров для сохранения")
        
        print("Перезапуск...")
    game.close()

if __name__ == "__main__":
    models = get_models()
    if not models:
        print("Нет моделей в logs/")
        exit()
    
    max_num = len(str(len(models)))
    
    print("Найденные модели (сортировка по рекорду, лучшие в конце):")
    for i, m in enumerate(models):
        display = m['display'][:18]
        seed = m['seed'][:8]
        label = m['label'][:8]
        hidden = str(m['hidden'])
        score = str(m['best_score'])
        episodes = str(m['episodes']) if m['episodes'] is not None else "?"
        line = f"{i+1:2}: {display:18} | s:{seed:8} | l:{label:8} | h:{hidden:4} | sc:{score:4} | ep:{episodes:>6}"
        if len(line) > 80:
            line = line[:77] + "..."
        print(line)
    
    while True:
        choice = input("Выберите номер модели для просмотра (или 0 для выхода): ").strip()
        if not choice:
            print("Введите число")
            continue
        try:
            idx = int(choice) - 1
            if idx == -1:
                print("Выход")
                exit()
            if 0 <= idx < len(models):
                play_model(models[idx])
                break
            else:
                print(f"Введите число от 0 до {len(models)}")
        except ValueError:
            print("Неверный ввод, введите число")
