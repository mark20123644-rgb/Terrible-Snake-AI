from snake_game import SnakeGame
from agent import DQNAgent
import numpy as np
import time
import pygame
from datetime import datetime
import random
import torch
import os
from PIL import Image

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

def log(msg, lf):
    t = datetime.now().strftime("%H:%M:%S")
    line = f"[{t}] {msg}"
    print(line, flush=True)
    if lf:
        with open(lf, "a") as f:
            f.write(line + "\n")

def watch_game(agent, ep, target, lf, speed=8):
    game = SnakeGame(start_size=15, max_size=200, speed=speed)
    game.set_labels(ep, target)
    s = game.reset()
    d = False
    st = 0
    while not d:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                game.close()
                return
        a = agent.get_action(s, training=False)
        s, _, d = game.step(a)
        st += 1
        game.render()
    log(f"  Игра: {game.score} яблок за {st} шагов", lf)
    game.close()

def train():
    print("="*50)
    print("РЕЖИМЫ ОБУЧЕНИЯ:")
    print("  1 - Сильный ИИ (больше нейронов, дольше обучение)")
    print("  2 - Слабый ИИ (мало нейронов, быстро, экстрим)")
    print("  3 - Обычный (как раньше)")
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
    
    eps = int(input("Эпизодов: "))
    speed = int(input("Скорость показа (10-медленно, 50-быстро, 500-мгновенно): "))
    
    seed = random.randint(0, 999999)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    folder = os.path.join(LOG_DIR, datetime.now().strftime("%Y-%m-%d_%H-%M"))
    os.makedirs(folder, exist_ok=True)
    lf = os.path.join(folder, f"seed{seed}_{label}.txt")
    
    log(f"Seed: {seed} | Режим: {label} | Нейронов: {hidden} | Эпизодов: {eps}", lf)
    
    game = SnakeGame(start_size=15, max_size=200, speed=speed)
    agent = DQNAgent(lr=lr, gamma=gamma, epsilon_decay=eps_decay)
    agent.policy_net = type(agent.policy_net)(hidden_size=hidden).to(agent.device)
    agent.target_net = type(agent.target_net)(hidden_size=hidden).to(agent.device)
    agent.target_net.load_state_dict(agent.policy_net.state_dict())
    agent.optimizer = torch.optim.Adam(agent.policy_net.parameters(), lr=lr)
    
    scores = []
    best = 0
    t0 = time.time()
    model_base = os.path.join(folder, f"model_seed{seed}_{label}")
    current_model_file = None
    
    for ep in range(eps):
        game.set_labels(ep+1, f"{label} | Best: {best}")
        s = game.reset()
        d = False
        frames = []
        
        while not d:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    game.close()
                    return
            a = agent.get_action(s)
            ns, r, d = game.step(a)
            agent.remember(s, a, r, ns, d)
            s = ns
            agent.train()
            if speed <= 50:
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
                
                surf = pygame.surfarray.array3d(game.screen)
                surf = np.transpose(surf, (1, 0, 2))
                img = Image.fromarray(surf, 'RGB')
                frames.append(img)
        
        scores.append(game.score)
        if game.score > best:
            best = game.score
            # Удаляем старый файл модели, если он существует
            if current_model_file and os.path.exists(current_model_file):
                os.remove(current_model_file)
            # Сохраняем модель с номером эпизода и рекордом
            current_model_file = f"{model_base}_{ep+1}_{best}.pth"
            agent.save(current_model_file)
            log(f"🏆 {best} яблок! (эп {ep+1})", lf)
            
            if best >= 15 and len(frames) > 0:
                gif_dir = "play_gifs"
                os.makedirs(gif_dir, exist_ok=True)
                gif_name = f"{best}_{ep+1}_{seed}_{label}_{best}.gif"
                gif_path = os.path.join(gif_dir, gif_name)
                frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=100, loop=0)
                log(f"🎬 GIF сохранён: {gif_path}", lf)
        
        if (ep+1) % max(1, eps//10) == 0:
            elapsed = time.time()-t0
            avg = np.mean(scores[-50:]) if len(scores)>=50 else np.mean(scores)
            log(f"Эп {ep+1}/{eps} | Сред: {avg:.1f} | Рекорд: {best} | {elapsed:.0f}с", lf)
    
    tt = time.time()-t0
    log(f"ГОТОВО! Режим: {label} | Рекорд: {best} | {tt:.0f}с", lf)
    
    # В конце перезаписываем модель (если она была)
    if current_model_file:
        agent.save(current_model_file)
        log(f"✅ Финальная модель сохранена: {current_model_file}", lf)
    else:
        current_model_file = f"{model_base}_0_0.pth"
        agent.save(current_model_file)
        log(f"⚠️ Рекордов не было, сохранена модель с 0 эпизодов, 0 яблок", lf)
    
    game.close()

if __name__ == "__main__":
    train()
